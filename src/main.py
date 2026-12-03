import asyncio
from collections import deque
from dataclasses import dataclass
import re
import time
from typing import AsyncGenerator, Callable, Awaitable, Optional
import numpy as np


@dataclass
class LatencyBudget:
    target_ttfa_ms: float = 650.0 
    speech_end_monotonic: Optional[float] = None
    first_audio_monotonic: Optional[float] = None

    def mark_speech_end(self) -> None:
        self.speech_end_monotonic = time.perf_counter()
        self.first_audio_monotonic = None

    def mark_first_audio(self) -> Optional[float]:
        if self.speech_end_monotonic is None:
            return None
        if self.first_audio_monotonic is None:
            self.first_audio_monotonic = time.perf_counter()
            ttfa_ms = (self.first_audio_monotonic - self.speech_end_monotonic) * 1000.0
            status = "OK" if ttfa_ms <= self.target_ttfa_ms else "OVER_BUDGET"
            print(f"[TTFA]: {ttfa_ms:.1f} ms (target <= {self.target_ttfa_ms:.0f} ms) [{status}]")
            return ttfa_ms
        return None


class AcronymNormalizer:
    """Normalization of abbreviations/acronyms with simple context disambiguation before TTS."""

    def __init__(self) -> None:
        # Pemetaan berbasis konteks: (regex_konteks_sekitar, bentuk_baca_tts)
        self.contextual_rules: dict[str, list[tuple[Optional[re.Pattern], str]]] = {
            "API": [
                (re.compile(r"\b(endpoint|rest|graphql|webhook|key|token|panggil|integrasi)\b", re.I), "A P I"),
            ],
            "TTS": [
                (re.compile(r"\b(suara|audio|voice|baca|sintesis|latensi)\b", re.I), "T T S"),
            ],
            "VAD": [
                (re.compile(r"\b(suara|deteksi|jeda|barge|interupsi|audio)\b", re.I), "V A D"),
            ],
            "MS": [
                (re.compile(r"\b\d+\s*ms\b", re.I), "milidetik"),
                (re.compile(r"\b(microsoft|windows|office|excel)\b", re.I), "Microsoft"),
            ],
            "ID": [
                (re.compile(r"\b(user|session|order|transaksi|akun|nomor)\s+id\b", re.I), "I D"),
                (re.compile(r"\b(bahasa|region|negara|domain)\b", re.I), "Indonesia"),
            ],
        }
        self.default_spoken: dict[str, str] = {
            "API": "A P I",
            "TTS": "T T S",
            "VAD": "V A D",
            "LLM": "L L M",
            "ASR": "A S R",
            "HTTP": "H T T P",
            "URL": "U R L",
        }

    def normalize(self, text: str) -> str: -> "650 milliseconds"
        out = re.sub(r"\b(\d+)\s*ms\b", r"\1 milliseconds", text, flags=re.IGNORECASE)

        def _replace_acronym(match: re.Match) -> str:
            token = match.group(0)
            upper = token.upper()
            start, end = match.span()
            ctx = out[max(0, start - 35): min(len(out), end + 35)]

            if upper in self.contextual_rules:
                for pattern, spoken in self.contextual_rules[upper]:
                    if pattern is not None and pattern.search(ctx):
                        return spoken
            return self.default_spoken.get(upper, token)

        out = re.sub(r"\b[A-Z]{2,6}\b", _replace_acronym, out)
        out = re.sub(r"[*_`#]+", "", out)
        out = re.sub(r"\s+", " ", out).strip()
        return out


class SemanticTurnController:
    """
    Combines VAD signals + semantic pauses to determine when a user is truly finished speaking.
    - Short pauses (< 250 ms): considered breath/articulation pauses.
    - Intermediate pause (250-550 ms): check whether the temporary text appears truncated/semantically incomplete.
    - Long pause (>= 550 ms) or complete sentence with final punctuation: close speaking turn.
    """

    INCOMPLETE_ENDINGS = {
        "And", "or", "Which", "in", "to", "from", "For", "with", "Because",
        "if", "let", "so that", "about", "question", "That", "This", "is"
    }

    def __init__(
        self,
        short_pause_s: float = 0.25,
        end_of_turn_s: float = 0.55,
        max_wait_s: float = 1.10,
    ) -> None:
        self.short_pause_s = short_pause_s
        self.end_of_turn_s = end_of_turn_s
        self.max_wait_s = max_wait_s

    def is_semantically_incomplete(self, partial_transcript: str) -> bool:
        cleaned = partial_transcript.strip().lower()
        if not cleaned:
            return True
        if cleaned[-1] in ".?!":
            return False
        words = re.findall(r"\w+", cleaned)
        if not words:
            return True
        if words[-1] in self.INCOMPLETE_ENDINGS:
            return True
        if len(words) <= 2:
            return True
        return False

    def should_commit_turn(
        self,
        silence_duration_s: float,
        partial_transcript: str,
    ) -> bool:
        if silence_duration_s < self.short_pause_s:
            return False
        if silence_duration_s >= self.max_wait_s:
            return True
        incomplete = self.is_semantically_incomplete(partial_transcript)
        if not incomplete and silence_duration_s >= self.end_of_turn_s:
            return True
        return silence_duration_s >= (self.end_of_turn_s + 0.30)


class AsyncVoiceChatbot:
    def __init__(
        self,
        vad_prob_fn: Callable[[np.ndarray], Awaitable[float]],
        asr_transcribe_fn: Callable[[np.ndarray], Awaitable[str]],
        llm_stream_fn: Callable[[str], AsyncGenerator[str, None]],
        tts_stream_fn: Callable[[str], AsyncGenerator[bytes, None]],
        audio_out_fn: Callable[[bytes], Awaitable[None]],
        on_barge_in_fn: Callable[[], Awaitable[None]],
        target_ttfa_ms: float = 650.0,
    ) -> None:
        self.vad_prob_fn = vad_prob_fn
        self.asr_transcribe_fn = asr_transcribe_fn
        self.llm_stream_fn = llm_stream_fn
        self.tts_stream_fn = tts_stream_fn
        self.audio_out_fn = audio_out_fn
        self.on_barge_in_fn = on_barge_in_fn

        self.budget = LatencyBudget(target_ttfa_ms=target_ttfa_ms)
        self.normalizer = AcronymNormalizer()
        self.turn_ctrl = SemanticTurnController()

        self._active_reply_task: Optional[asyncio.Task] = None
        self._user_speaking = False
        self._last_voice_ts: Optional[float] = None
        self._speech_frames: list[np.ndarray] = []
        self._pre_roll: deque[np.ndarray] = deque(maxlen=10)  

    async def cancel_bot_speech(self) -> None:
        """Cancels the running LLM & TTS process when the user barge-in."""
        if self._active_reply_task and not self._active_reply_task.done():
            self._active_reply_task.cancel()
            try:
                await self._active_reply_task
            except asyncio.CancelledError:
                pass
        self._active_reply_task = None
        await self.on_barge_in_fn()

    async def process_audio_frame(self, pcm_frame: np.ndarray, vad_threshold: float = 0.55) -> None:
        """Called continuously for each incoming audio frame (e.g. 20 ms mono 16kHz float32)."""
        now = time.perf_counter()
        prob = await self.vad_prob_fn(pcm_frame)
        is_voice = prob >= vad_threshold

        if is_voice:
            if not self._user_speaking:
                self._user_speaking = True
                self._speech_frames = list(self._pre_roll)
                await self.cancel_bot_speech()

            self._last_voice_ts = now
            self._speech_frames.append(pcm_frame)
            return

        self._pre_roll.append(pcm_frame)
        if not self._user_speaking:
            return

        self._speech_frames.append(pcm_frame)
        silence_s = (now - self._last_voice_ts) if self._last_voice_ts is not None else 0.0

        audio_buffer = np.concatenate(self._speech_frames) if self._speech_frames else np.array([], dtype=np.float32)
        partial_text = ""
        if silence_s >= self.turn_ctrl.short_pause_s and len(audio_buffer) > 0:
            partial_text = await self.asr_transcribe_fn(audio_buffer)

        if self.turn_ctrl.should_commit_turn(silence_s, partial_text):
            self._user_speaking = False
            self._speech_frames = []
            self.budget.mark_speech_end()

            final_text = partial_text.strip() or (
                await self.asr_transcribe_fn(audio_buffer) if len(audio_buffer) > 0 else ""
            )
            if final_text:
                self._active_reply_task = asyncio.create_task(self._generate_and_speak(final_text))

    async def _generate_and_speak(self, user_text: str) -> None:
        """Pipeline LLM -> Acronym Normalization -> TTS Streaming with cancellation support."""
        sentence_buffer = ""
        sent_first_chunk = False

        async for token in self.llm_stream_fn(user_text):
            sentence_buffer += token
            parts = re.split(r"(?<=[.!?])\s+", sentence_buffer)
            if len(parts) > 1:
                for raw_sentence in parts[:-1]:
                    clean_sentence = self.normalizer.normalize(raw_sentence)
                    if clean_sentence:
                        async for audio_chunk in self.tts_stream_fn(clean_sentence):
                            if not sent_first_chunk:
                                self.budget.mark_first_audio()
                                sent_first_chunk = True
                            await self.audio_out_fn(audio_chunk)
                sentence_buffer = parts[-1]

        if sentence_buffer.strip():
            clean_tail = self.normalizer.normalize(sentence_buffer)
            if clean_tail:
                async for audio_chunk in self.tts_stream_fn(clean_tail):
                    if not sent_first_chunk:
                        self.budget.mark_first_audio()
                        sent_first_chunk = True
                    await self.audio_out_fn(audio_chunk)
