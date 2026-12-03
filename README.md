
# Asynchronous VLM Voice Chatbot

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Asynchronous voice chatbot framework based on Sandwich Pipeline architecture (ASR -> Transformer LLM/VLM -> TTS) prioritizing conversational responsiveness, semantic pause detection, interrupt response cancellation (*barge-in*), context-based acronym normalization before speech synthesis, and **Time-to-First-Audio (TTFA)** budget monitoring.

> **Project Status:** *Baseline / Early Architecture* — The asynchronous (`asyncio`) foundation is in place and ready to be extended for WebRTC/WebSocket streaming integration, acoustic encoder fine-tuning, and speech-to-speech or multimodal experiments.

---

## Architectural Summary

```text
Audio Input (PCM Frame)
       │
       ▼
[VAD + Semantic Turn Controller] ──(Barge-in terdeteksi)──▶ Cancel LLM/TTS Task & Stop Playback
       │
  (End-of-Turn)
       ▼
[ASR Encoder / STT] ──▶ [Transformer LLM / VLM Stream] ──▶ [Acronym Normalizer] ──▶ [Streaming TTS] ──▶ Audio Output + TTFA Log
```

## Installation & Setup

```bash
# 1. Clone repository
git clone [https://github.com/arelarez/asyncio-chatbot](https://github.com/arelarez/asyncio-chatbot)<arelarez>/https://github.com/arelarez/asyncio-chatbot
cd async-vlm-voice-chatbot

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows (Command Prompt/PowerShell): .venv\Scripts\activate

# 3. Upgrade pip and install main dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Copy environment configuration template
cp .env.example .env
```

## requirement.txt

```text
numpy>=1.26.0
torch>=2.2.0
transformers>=4.45.0
faster-whisper>=1.0.0
python-dotenv>=1.0.0
```

Example of output log terminal simulation:

```text
[VAD] Speech started at t=0.12s
[VAD] Short pause (0.26s) -> partial transcript: "explain the integration of api and tts"
[TURN] Semantically incomplete -> extending wait window
[VAD] Speech ended at t=1.48s -> committed transcript: "explain the integration of api and tts"
[LLM -> NORMALIZER] Raw: "Use API and streaming TTS." -> Normalized: "Use API and TTS streaming."
[TTS] First audio chunk emitted at t=2.11s
[TTFA]: 630.0 ms (target <= 650 ms) [OK]
```text

#### License

```text
<ElicitationsGroup message="To complete this portfolio repository further:">
  <Elicitation label="Set up repository folder structure & src/ modules" query="Create a neat GitHub directory structure for the Asynchronous VLM Voice Chatbot project along with the main module file framework in the src/ folder."/>
  <Elicitation label="Add VLM benchmark & architecture section" query="Expand the README section of the Asynchronous VLM Voice Chatbot with an explanation of visual/multimodal input integration and latency benchmark metrics."/>
</ElicitationsGroup>
```