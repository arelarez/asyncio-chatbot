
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

# 1. Clone repository
git clone [https://github.com/arelarez/asyncio-chatbot](https://github.com/arelarez/asyncio-chatbot)<arelarez>/https://github.com/arelarez/asyncio-chatbot
cd async-vlm-voice-chatbot

# 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows (Command Prompt/PowerShell): .venv\Scripts\activate
```

# 3. Upgrade pip and install main dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

# 4. Copy environment configuration template

```bash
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
