# AI SQL Data Assistant & Real-Time Voice Agent

A dual-mode conversational data assistant with direct access to a local MySQL database:
1. **Real-Time Voice Agent with Barge-In**: An ultra-low-latency voice interface powered by Groq Whisper STT, Groq LLMs, Silero Neural VAD, and streaming TTS with instant interruption (barge-in) handling.
2. **Interactive Streamlit Web UI**: A web dashboard that turns natural-language questions into read-only MySQL queries, validates safety, executes queries, and renders dataframes and Plotly charts.

---

## Voice Agent Architecture

```
[Microphone Audio] 
       │
       ▼ (16kHz / 32ms frames)
[Silero VAD (ONNX/Torch)] ──(Speech End)──▶ [Groq Whisper STT (whisper-large-v3-turbo)]
       │                                                     │
       │ (Interruption / Barge-in)                           ▼
       ├───────────────────────────────▶ [Schema Discovery & Query Generator]
       │                                                     │
       │                                                     ▼
       │                                         [Safe SQL Execution (MySQL)]
       │                                                     │
       │                                                     ▼
       │                                         [Groq LLM (Voice Prompt)]
       │                                                     │
       │                                                     ▼ (Token Stream)
       │                                         [Sentence / Clause Chunker]
       │                                                     │
       │                                                     ▼
       │                                         [Streaming TTS (Edge-TTS / Multi-provider)]
       │                                                     │
       │                                                     ▼ (Audio Chunks)
       └──────────────(Abort / Flush Queue)─────▶ [Audio Playback (sounddevice)]
```

### Key Modules:
- `voice_agent.py`: Primary terminal entrypoint with real-time audio loop, diagnostics, and status indicators.
- `voice_pipeline.py`: End-to-end orchestrator connecting Whisper STT, MySQL query execution, LLM inference, and streaming TTS.
- `audio_manager.py`: Manages non-blocking PortAudio input/output streams, playback queues, and instant barge-in cancellation.
- `vad.py`: Voice Activity Detection leveraging Silero VAD (ONNX/PyTorch) with preroll buffering and speech lifecycle tracking.
- `tts.py`: Streaming TTS engine supporting `edge-tts` (default zero-cost), `cartesia`, `elevenlabs`, `deepgram`, and `kokoro`.
- `groq_client.py`: Groq client supporting Whisper STT (`whisper-large-v3-turbo`), streaming completions, and model fallback.
- `prompts.py`: Voice-first system prompts enforcing 1-3 spoken sentences, zero markdown, and phonetic number formatting.
- `database.py`: Dynamic schema discovery and safe read-only MySQL query execution.
- `sql_generator.py`: Structured SQL generation and voice-optimized result explanations.
- `sql_validator.py`: Fail-closed SQL validation enforcing single non-mutating SELECT statements and hard row limits.
- `test_voice_pipeline.py`: Comprehensive test suite verifying STT, DB + LLM, TTS streaming, and barge-in interruption.

---

## Requirements & Prerequisites

- **Python**: 3.12 recommended; this machine's Windows Application Control may block native NumPy/Pandas extensions in 3.14 and 3.15 environments
- **MySQL**: MySQL Server 8.0+ running with sample or analytics data
- **Groq API Key**: An active API key from [Groq Console](https://console.groq.com)
- **Audio Drivers / Hardware**:
  - **Windows**: The bundled `sounddevice` wheel includes PortAudio DLLs automatically. Ensure your microphone and speakers are enabled in Windows Sound Settings.
  - **Linux / macOS**: Install PortAudio headers if compiling from source:
    - Ubuntu/Debian: `sudo apt-get install portaudio19-dev libasound2-dev ffmpeg`
    - macOS: `brew install portaudio ffmpeg`

---

## Quickstart Guide

### 1. Clone & Set Up Virtual Environment

```powershell
cd sql_chatbot

# Create virtual environment (Python 3.12 recommended)
uv venv --python 3.12 .venv
# Or using standard python:
# python -m venv .venv

# Activate environment
.\.venv\Scripts\activate

# Install all dependencies
uv pip install -r requirements.txt
# Or: pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)

Copy `.env.example` to `.env` and fill in your credentials:

```dotenv
GROQ_API_KEY=gsk_your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_WHISPER_MODEL=whisper-large-v3-turbo

DB_HOST=localhost
DB_PORT=3306
DB_USER=root
DB_PASSWORD=your_mysql_password
DB_NAME=sql_chatbot

TTS_ENGINE=edge-tts
TTS_VOICE=en-US-JennyNeural
```

### 3. Run Automated Verification Tests

Verify the complete voice pipeline (Whisper STT, DB query, LLM voice generation, TTS streaming, and barge-in interruption):

```powershell
python test_voice_pipeline.py
```

Expected output:
```text
Ran 4 tests in 8.286s
OK
[PASS] STT Whisper transcription verified successfully!
[PASS] Database query and voice LLM generation verified successfully!
[PASS] TTS audio generation and streaming chunking verified successfully!
[PASS] Barge-in interruption handling verified successfully!
```

### 4. Launch the Live Voice Agent

Start the voice agent in audio/terminal mode:

```powershell
python voice_agent.py
```

1. The agent tests system diagnostics and prints connection status.
2. The agent transitions to `🟢 [Ready] Listening for voice...`.
3. Speak a question into your microphone (e.g., *"What products do we have in stock?"* or *"Show me the top 3 customers"*).
4. The assistant transcribes, queries your local MySQL database, and speaks the answer aloud in 1-3 spoken sentences.
5. **Barge-In (Interruption)**: Start speaking while the assistant is talking, and playback stops immediately (`🛑 [Barge-In] Interruption detected!`), resetting the queue and listening to your new question.

---

## Running the Web UI (Streamlit)

To run the classic visual web dashboard alongside or instead of voice mode:

```powershell
streamlit run app.py
```

---

## Barge-In & Low-Latency Details

- **Sentence/Clause Chunker**: LLM tokens are streamed clause-by-clause (on `.`, `!`, `?`, and `,` after 5+ words) directly into the TTS engine. Audio starts playing on speakers in ~500ms while the model finishes the remaining completion.
- **Acoustic Echo & Debounce**: When the assistant is speaking, VAD uses a higher sensitivity threshold (`VAD_BARGE_IN_THRESHOLD=0.65`) and requires consecutive speech frames (`BARGE_IN_DEBOUNCE_FRAMES=2`) to prevent speaker playback bleed from falsely triggering barge-in.
- **Immediate Cancellation**: When barge-in triggers, `sd.stop()` halts speaker output in under 10ms, drains the playback queue, cancels the LLM stream, and captures the user's interruption audio seamlessly.
