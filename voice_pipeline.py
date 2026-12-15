"""End-to-end Voice Pipeline: STT (Groq Whisper) -> DB Query & LLM -> Streaming TTS & Barge-in."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import threading
import wave
from typing import Any, Callable, Generator, Optional, Tuple

import numpy as np
import pandas as pd

from audio_manager import AudioManager
from database import DatabaseError, execute_select_query, get_database_schema
from groq_client import GroqRequestError, stream_response, transcribe_audio
from prompts import VOICE_ANSWER_SYSTEM_PROMPT, VOICE_SYSTEM_PROMPT
from sql_generator import generate_sql, stream_voice_answer, stream_voice_conversational
from sql_validator import apply_row_limit, validate_sql
from tts import BaseTTSEngine, SentenceStreamer, clean_voice_text, get_tts_engine

logger = logging.getLogger(__name__)

MAX_HISTORY_MESSAGES = 8


def numpy_audio_to_wav_bytes(audio_array: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Convert float32 mono numpy audio into 16-bit PCM WAV in-memory bytes."""
    if audio_array.dtype != np.float32:
        audio_array = audio_array.astype(np.float32)

    # Normalize/clip to [-1.0, 1.0]
    audio_clipped = np.clip(audio_array, -1.0, 1.0)
    int16_samples = (audio_clipped * 32767.0).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(int16_samples.tobytes())

    buffer.seek(0)
    return buffer.read()


class VoiceAgentPipeline:
    """Coordinates real-time STT, database inference, streaming TTS, and barge-in interruptions."""

    def __init__(
        self,
        audio_manager: Optional[AudioManager] = None,
        tts_engine: Optional[BaseTTSEngine] = None,
        on_status_change: Optional[Callable[[str, Any], None]] = None,
    ):
        self.tts = tts_engine or get_tts_engine()
        self.audio_manager = audio_manager
        self.on_status_change = on_status_change

        self.history: list[dict[str, str]] = []
        self._is_processing = False
        self._lock = threading.Lock()

    def set_status(self, status: str, payload: Any = None) -> None:
        """Notify external UI or terminal listener of pipeline status transition."""
        if self.on_status_change:
            try:
                self.on_status_change(status, payload)
            except Exception as exc:
                logger.debug("Status callback error: %s", exc)

    def transcribe(self, speech_audio: np.ndarray) -> str:
        """Transcribe speech audio using Groq Whisper."""
        if len(speech_audio) < 1600:  # Less than 100ms
            return ""

        self.set_status("transcribing")
        wav_bytes = numpy_audio_to_wav_bytes(speech_audio, sample_rate=16000)
        text = transcribe_audio(wav_bytes)

        # Ignore common whisper hallucination on low audio
        cleaned_text = text.strip()
        hallucinations = {"thank you.", "thank you", "thanks for watching.", "bye.", "you"}
        if cleaned_text.lower() in hallucinations and len(speech_audio) < 16000 * 0.8:
            return ""

        return cleaned_text

    def execute_database_query(self, user_question: str) -> Tuple[Optional[str], Optional[list[dict[str, Any]]], Optional[str]]:
        """Attempt to answer user question using schema discovery and safe SQL execution."""
        try:
            schema = get_database_schema()
            generated = generate_sql(user_question, schema, self.history)

            if not generated.get("can_answer", False):
                explanation = generated.get("explanation")
                return None, None, explanation

            sql = generated.get("sql", "").strip()
            if not sql:
                return None, None, generated.get("explanation")

            validation = validate_sql(sql)
            if not validation.get("valid", False):
                return None, None, "I could not safely validate the generated database query."

            safe_sql = apply_row_limit(sql)
            df = execute_select_query(safe_sql)
            rows = df.to_dict(orient="records")
            return safe_sql, rows, None

        except (DatabaseError, Exception) as exc:
            logger.warning("Database query execution error: %s", exc)
            return None, None, None

    async def stream_and_speak(
        self,
        token_stream: Generator[str, None, None],
        stop_event: threading.Event,
    ) -> str:
        """Stream tokens into sentence chunker, synthesize each sentence, and play on speaker immediately."""
        streamer = SentenceStreamer(min_clause_words=6)
        full_response_parts: list[str] = []

        self.set_status("speaking")

        async def synthesize_and_play(clause: str) -> None:
            if stop_event.is_set():
                return
            audio_array, sample_rate = await self.tts.synthesize(clause)
            if stop_event.is_set():
                return
            if self.audio_manager and len(audio_array) > 0:
                self.audio_manager.enqueue_playback(audio_array, sample_rate)

        for token in token_stream:
            if stop_event.is_set():
                logger.info("Token stream cancelled due to barge-in.")
                break

            full_response_parts.append(token)
            for clause in streamer.push_token(token):
                if stop_event.is_set():
                    break
                await synthesize_and_play(clause)

        # Flush any remaining text in the buffer
        if not stop_event.is_set():
            for clause in streamer.flush():
                if stop_event.is_set():
                    break
                await synthesize_and_play(clause)

        full_text = clean_voice_text("".join(full_response_parts))
        return full_text

    async def process_utterance(self, speech_audio: np.ndarray) -> Optional[str]:
        """Main entry point: processes speech audio through the full voice loop with barge-in support."""
        with self._lock:
            if self._is_processing:
                logger.debug("Already processing an utterance, skipping.")
                return None
            self._is_processing = True

        stop_event = self.audio_manager.interruption_event if self.audio_manager else threading.Event()
        if self.audio_manager:
            self.audio_manager.reset_interruption()

        try:
            # 1. Transcribe speech audio
            transcription = self.transcribe(speech_audio)
            if not transcription:
                self.set_status("listening")
                return None

            self.set_status("querying", {"question": transcription})

            # 2. Query database or answer conversationally
            sql, rows, fallback_reason = self.execute_database_query(transcription)

            if sql is not None and rows is not None:
                self.set_status("generating_answer", {"sql": sql, "rows_count": len(rows)})
                token_stream = stream_voice_answer(
                    transcription, sql, rows, self.history, stop_event=stop_event
                )
            else:
                self.set_status("generating_conversational")
                token_stream = stream_voice_conversational(
                    transcription, self.history, stop_event=stop_event
                )

            # 3. Stream tokens, synthesize sentences, and play out loud
            spoken_text = await self.stream_and_speak(token_stream, stop_event)

            # 4. Save turn in history if not aborted immediately
            if spoken_text and not stop_event.is_set():
                self.history.extend([
                    {"role": "user", "content": transcription},
                    {"role": "assistant", "content": spoken_text},
                ])
                self.history = self.history[-MAX_HISTORY_MESSAGES:]

            self.set_status("listening")
            return spoken_text

        except Exception as exc:
            logger.error("Error in voice processing loop: %s", exc, exc_info=True)
            self.set_status("error", str(exc))
            return None
        finally:
            with self._lock:
                self._is_processing = False
