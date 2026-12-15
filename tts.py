"""Streaming Text-to-Speech (TTS) engine and sentence/clause chunker."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import re
from abc import ABC, abstractmethod
from typing import AsyncGenerator, Generator, Optional, Tuple

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


def clean_voice_text(text: str) -> str:
    """Sanitize LLM output for natural voice synthesis.

    Strips markdown formatting, code fences, emojis, and raw symbols,
    expanding common abbreviations and symbols into spoken words.
    """
    if not text:
        return ""

    cleaned = text.strip()

    # Strip code blocks
    cleaned = re.sub(r"```[\s\S]*?```", "", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\g<1>", cleaned)

    # Strip markdown headers, bold, italics, strikethrough, blockquotes
    cleaned = re.sub(r"^#{1,6}\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\g<1>", cleaned)
    cleaned = re.sub(r"\*([^*]+)\*", r"\g<1>", cleaned)
    cleaned = re.sub(r"__([^_]+)__", r"\g<1>", cleaned)
    cleaned = re.sub(r"_([^_]+)_", r"\g<1>", cleaned)
    cleaned = re.sub(r"~~([^~]+)~~", r"\g<1>", cleaned)
    cleaned = re.sub(r"^>\s*", "", cleaned, flags=re.MULTILINE)

    # Strip markdown bullet points and list markers (e.g. "* ", "- ", "1. ")
    cleaned = re.sub(r"^[\*\-•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\d+\.\s+", "", cleaned, flags=re.MULTILINE)

    # Strip URLs
    cleaned = re.sub(r"https?://\S+|www\.\S+", "", cleaned)

    # Expand symbols phonetically
    cleaned = cleaned.replace("&", " and ")
    cleaned = cleaned.replace("%", " percent ")
    cleaned = cleaned.replace("=", " equals ")
    cleaned = cleaned.replace("+", " plus ")
    cleaned = re.sub(r"\$([0-9]+(?:\.[0-9]+)?)", r"\g<1> dollars", cleaned)
    cleaned = re.sub(r"₹([0-9]+(?:\.[0-9]+)?)", r"\g<1> rupees", cleaned)
    cleaned = re.sub(r"€([0-9]+(?:\.[0-9]+)?)", r"\g<1> euros", cleaned)

    # Expand abbreviations
    cleaned = re.sub(r"\bID\b", "I D", cleaned)
    cleaned = re.sub(r"\bid\b", "I D", cleaned)
    cleaned = re.sub(r"\bSQL\b", "S Q L", cleaned)
    cleaned = re.sub(r"\bDB\b", "database", cleaned)

    # Strip unwanted characters like asterisks, hashtags, underscores, brackets
    cleaned = re.sub(r"[*#_~<>\[\]\(\)\{\}\^|\\]", " ", cleaned)

    # Remove non-ASCII emojis and symbols
    cleaned = re.sub(r"[^\x00-\x7F]+", " ", cleaned)

    # Collapse multiple whitespaces
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned


class BaseTTSEngine(ABC):
    """Abstract base class for all TTS engines."""

    @abstractmethod
    async def synthesize(self, text: str) -> Tuple[np.ndarray, int]:
        """Synthesize text into a float32 numpy audio array and sample rate."""
        pass


class EdgeTTSEngine(BaseTTSEngine):
    """Zero-cost streaming Text-to-Speech using Microsoft Edge TTS."""

    def __init__(self, voice: Optional[str] = None):
        self.voice = voice or os.getenv("TTS_VOICE", "en-US-JennyNeural")

    async def synthesize(self, text: str) -> Tuple[np.ndarray, int]:
        cleaned = clean_voice_text(text)
        if not cleaned:
            return np.array([], dtype=np.float32), 24000

        import edge_tts

        communicate = edge_tts.Communicate(cleaned, self.voice)
        audio_chunks = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_chunks.extend(chunk["data"])

        if not audio_chunks:
            return np.array([], dtype=np.float32), 24000

        # Decode MP3 bytes in memory using soundfile
        audio_stream = io.BytesIO(audio_chunks)
        audio_array, sample_rate = sf.read(audio_stream, dtype="float32")

        # Convert to mono if stereo
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=1)

        return audio_array, sample_rate


class ElevenLabsTTSEngine(BaseTTSEngine):
    """Drop-in ElevenLabs streaming TTS engine."""

    def __init__(self, api_key: Optional[str] = None, voice_id: Optional[str] = None):
        self.api_key = api_key or os.getenv("ELEVENLABS_API_KEY", "")
        self.voice_id = voice_id or os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")  # Rachel

    async def synthesize(self, text: str) -> Tuple[np.ndarray, int]:
        cleaned = clean_voice_text(text)
        if not cleaned or not self.api_key:
            fallback = EdgeTTSEngine()
            return await fallback.synthesize(text)

        import aiohttp

        url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}"
        headers = {
            "xi-api-key": self.api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        }
        payload = {
            "text": cleaned,
            "model_id": "eleven_turbo_v2_5",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.8},
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers) as resp:
                if resp.status != 200:
                    logger.error("ElevenLabs error (%s). Falling back to Edge-TTS.", resp.status)
                    return await EdgeTTSEngine().synthesize(text)
                audio_bytes = await resp.read()

        audio_stream = io.BytesIO(audio_bytes)
        audio_array, sample_rate = sf.read(audio_stream, dtype="float32")
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=1)
        return audio_array, sample_rate


class CartesiaTTSEngine(BaseTTSEngine):
    """Drop-in Cartesia low-latency TTS engine."""

    def __init__(self, api_key: Optional[str] = None, voice_id: Optional[str] = None):
        self.api_key = api_key or os.getenv("CARTESIA_API_KEY", "")
        self.voice_id = voice_id or os.getenv("CARTESIA_VOICE_ID", "a0e99841-438c-4a64-b679-ae501e7d6091")

    async def synthesize(self, text: str) -> Tuple[np.ndarray, int]:
        cleaned = clean_voice_text(text)
        if not cleaned or not self.api_key:
            return await EdgeTTSEngine().synthesize(text)

        import aiohttp

        url = "https://api.cartesia.ai/tts/bytes"
        headers = {
            "X-API-Key": self.api_key,
            "Cartesia-Version": "2024-06-10",
            "Content-Type": "application/json",
        }
        payload = {
            "model_id": "sonic-english",
            "transcript": cleaned,
            "voice": {"mode": "id", "id": self.voice_id},
            "output_format": {"container": "wav", "encoding": "pcm_f32le", "sample_rate": 24000},
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers) as resp:
                if resp.status != 200:
                    logger.error("Cartesia API error (%s). Falling back to Edge-TTS.", resp.status)
                    return await EdgeTTSEngine().synthesize(text)
                audio_bytes = await resp.read()

        audio_stream = io.BytesIO(audio_bytes)
        audio_array, sample_rate = sf.read(audio_stream, dtype="float32")
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=1)
        return audio_array, sample_rate


class DeepgramTTSEngine(BaseTTSEngine):
    """Drop-in Deepgram Aura TTS engine."""

    def __init__(self, api_key: Optional[str] = None, voice: Optional[str] = None):
        self.api_key = api_key or os.getenv("DEEPGRAM_API_KEY", "")
        self.voice = voice or os.getenv("DEEPGRAM_VOICE", "aura-asteria-en")

    async def synthesize(self, text: str) -> Tuple[np.ndarray, int]:
        cleaned = clean_voice_text(text)
        if not cleaned or not self.api_key:
            return await EdgeTTSEngine().synthesize(text)

        import aiohttp

        url = f"https://api.deepgram.com/v1/speak?model={self.voice}&encoding=linear16&sample_rate=24000"
        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": "application/json",
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json={"text": cleaned}, headers=headers) as resp:
                if resp.status != 200:
                    logger.error("Deepgram TTS error (%s). Falling back to Edge-TTS.", resp.status)
                    return await EdgeTTSEngine().synthesize(text)
                raw_pcm = await resp.read()

        audio_array = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        return audio_array, 24000


class KokoroTTSEngine(BaseTTSEngine):
    """Local Kokoro neural TTS fallback/engine."""

    def __init__(self):
        self._kokoro = None
        try:
            from kokoro import KPipeline

            self._kokoro = KPipeline(lang_code="a")
        except Exception:
            self._kokoro = None

    async def synthesize(self, text: str) -> Tuple[np.ndarray, int]:
        cleaned = clean_voice_text(text)
        if not cleaned:
            return np.array([], dtype=np.float32), 24000

        if self._kokoro is None:
            # Fall back to Edge-TTS
            return await EdgeTTSEngine().synthesize(text)

        generator = self._kokoro(cleaned, voice="af_heart", speed=1.0)
        chunks = [audio for _, _, audio in generator]
        if not chunks:
            return np.array([], dtype=np.float32), 24000
        audio_array = np.concatenate(chunks).astype(np.float32)
        return audio_array, 24000


class MockTTSEngine(BaseTTSEngine):
    """Lightweight test TTS engine synthesizing sine wave audio for automated tests."""

    async def synthesize(self, text: str) -> Tuple[np.ndarray, int]:
        cleaned = clean_voice_text(text)
        duration = max(0.2, min(1.5, len(cleaned) * 0.03))
        sample_rate = 24000
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        # 440 Hz gentle sine tone
        waveform = 0.1 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
        return waveform, sample_rate


def get_tts_engine(engine_name: Optional[str] = None) -> BaseTTSEngine:
    """Factory to instantiate the configured TTS engine."""
    engine = (engine_name or os.getenv("TTS_ENGINE", "edge-tts")).lower().strip()
    if engine == "elevenlabs":
        return ElevenLabsTTSEngine()
    elif engine == "cartesia":
        return CartesiaTTSEngine()
    elif engine == "deepgram":
        return DeepgramTTSEngine()
    elif engine == "kokoro":
        return KokoroTTSEngine()
    elif engine == "mock":
        return MockTTSEngine()
    return EdgeTTSEngine()


class SentenceStreamer:
    """Splits an incoming token stream into speakable clauses and sentences for low-latency streaming."""

    def __init__(self, min_clause_words: int = 5):
        self.min_clause_words = min_clause_words
        self.buffer = ""

    def push_token(self, token: str) -> Generator[str, None, None]:
        """Add a token to the buffer and yield complete speakable segments."""
        self.buffer += token

        # Sentence terminators (. ! ?)
        sentence_match = re.search(r"([.!?]+)\s+", self.buffer)
        if sentence_match:
            end_pos = sentence_match.end()
            sentence = self.buffer[:end_pos].strip()
            self.buffer = self.buffer[end_pos:]
            if sentence:
                yield sentence
            return

        # Clause terminators (, ; :) when we have enough words to sound natural
        words = self.buffer.split()
        if len(words) >= self.min_clause_words:
            clause_match = re.search(r"([,;:]+)\s+", self.buffer)
            if clause_match:
                end_pos = clause_match.end()
                clause = self.buffer[:end_pos].strip()
                self.buffer = self.buffer[end_pos:]
                if clause:
                    yield clause

    def flush(self) -> Generator[str, None, None]:
        """Yield whatever remains in the buffer when the LLM finishes."""
        remaining = self.buffer.strip()
        self.buffer = ""
        if remaining:
            yield remaining
