"""Automated verification test suite for the end-to-end voice pipeline and barge-in system."""

from __future__ import annotations

import asyncio
import io
import os
import sys
import time
import unittest
import numpy as np

# Ensure UTF-8 output encoding on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from audio_manager import AudioManager
from database import execute_select_query, get_database_schema, test_database_connection
import groq_client
from sql_generator import generate_sql, generate_voice_answer
from sql_validator import apply_row_limit, validate_sql
from tts import clean_voice_text, get_tts_engine, SentenceStreamer
from vad import FRAME_SIZE, VoiceActivityDetector
from voice_pipeline import VoiceAgentPipeline, numpy_audio_to_wav_bytes


class TestVoicePipeline(unittest.TestCase):
    """Full-stack automated verification of STT, DB + LLM, TTS, and Barge-In."""

    @classmethod
    def setUpClass(cls):
        if not os.getenv("GROQ_API_KEY"):
            raise unittest.SkipTest("GROQ_API_KEY is not configured; skipping Groq-dependent voice pipeline tests.")

        # Verify DB connection
        cls.db_connected, cls.db_status = test_database_connection()
        print(f"\n[Test Setup] Database Connection Status: {cls.db_status} (Connected: {cls.db_connected})")

    def test_01_speech_to_text_whisper(self):
        """Test A: Audio mock input -> Groq Whisper transcription."""
        print("\n--- Test A: Testing Groq Whisper Transcription ---")

        # Synthesize a clear test phrase into in-memory audio
        test_phrase = "Show me the products in the store."
        tts = get_tts_engine("edge-tts")
        audio_array, sample_rate = asyncio.run(tts.synthesize(test_phrase))

        self.assertGreater(len(audio_array), 0, "TTS failed to synthesize test audio.")

        # Convert to 16kHz WAV for Whisper
        wav_bytes = numpy_audio_to_wav_bytes(audio_array, sample_rate=sample_rate)
        self.assertGreater(len(wav_bytes), 44, "Generated WAV bytes are invalid.")

        # Transcribe with Groq Whisper
        transcription = groq_client.transcribe_audio(wav_bytes)
        print(f"  Synthesized audio: \"{test_phrase}\"")
        print(f"  Groq Whisper output: \"{transcription}\"")

        self.assertTrue(len(transcription) > 0, "Whisper returned empty transcription.")
        # Whisper should recognize the core keywords
        has_keywords = any(kw in transcription.lower() for kw in ["product", "store", "show"])
        self.assertTrue(has_keywords, f"Transcription '{transcription}' did not match expected keywords.")
        print("  [PASS] STT Whisper transcription verified successfully!")

    def test_02_database_query_and_llm_pipeline(self):
        """Test B: Transcription -> Local database query -> Groq LLM answer generation."""
        print("\n--- Test B: Transcription -> DB Query -> Groq Voice LLM ---")

        if not self.db_connected:
            self.skipTest("MySQL database is offline, skipping DB query test.")

        question = "What are the names and prices of our products?"
        schema = get_database_schema()
        self.assertIn("products", schema.lower(), "Schema is missing products table.")

        # 1. Generate SQL
        generated = generate_sql(question, schema, [])
        self.assertTrue(generated.get("can_answer"), f"Model could not answer question: {generated}")
        sql = generated.get("sql", "").strip()
        print(f"  Generated SQL: {sql}")
        self.assertTrue(len(sql) > 0, "Generated SQL is empty.")

        # 2. Validate SQL
        val = validate_sql(sql)
        self.assertTrue(val.get("valid"), f"SQL validation failed: {val.get('reason')}")
        safe_sql = apply_row_limit(sql)

        # 3. Execute query
        df = execute_select_query(safe_sql)
        rows = df.to_dict(orient="records")
        print(f"  Retrieved {len(rows)} records from MySQL")
        self.assertGreater(len(rows), 0, "No records returned from products query.")

        # 4. Generate voice answer
        answer = generate_voice_answer(question, safe_sql, rows, [])
        print(f"  Groq Voice Answer: \"{answer}\"")

        # 5. Verify voice constraints (1-3 sentences, zero markdown, phonetically clean)
        cleaned_answer = clean_voice_text(answer)
        self.assertNotIn("```", answer, "Voice answer contains markdown code block.")
        self.assertNotIn("#", answer, "Voice answer contains markdown heading (#).")
        self.assertNotIn("**", answer, "Voice answer contains markdown bold (**).")
        self.assertTrue(len(cleaned_answer) > 0, "Cleaned voice answer is empty.")
        print("  [PASS] Database query and voice LLM generation verified successfully!")

    def test_03_tts_generation_and_streaming(self):
        """Test C: LLM output -> TTS audio generation and streaming chunker."""
        print("\n--- Test C: LLM Output -> TTS Audio Generation & Streaming ---")

        sentence = "We offer the Laptop Pro 14 for seventy five thousand dollars and a wireless mouse for twelve hundred."

        # 1. Test Sentence Streamer
        streamer = SentenceStreamer(min_clause_words=4)
        tokens = sentence.split(" ")
        chunks = []
        for t in tokens:
            for c in streamer.push_token(t + " "):
                chunks.append(c)
        for c in streamer.flush():
            chunks.append(c)

        print(f"  Sentence streamed into {len(chunks)} segments: {chunks}")
        self.assertGreater(len(chunks), 0, "Sentence streamer produced no chunks.")

        # 2. Test TTS Audio Synthesis
        tts = get_tts_engine("edge-tts")
        first_segment = chunks[0]
        audio_array, sample_rate = asyncio.run(tts.synthesize(first_segment))

        self.assertIsInstance(audio_array, np.ndarray)
        self.assertEqual(audio_array.dtype, np.float32)
        self.assertEqual(sample_rate, 24000)
        self.assertGreater(len(audio_array), 0)

        duration = len(audio_array) / sample_rate
        print(f"  Synthesized segment '{first_segment}' into {duration:.2f}s of audio at {sample_rate}Hz")
        print("  [PASS] TTS audio generation and streaming chunking verified successfully!")

    def test_04_barge_in_interruption_handling(self):
        """Test D: Barge-in interruption support (aborts playback, sets event, flushes queue)."""
        print("\n--- Test D: Barge-In Interruption Support ---")

        barge_in_fired = []

        def on_barge_in():
            barge_in_fired.append(True)

        audio_mgr = AudioManager(on_barge_in=on_barge_in)
        audio_mgr.is_running = True

        # 1. Enqueue mock audio chunks as if assistant is speaking
        dummy_audio = np.zeros(24000, dtype=np.float32)  # 1 sec of audio
        audio_mgr.enqueue_playback(dummy_audio, 24000)
        audio_mgr.enqueue_playback(dummy_audio, 24000)
        self.assertEqual(audio_mgr.playback_queue.qsize(), 2)

        # 2. Set assistant state to speaking
        audio_mgr.is_assistant_speaking = True
        self.assertFalse(audio_mgr.interruption_event.is_set())

        # 3. Synthesize actual speech phrase to test neural Silero VAD barge-in response
        tts = get_tts_engine("edge-tts")
        speech_audio, _ = asyncio.run(tts.synthesize("Wait, stop right there!"))
        self.assertGreater(len(speech_audio), FRAME_SIZE * 5)

        # Feed genuine speech frames to trigger barge-in
        frames_fed = 0
        for i in range(0, len(speech_audio) - FRAME_SIZE, FRAME_SIZE):
            frame = speech_audio[i : i + FRAME_SIZE]
            audio_mgr.process_input_chunk(frame)
            frames_fed += 1
            if audio_mgr.interruption_event.is_set():
                break

        # 4. Verify immediate abort
        self.assertTrue(audio_mgr.interruption_event.is_set(), "Interruption event was not set upon barge-in.")
        self.assertFalse(audio_mgr.is_assistant_speaking, "Assistant speaking state was not reset.")
        self.assertEqual(audio_mgr.playback_queue.qsize(), 0, "Playback queue was not flushed on barge-in.")
        self.assertTrue(len(barge_in_fired) > 0, "on_barge_in callback was not invoked.")

        print(f"  Barge-in triggered after feeding speech frames (interrupted at frame {frames_fed})")
        print(f"  Queue flushed: {audio_mgr.playback_queue.qsize()} items remaining")
        print(f"  Interruption event set: {audio_mgr.interruption_event.is_set()}")
        print(f"  Callback fired: {bool(barge_in_fired)}")
        print("  [PASS] Barge-in interruption handling verified successfully!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
