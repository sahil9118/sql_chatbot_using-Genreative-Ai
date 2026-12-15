"""Primary entrypoint for the Real-Time AI Voice Agent with Barge-In."""
from __future__ import annotations
import argparse
import asyncio
import logging
import os
import signal
import sys
import threading
import time
from typing import Any

# Ensure UTF-8 output encoding across Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from dotenv import load_dotenv

load_dotenv(override=True)

# Configure logging
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

from audio_manager import AudioManager
from database import get_table_names, test_database_connection
from groq_client import get_groq_client
from tts import get_tts_engine
from voice_pipeline import VoiceAgentPipeline

BANNER = r"""
========================================================================
   [VOICE AGENT] REAL-TIME AI VOICE AGENT WITH BARGE-IN INTERRUPTION
   Powered by Groq Whisper + LLMs | Local MySQL | Low-Latency TTS
========================================================================
"""


class VoiceAgentApp:
    """Console application managing the live voice agent lifecycle."""

    def __init__(self, microphone_enabled: bool = False):
        self.microphone_enabled = microphone_enabled
        self.loop = asyncio.new_event_loop()
        self.stop_requested = threading.Event()

        self.audio_manager = None
        if self.microphone_enabled:
            self.audio_manager = AudioManager(
                on_speech_start=self._on_speech_start,
                on_speech_end=self._on_speech_end,
                on_barge_in=self._on_barge_in,
            )

        self.pipeline = VoiceAgentPipeline(
            audio_manager=self.audio_manager,
            tts_engine=get_tts_engine(),
            on_status_change=self._on_status_change,
        )

    def _on_speech_start(self) -> None:
        print("\r* [Listening] User started speaking...", end="", flush=True)

    def _on_speech_end(self, audio_data: Any) -> None:
        duration_sec = len(audio_data) / 16000.0
        print(f"\r> [Speech Captured] {duration_sec:.2f}s of audio. Transcribing...", flush=True)
        # Schedule processing on asyncio loop
        asyncio.run_coroutine_threadsafe(
            self.pipeline.process_utterance(audio_data),
            self.loop,
        )

    def _on_barge_in(self) -> None:
        print("\n!! [Barge-In] Interruption detected! Aborted assistant speech immediately.\n", flush=True)

    def _on_status_change(self, status: str, payload: Any = None) -> None:
        if status == "transcribing":
            print("> [Transcribing] Sending audio to Groq Whisper...", flush=True)
        elif status == "querying":
            question = payload.get("question") if isinstance(payload, dict) else payload
            print(f"\nUser: \"{question}\"")
        elif status == "generating_answer":
            sql = payload.get("sql") if isinstance(payload, dict) else ""
            rows = payload.get("rows_count") if isinstance(payload, dict) else 0
            if sql:
                print(f"[Database Query] Executed SQL: {sql} ({rows} rows)")
            print("Assistant Speaking (Speak to interrupt): ", end="", flush=True)
        elif status == "generating_conversational":
            print("Assistant Speaking (Speak to interrupt): ", end="", flush=True)
        elif status == "speaking":
            pass
        elif status == "listening":
            print("\n[Ready] Listening for voice... (Press Ctrl+C to exit)\n", flush=True)
        elif status == "error":
            print(f"\n[Error] {payload}\n", flush=True)

    def print_diagnostics(self) -> bool:
        """Verify environment components before booting the voice agent."""
        print(BANNER)
        print("Checking system diagnostics...")

        # 1. Groq API
        try:
            client = get_groq_client()
            models = client.models.list()
            print("  [OK] Groq API: Connected and authenticated")
        except Exception as exc:
            print(f"  [FAIL] Groq API error: {exc}")
            return False

        # 2. MySQL Database
        db_ok, db_msg = test_database_connection()
        if db_ok:
            tables = get_table_names()
            print(f"  [OK] Local MySQL: Connected (Tables: {', '.join(tables)})")
        else:
            print(f"  [WARN] Local MySQL: {db_msg} (Agent will run in conversational mode)")

        if self.microphone_enabled:
            # 3. Audio & VAD
            backend = self.audio_manager.vad.vad.backend
            print(f"  [OK] Voice Activity Detection (VAD): Silero VAD ({backend.upper()})")

            # 4. TTS Engine
            engine_name = os.getenv("TTS_ENGINE", "edge-tts")
            voice_name = os.getenv("TTS_VOICE", "en-US-JennyNeural")
            print(f"  [OK] Text-to-Speech (TTS): {engine_name} ({voice_name})")

            # 5. Microphone
            if self.audio_manager.input_stream is None:
                import sounddevice as sd

                devices = sd.query_devices()
                print(f"  [INFO] Detected {len(devices)} audio device endpoints")
        else:
            print("  [OFF] Microphone capture disabled by startup flag. Running text-only mode.")
        print("------------------------------------------------------------------------\n")
        return True

    def run(self) -> None:
        """Start the live voice loop or shut down microphone capture when disabled."""
        if not self.print_diagnostics():
            print("Please fix the configuration above in .env and restart.")
            return

        if not self.microphone_enabled:
            print("Microphone disabled. Text-only mode is active; use --help for the available options.")
            return

        print("Starting Audio Streams and Voice Loop...")
        self.audio_manager.start()
        print("[Ready] Listening for voice... Speak into your microphone!")
        print("Tip: You can interrupt (barge-in) the assistant at any time while it speaks.\n")

        # Run loop in background thread
        loop_thread = threading.Thread(target=self._run_event_loop, daemon=True)
        loop_thread.start()

        # Keep main thread alive waiting for signal
        try:
            while not self.stop_requested.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nShutting down voice agent gracefully...")
        finally:
            self.stop()

    def _run_event_loop(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def stop(self) -> None:
        """Stop agent and clean up threads and audio streams."""
        self.stop_requested.set()
        if self.audio_manager is not None:
            self.audio_manager.stop()
        if self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)
        print("Voice agent terminated.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local voice agent.")
    parser.add_argument(
        "--enable-mic",
        action="store_true",
        help="Explicitly enable microphone capture for live local voice input.",
    )
    parser.add_argument(
        "--disable-mic",
        action="store_true",
        help="Disable microphone capture and run without local audio input.",
    )
    args = parser.parse_args()

    microphone_enabled = args.enable_mic and not args.disable_mic
    app = VoiceAgentApp(microphone_enabled=microphone_enabled)

    def handle_sigint(sig, frame):
        app.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_sigint)
    app.run()


if __name__ == "__main__":
    main()
