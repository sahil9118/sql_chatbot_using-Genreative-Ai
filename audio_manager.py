"""Audio Manager for real-time microphone capture, streaming playback, and barge-in interruption."""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from typing import Callable, Optional, Tuple

import numpy as np
import sounddevice as sd

from vad import FRAME_SIZE, SAMPLE_RATE, VoiceActivityDetector

logger = logging.getLogger(__name__)


class AudioManager:
    """Coordinates low-latency audio capture, playback queue, and instant barge-in handling."""

    def __init__(
        self,
        input_device: Optional[int | str] = None,
        output_device: Optional[int | str] = None,
        on_speech_start: Optional[Callable[[], None]] = None,
        on_speech_end: Optional[Callable[[np.ndarray], None]] = None,
        on_barge_in: Optional[Callable[[], None]] = None,
    ):
        self.input_device = input_device or self._parse_device_env("AUDIO_INPUT_DEVICE")
        self.output_device = output_device or self._parse_device_env("AUDIO_OUTPUT_DEVICE")

        self.on_speech_start = on_speech_start
        self.on_speech_end = on_speech_end
        self.on_barge_in = on_barge_in

        self.vad = VoiceActivityDetector()

        # State flags
        self.is_running = False
        self.is_assistant_speaking = False
        self.interruption_event = threading.Event()

        # Audio playback queue
        self.playback_queue: queue.Queue[Tuple[np.ndarray, int]] = queue.Queue()
        self.playback_thread: Optional[threading.Thread] = None

        # Input stream
        self.input_stream: Optional[sd.InputStream] = None

        # Barge-in debouncing
        self.barge_in_consecutive_frames = 0
        self.barge_in_debounce_required = int(os.getenv("BARGE_IN_DEBOUNCE_FRAMES", "2"))

    def _parse_device_env(self, key: str) -> Optional[int | str]:
        val = os.getenv(key)
        if not val:
            return None
        val = val.strip()
        if val.isdigit():
            return int(val)
        return val

    def start(self) -> None:
        """Start recording loop and playback thread."""
        if self.is_running:
            return

        self.is_running = True
        self.interruption_event.clear()

        # Start playback consumer thread
        self.playback_thread = threading.Thread(target=self._playback_loop, daemon=True)
        self.playback_thread.start()

        # Start input recording stream
        try:
            self.input_stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=FRAME_SIZE,
                device=self.input_device,
                callback=self._input_callback,
            )
            self.input_stream.start()
            logger.info("Microphone input stream started successfully.")
        except Exception as exc:
            logger.warning("Could not open microphone input stream: %s. Audio input will use mock/push mode.", exc)
            self.input_stream = None

    def stop(self) -> None:
        """Stop all streams and threads."""
        self.is_running = False
        self.abort_playback()

        if self.input_stream is not None:
            try:
                self.input_stream.stop()
                self.input_stream.close()
            except Exception:
                pass
            self.input_stream = None

    def _input_callback(self, indata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags) -> None:
        """Callback invoked by PortAudio for each 512-sample microphone chunk."""
        if not self.is_running:
            return

        chunk = indata[:, 0].copy()
        self.process_input_chunk(chunk)

    def process_input_chunk(self, chunk: np.ndarray) -> None:
        """Process an incoming audio chunk through VAD and barge-in detection."""
        # 1. Barge-in detection during assistant speech
        if self.is_assistant_speaking:
            if self.vad.is_barge_in_speech(chunk):
                self.barge_in_consecutive_frames += 1
                if self.barge_in_consecutive_frames >= self.barge_in_debounce_required:
                    logger.info("Barge-in speech detected! Aborting assistant playback immediately.")
                    self.barge_in_consecutive_frames = 0
                    self.abort_playback()
                    if self.on_barge_in:
                        self.on_barge_in()
            else:
                self.barge_in_consecutive_frames = max(0, self.barge_in_consecutive_frames - 1)
            return

        # 2. Normal speech capture when assistant is not speaking
        vad_result = self.vad.process_frame(chunk)
        event = vad_result["event"]

        if event == "speech_start":
            if self.on_speech_start:
                self.on_speech_start()
        elif event == "speech_end":
            speech_audio = vad_result["audio"]
            if speech_audio is not None and len(speech_audio) > 0:
                if self.on_speech_end:
                    self.on_speech_end(speech_audio)

    def enqueue_playback(self, audio_array: np.ndarray, sample_rate: int) -> None:
        """Enqueue synthesized audio segment for continuous playback."""
        if not self.is_running or self.interruption_event.is_set():
            return
        if audio_array is None or len(audio_array) == 0:
            return
        self.playback_queue.put((audio_array, sample_rate))

    def abort_playback(self) -> None:
        """Instantly stop playback, flush queues, and set the interruption event."""
        self.interruption_event.set()
        self.is_assistant_speaking = False

        # Drain pending audio from queue
        while not self.playback_queue.empty():
            try:
                self.playback_queue.get_nowait()
                self.playback_queue.task_done()
            except Exception:
                break

        # Stop active sounddevice output
        try:
            sd.stop()
        except Exception:
            pass

    def _playback_loop(self) -> None:
        """Worker thread executing queued audio playback."""
        while self.is_running:
            try:
                item = self.playback_queue.get(timeout=0.05)
            except queue.Empty:
                if self.playback_queue.empty() and not self.interruption_event.is_set():
                    self.is_assistant_speaking = False
                continue

            if self.interruption_event.is_set():
                self.playback_queue.task_done()
                continue

            audio_data, sample_rate = item
            self.is_assistant_speaking = True

            try:
                # Play audio block
                sd.play(audio_data, samplerate=sample_rate, device=self.output_device)

                # Monitor playback duration while allowing instant interruption
                duration = len(audio_data) / sample_rate
                start_time = time.time()
                while time.time() - start_time < duration:
                    if self.interruption_event.is_set():
                        sd.stop()
                        break
                    time.sleep(0.01)

            except Exception as exc:
                logger.debug("Playback error: %s", exc)
            finally:
                self.playback_queue.task_done()

        self.is_assistant_speaking = False

    def reset_interruption(self) -> None:
        """Reset interruption state for the next turn."""
        self.interruption_event.clear()
        self.barge_in_consecutive_frames = 0
