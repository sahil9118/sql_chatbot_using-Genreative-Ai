"""Voice Activity Detection (VAD) module using Silero VAD with fallback."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Tuple

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
FRAME_SIZE = 512  # 32 ms at 16000 Hz


class SileroVADWrapper:
    """Wrapper around Silero VAD supporting ONNX and PyTorch backends."""

    def __init__(self, use_onnx: bool = True):
        self.model = None
        self.backend = None
        self._init_model(use_onnx)

    def _init_model(self, use_onnx: bool) -> None:
        if use_onnx:
            try:
                import silero_vad

                self.model = silero_vad.load_silero_vad(onnx=True)
                self.backend = "onnx"
                logger.info("Silero VAD initialized with ONNX runtime backend.")
                return
            except Exception as exc:
                logger.warning("Failed to load Silero VAD with ONNX (%s). Trying PyTorch...", exc)

        try:
            import silero_vad

            self.model = silero_vad.load_silero_vad(onnx=False)
            self.backend = "torch"
            logger.info("Silero VAD initialized with PyTorch backend.")
        except Exception as exc:
            logger.warning("Failed to load Silero VAD with PyTorch (%s). Falling back to RMS energy VAD.", exc)
            self.backend = "energy"

    def predict_speech_prob(self, audio_chunk: np.ndarray) -> float:
        """Return speech probability between 0.0 and 1.0 for a 512-sample float32 chunk."""
        if self.backend == "energy" or self.model is None:
            # Energy-based fallback
            rms = np.sqrt(np.mean(audio_chunk**2) + 1e-12)
            # Map RMS roughly 0.01..0.08 to 0.0..1.0
            prob = float(np.clip((rms - 0.005) / 0.04, 0.0, 1.0))
            return prob

        try:
            import torch

            if audio_chunk.dtype != np.float32:
                audio_chunk = audio_chunk.astype(np.float32)

            # Flatten to 1D if stereo or 2D
            if audio_chunk.ndim > 1:
                audio_chunk = audio_chunk.flatten()

            tensor_chunk = torch.from_numpy(audio_chunk)
            prob = self.model(tensor_chunk, SAMPLE_RATE)
            return float(prob.item() if hasattr(prob, "item") else prob)
        except Exception as exc:
            logger.debug("VAD prediction error: %s", exc)
            # Energy fallback on error
            rms = np.sqrt(np.mean(audio_chunk**2) + 1e-12)
            return float(np.clip((rms - 0.005) / 0.04, 0.0, 1.0))


class VoiceActivityDetector:
    """Stateful VAD processing streaming 512-sample audio frames."""

    def __init__(
        self,
        speech_threshold: float = 0.5,
        barge_in_threshold: float = 0.65,
        min_speech_frames: int = 3,  # ~96ms sustained speech
        silence_timeout_sec: float = 0.65,  # 650ms silence to mark end of utterance
    ):
        self.speech_threshold = float(os.getenv("VAD_SPEECH_THRESHOLD", str(speech_threshold)))
        self.barge_in_threshold = float(os.getenv("VAD_BARGE_IN_THRESHOLD", str(barge_in_threshold)))
        self.min_speech_frames = min_speech_frames
        self.silence_timeout_sec = float(os.getenv("VAD_SILENCE_TIMEOUT", str(silence_timeout_sec)))

        self.vad = SileroVADWrapper(use_onnx=True)
        self.reset()

    def reset(self) -> None:
        """Reset internal speech accumulation buffers and state."""
        self.is_speaking = False
        self.consecutive_speech_frames = 0
        self.last_speech_time = 0.0
        self.speech_buffer: list[np.ndarray] = []
        self.preroll_buffer: list[np.ndarray] = []  # Keep ~200ms of preroll audio before speech start

    def is_barge_in_speech(self, audio_chunk: np.ndarray) -> bool:
        """Fast check to determine if audio input qualifies as an interruption / barge-in."""
        prob = self.vad.predict_speech_prob(audio_chunk)
        return prob >= self.barge_in_threshold

    def process_frame(self, audio_chunk: np.ndarray) -> dict[str, Any]:
        """Process one 512-sample chunk and return state updates."""
        prob = self.vad.predict_speech_prob(audio_chunk)
        now = time.time()
        is_frame_speech = prob >= self.speech_threshold

        result = {
            "speech_prob": prob,
            "is_frame_speech": is_frame_speech,
            "event": "none",
            "audio": None,
        }

        # Keep a rolling ~200ms preroll buffer (~6 frames)
        self.preroll_buffer.append(audio_chunk.copy())
        if len(self.preroll_buffer) > 6:
            self.preroll_buffer.pop(0)

        if is_frame_speech:
            self.consecutive_speech_frames += 1
            self.last_speech_time = now

            if not self.is_speaking:
                if self.consecutive_speech_frames >= self.min_speech_frames:
                    self.is_speaking = True
                    # Prepend preroll buffer so the first word isn't clipped
                    self.speech_buffer = list(self.preroll_buffer)
                    result["event"] = "speech_start"
            else:
                self.speech_buffer.append(audio_chunk.copy())
                result["event"] = "speaking"
        else:
            self.consecutive_speech_frames = max(0, self.consecutive_speech_frames - 1)

            if self.is_speaking:
                self.speech_buffer.append(audio_chunk.copy())
                silence_duration = now - self.last_speech_time

                if silence_duration >= self.silence_timeout_sec:
                    # User finished speaking
                    self.is_speaking = False
                    full_audio = (
                        np.concatenate(self.speech_buffer)
                        if self.speech_buffer
                        else np.array([], dtype=np.float32)
                    )
                    self.speech_buffer = []
                    self.preroll_buffer = []
                    result["event"] = "speech_end"
                    result["audio"] = full_audio
                else:
                    result["event"] = "speaking"
            else:
                result["event"] = "silence"

        return result
