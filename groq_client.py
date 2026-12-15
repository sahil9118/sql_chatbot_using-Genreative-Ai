"""Reusable Groq chat-completion, streaming, and Whisper speech-to-text client."""

from __future__ import annotations

import io
import os
import threading
from typing import Any, Generator

from dotenv import load_dotenv
from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq

load_dotenv(override=True)

DEFAULT_MODEL = "llama-3.3-70b-versatile"
FALLBACK_MODELS = ["llama-3.1-8b-instant", "qwen/qwen3.8-27b"]
DEFAULT_WHISPER_MODEL = "whisper-large-v3-turbo"


class GroqRequestError(RuntimeError):
    """A friendly error raised for Groq request failures."""


def get_groq_client() -> Groq:
    """Instantiate and return the Groq SDK client."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise GroqRequestError("GROQ_API_KEY is not configured.")
    return Groq(api_key=api_key, timeout=30.0, max_retries=1)


def generate_response(messages: list[dict[str, str]], model: str | None = None) -> str:
    """Send chat messages to Groq and return the assistant response with fallback."""
    client = get_groq_client()
    target_model = model or os.getenv("GROQ_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    models_to_try = [target_model] + [m for m in FALLBACK_MODELS if m != target_model]

    last_error: Exception | None = None
    for candidate_model in models_to_try:
        try:
            completion = client.chat.completions.create(
                model=candidate_model,
                messages=messages,
                temperature=0.1,
            )
            content = completion.choices[0].message.content
            if not content:
                raise GroqRequestError("Groq returned an empty response.")
            return content.strip()
        except APIStatusError as exc:
            if exc.status_code == 404:
                last_error = exc
                continue
            raise GroqRequestError(f"Groq API error ({exc.status_code}): {exc.message}") from exc
        except APITimeoutError as exc:
            raise GroqRequestError("The Groq request timed out. Please try again.") from exc
        except APIConnectionError as exc:
            raise GroqRequestError("Could not connect to Groq. Please try again.") from exc
        except GroqRequestError:
            raise
        except Exception as exc:
            raise GroqRequestError(f"Groq returned an unexpected response: {exc}") from exc

    if last_error:
        raise GroqRequestError(f"None of the candidate models succeeded. Last error: {last_error}")
    raise GroqRequestError("Groq request could not be processed.")


def stream_response(
    messages: list[dict[str, str]],
    model: str | None = None,
    stop_event: threading.Event | None = None,
) -> Generator[str, None, None]:
    """Stream chat completion tokens from Groq, respecting cancellation for barge-in."""
    client = get_groq_client()
    target_model = model or os.getenv("GROQ_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    models_to_try = [target_model] + [m for m in FALLBACK_MODELS if m != target_model]

    stream = None
    for candidate_model in models_to_try:
        try:
            stream = client.chat.completions.create(
                model=candidate_model,
                messages=messages,
                temperature=0.2,
                stream=True,
            )
            break
        except APIStatusError as exc:
            if exc.status_code == 404:
                continue
            raise GroqRequestError(f"Groq stream error: {exc.message}") from exc
        except Exception as exc:
            raise GroqRequestError(f"Failed to initiate Groq stream: {exc}") from exc

    if stream is None:
        raise GroqRequestError("Failed to initiate Groq stream with available models.")

    try:
        for chunk in stream:
            if stop_event is not None and stop_event.is_set():
                break
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta
    except Exception as exc:
        if stop_event is not None and stop_event.is_set():
            return
        raise GroqRequestError(f"Groq stream interrupted: {exc}") from exc


def transcribe_audio(
    audio_data: bytes | io.BytesIO | tuple[str, bytes],
    model: str | None = None,
    language: str = "en",
    prompt: str = "Voice query about database products, customers, orders.",
) -> str:
    """Transcribe audio bytes using Groq Whisper API (whisper-large-v3-turbo or whisper-large-v3)."""
    client = get_groq_client()
    whisper_model = model or os.getenv("GROQ_WHISPER_MODEL", DEFAULT_WHISPER_MODEL).strip() or DEFAULT_WHISPER_MODEL

    # Prepare file payload
    if hasattr(audio_data, "getvalue"):
        file_payload = ("audio.wav", audio_data.getvalue(), "audio/wav")
    elif hasattr(audio_data, "read"):
        if hasattr(audio_data, "seek"):
            audio_data.seek(0)
        file_payload = ("audio.wav", audio_data.read(), "audio/wav")
    elif isinstance(audio_data, tuple):
        file_payload = audio_data
    elif isinstance(audio_data, io.BytesIO):
        audio_data.seek(0)
        file_payload = ("audio.wav", audio_data.read(), "audio/wav")
    elif isinstance(audio_data, (bytes, bytearray)):
        file_payload = ("audio.wav", bytes(audio_data), "audio/wav")
    else:
        raise ValueError("Unsupported audio_data type for transcription.")

    try:
        transcription = client.audio.transcriptions.create(
            file=file_payload,
            model=whisper_model,
            response_format="text",
            language=language,
            prompt=prompt,
        )
        if isinstance(transcription, str):
            return transcription.strip()
        text = getattr(transcription, "text", "")
        return str(text).strip()
    except APITimeoutError as exc:
        raise GroqRequestError("Groq Whisper transcription timed out.") from exc
    except APIConnectionError as exc:
        raise GroqRequestError("Could not connect to Groq Whisper.") from exc
    except APIStatusError as exc:
        raise GroqRequestError(f"Groq Whisper API error ({exc.status_code}): {exc.message}") from exc
    except Exception as exc:
        raise GroqRequestError(f"Whisper transcription failed: {exc}") from exc
