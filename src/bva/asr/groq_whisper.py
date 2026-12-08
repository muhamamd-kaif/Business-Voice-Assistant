"""Groq Whisper implementation of the Transcriber interface."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from groq import Groq

from bva.asr.transcriber import MAX_AUDIO_BYTES, MAX_GLOSSARY_CHARS, ASRError

DEFAULT_WHISPER_MODEL = "whisper-large-v3-turbo"
ROMAN_URDU_PROMPT_SEED = (
    "Ali ko 2 kilo chawal udhaar do. Bilal ne 300 rupay diye. Usman ke khate mein anday likh do."
)


def _build_whisper_prompt(glossary: str | None) -> str:
    """Combine the Roman-Urdu script seed with the shop glossary within MAX_GLOSSARY_CHARS."""
    seed = ROMAN_URDU_PROMPT_SEED
    if not glossary or not glossary.strip():
        return seed[:MAX_GLOSSARY_CHARS]
    combined = f"{seed} {glossary.strip()}"
    if len(combined) <= MAX_GLOSSARY_CHARS:
        return combined
    return combined[:MAX_GLOSSARY_CHARS].rstrip(" ,")


class GroqWhisperTranscriber:
    """Transcriber backed by Groq's Whisper audio transcriptions endpoint."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        language: str | None = None,
        client: Any | None = None,
        load_env: bool = True,
    ) -> None:
        if load_env and client is None and api_key is None:
            load_dotenv()

        self.model = model or os.environ.get("GROQ_WHISPER_MODEL") or DEFAULT_WHISPER_MODEL
        raw_lang = (
            language
            if language is not None
            else os.environ.get("GROQ_WHISPER_LANGUAGE", "")
        )
        self.language: str | None = raw_lang.strip() or None

        if client is not None:
            self._client = client
            return

        resolved_key = (
            api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")
        ).strip()
        if not resolved_key:
            raise ASRError("GROQ_API_KEY is missing. Set it in .env or pass api_key.")
        self._client = Groq(api_key=resolved_key)

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "audio.wav",
        prompt: str | None = None,
    ) -> str:
        """Send audio bytes to Groq Whisper and return the transcribed text."""
        if not audio_bytes:
            raise ASRError("Audio recording is empty.")
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise ASRError(
                f"Audio file exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MB limit."
            )

        kwargs: dict[str, Any] = {
            "model": self.model,
            "file": (filename, audio_bytes),
            "prompt": _build_whisper_prompt(prompt),
        }
        if self.language is not None:
            kwargs["language"] = self.language

        try:
            response = self._client.audio.transcriptions.create(**kwargs)
            text = getattr(response, "text", response)
        except Exception as exc:  # pragma: no cover - defensive wrap around SDK errors
            raise ASRError(f"Groq Whisper transcription failed: {exc}") from exc

        cleaned = str(text).strip() if text is not None else ""
        if not cleaned:
            raise ASRError("Groq Whisper returned an empty transcript.")
        return cleaned
