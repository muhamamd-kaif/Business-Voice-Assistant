"""Deterministic fake transcriber for offline unit tests."""

from __future__ import annotations

from bva.asr.transcriber import MAX_AUDIO_BYTES, ASRError


class FakeTranscriber:
    """In-memory Transcriber returning a scripted transcript."""

    def __init__(
        self,
        *,
        transcript: str = "",
        error: Exception | None = None,
    ) -> None:
        self.transcript = transcript
        self.error = error
        self.calls: list[tuple[bytes, str, str | None]] = []

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "audio.wav",
        prompt: str | None = None,
    ) -> str:
        """Record the call, validate audio size, and return scripted text."""
        self.calls.append((audio_bytes, filename, prompt))
        if not audio_bytes:
            raise ASRError("Audio recording is empty.")
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            raise ASRError(
                f"Audio file exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MB limit."
            )
        if self.error is not None:
            raise self.error
        return self.transcript
