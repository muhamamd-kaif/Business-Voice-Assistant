"""Phase 6 speech-to-text (ASR) package."""

from bva.asr.fake_transcriber import FakeTranscriber
from bva.asr.groq_whisper import DEFAULT_WHISPER_MODEL, GroqWhisperTranscriber
from bva.asr.transcriber import (
    MAX_AUDIO_BYTES,
    MAX_GLOSSARY_CHARS,
    ASRError,
    Transcriber,
    build_shop_glossary,
)

__all__ = [
    "ASRError",
    "DEFAULT_WHISPER_MODEL",
    "FakeTranscriber",
    "GroqWhisperTranscriber",
    "MAX_AUDIO_BYTES",
    "MAX_GLOSSARY_CHARS",
    "Transcriber",
    "build_shop_glossary",
]
