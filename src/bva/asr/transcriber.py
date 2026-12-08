"""Provider-agnostic ASR interface, constants, and DB shop glossary builder."""

from __future__ import annotations

import sqlite3
from typing import Protocol, runtime_checkable

from bva.services import list_customers, list_items

# Verified Groq Speech-to-Text Free Tier maximum file size (25 MB).
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_GLOSSARY_CHARS = 200


class ASRError(RuntimeError):
    """Raised when audio validation or speech-to-text transcription fails."""


@runtime_checkable
class Transcriber(Protocol):
    """Provider-agnostic speech-to-text interface."""

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "audio.wav",
        prompt: str | None = None,
    ) -> str:
        """Transcribe raw audio bytes into text."""
        ...


def build_shop_glossary(
    conn: sqlite3.Connection, *, max_chars: int = MAX_GLOSSARY_CHARS
) -> str:
    """Build a bounded Whisper prompt hint from DB item and customer names/aliases."""
    if max_chars <= 0:
        return ""

    seen: set[str] = set()
    terms: list[str] = []

    def _add_term(raw: str) -> None:
        cleaned = raw.strip()
        if not cleaned:
            return
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            terms.append(cleaned)

    for item in list_items(conn):
        _add_term(item.name)
        for alias in item.aliases:
            _add_term(alias)

    for customer in list_customers(conn):
        _add_term(customer.name)
        for alias in customer.aliases:
            _add_term(alias)

    out = ""
    for term in terms:
        candidate = term if not out else f"{out}, {term}"
        if len(candidate) <= max_chars:
            out = candidate
        elif not out:
            return term[:max_chars]
        else:
            break
    return out
