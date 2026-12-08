"""Offline unit tests for Phase 6 ASR, glossary, and UI transcribe handler."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from bva.asr import (
    DEFAULT_WHISPER_MODEL,
    MAX_AUDIO_BYTES,
    MAX_GLOSSARY_CHARS,
    ASRError,
    FakeTranscriber,
    GroqWhisperTranscriber,
    Transcriber,
    build_shop_glossary,
)
from bva.asr.groq_whisper import ROMAN_URDU_PROMPT_SEED
from bva.services import ProposalStore, add_customer, add_item
from bva.ui.handlers import process_command, transcribe_audio


@pytest.fixture
def asr_conn(db_conn: sqlite3.Connection) -> sqlite3.Connection:
    """Populate a temporary DB with representative kiryana items and customers."""
    add_item(
        db_conn,
        name="chawal",
        aliases=["rice", "basmati"],
        unit="kg",
        price=280,
        stock=50,
        reorder_level=10,
    )
    add_item(
        db_conn,
        name="anday",
        aliases=["eggs"],
        unit="dozen",
        price=360,
        stock=20,
        reorder_level=5,
    )
    add_customer(db_conn, name="Ali Raza", aliases=["Ali"])
    add_customer(db_conn, name="Bilal Ahmed", aliases=["Bilal"])
    return db_conn


def test_fake_transcriber_satisfies_protocol() -> None:
    transcriber = FakeTranscriber(transcript="hello")
    assert isinstance(transcriber, Transcriber)


def test_build_shop_glossary_includes_db_names_and_caps_at_200_chars(
    asr_conn: sqlite3.Connection,
) -> None:
    glossary = build_shop_glossary(asr_conn)
    assert "chawal" in glossary
    assert "basmati" in glossary
    assert "Ali Raza" in glossary
    assert "Bilal" in glossary
    assert len(glossary) <= MAX_GLOSSARY_CHARS

    # Add many more items/customers to force truncation at 200 chars
    for idx in range(25):
        add_item(
            asr_conn,
            name=f"extra_kiryana_item_{idx:02d}",
            aliases=[f"alias_long_name_{idx:02d}"],
            unit="kg",
            price=100,
            stock=10,
            reorder_level=2,
        )
    capped = build_shop_glossary(asr_conn)
    assert len(capped) <= MAX_GLOSSARY_CHARS
    assert len(capped) > 0


def test_transcribe_audio_passes_glossary_and_flows_to_process_command(
    asr_conn: sqlite3.Connection,
) -> None:
    fake = FakeTranscriber(transcript="Ali ke khate mein 2 kilo chawal likh do")
    res = transcribe_audio(asr_conn, b"RIFFfakewavbytes", fake, filename="cmd.wav")

    assert res.ok is True
    assert res.transcript == "Ali ke khate mein 2 kilo chawal likh do"
    assert len(fake.calls) == 1
    _, filename, prompt = fake.calls[0]
    assert filename == "cmd.wav"
    assert prompt is not None
    assert "chawal" in prompt
    assert "Ali Raza" in prompt

    store = ProposalStore()
    tx_before = asr_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]
    ui_res = process_command(asr_conn, store, res.transcript)
    assert ui_res.parsed.intent == "credit_sale"
    assert ui_res.proposal is not None
    assert ui_res.proposal.total_amount == 560
    assert asr_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == tx_before


def test_transcribe_audio_rejects_empty_and_oversized_audio(
    asr_conn: sqlite3.Connection,
) -> None:
    fake = FakeTranscriber(transcript="should not be called")

    empty_res = transcribe_audio(asr_conn, b"", fake)
    assert empty_res.ok is False
    assert empty_res.error is not None and "empty" in empty_res.error.lower()
    assert len(fake.calls) == 0

    oversized = b"x" * (MAX_AUDIO_BYTES + 1)
    big_res = transcribe_audio(asr_conn, oversized, fake)
    assert big_res.ok is False
    assert big_res.error is not None and "25 MB" in big_res.error
    assert len(fake.calls) == 0


def test_transcribe_audio_handles_errors_without_crashing(
    asr_conn: sqlite3.Connection,
) -> None:
    failing = FakeTranscriber(error=ASRError("network down"))
    res1 = transcribe_audio(asr_conn, b"audio", failing)
    assert res1.ok is False
    assert res1.error == "network down"

    unexpected = FakeTranscriber(error=RuntimeError("boom"))
    res2 = transcribe_audio(asr_conn, b"audio", unexpected)
    assert res2.ok is False
    assert res2.error == "boom"

    unconfigured = transcribe_audio(asr_conn, b"audio", None)
    assert unconfigured.ok is False
    assert unconfigured.error is not None


def test_groq_whisper_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ASRError, match="GROQ_API_KEY"):
        GroqWhisperTranscriber(load_env=False)


def test_groq_whisper_passes_language_model_and_prompt_to_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_kwargs: dict = {}

    class _FakeTranscriptions:
        def create(self, **kwargs):
            recorded_kwargs.update(kwargs)
            return SimpleNamespace(text="2 kilo chawal")

    fake_sdk = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=_FakeTranscriptions())
    )
    monkeypatch.delenv("GROQ_WHISPER_MODEL", raising=False)
    monkeypatch.setenv("GROQ_WHISPER_LANGUAGE", "ur")

    transcriber = GroqWhisperTranscriber(client=fake_sdk, load_env=False)
    out = transcriber.transcribe(b"wavbytes", filename="voice.wav", prompt="chawal, Ali")

    assert out == "2 kilo chawal"
    assert recorded_kwargs["model"] == DEFAULT_WHISPER_MODEL
    assert recorded_kwargs["language"] == "ur"
    assert ROMAN_URDU_PROMPT_SEED in recorded_kwargs["prompt"]
    assert "chawal, Ali" in recorded_kwargs["prompt"]
    assert len(recorded_kwargs["prompt"]) <= MAX_GLOSSARY_CHARS
    assert recorded_kwargs["file"] == ("voice.wav", b"wavbytes")

    # Empty or unset GROQ_WHISPER_LANGUAGE omits language (auto-detect) and still sends seed
    for empty_val in (None, "", "   "):
        recorded_kwargs.clear()
        if empty_val is None:
            monkeypatch.delenv("GROQ_WHISPER_LANGUAGE", raising=False)
        else:
            monkeypatch.setenv("GROQ_WHISPER_LANGUAGE", empty_val)
        auto_transcriber = GroqWhisperTranscriber(client=fake_sdk, load_env=False)
        auto_transcriber.transcribe(b"wavbytes")
        assert "language" not in recorded_kwargs
        assert recorded_kwargs["prompt"] == ROMAN_URDU_PROMPT_SEED

    # Long glossary + seed stays within MAX_GLOSSARY_CHARS (200)
    recorded_kwargs.clear()
    long_glossary = ", ".join(f"item_{i:02d}" for i in range(40))
    auto_transcriber = GroqWhisperTranscriber(
        client=fake_sdk, language="en", load_env=False
    )
    auto_transcriber.transcribe(b"wavbytes", prompt=long_glossary)
    assert recorded_kwargs["language"] == "en"
    assert ROMAN_URDU_PROMPT_SEED in recorded_kwargs["prompt"]
    assert len(recorded_kwargs["prompt"]) <= MAX_GLOSSARY_CHARS
