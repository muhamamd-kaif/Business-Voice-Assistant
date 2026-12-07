"""Offline unit tests for Phase 3b LLM parser wrapper, FakeLLMClient, GroqLLMClient, and source field."""

from __future__ import annotations

import json
import sqlite3
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from bva.llm import (
    DEFAULT_GROQ_MODEL,
    FakeLLMClient,
    GroqLLMClient,
    LLMClient,
    LLMError,
    LLMParsedPayload,
    build_user_prompt,
    load_system_prompt,
    parse_command_hybrid,
    parse_llm_json,
    parse_with_llm,
)
from bva.nlp import parse_command, proposal_from_parsed
from bva.nlp.parser import PAYMENT_TYPE_QUESTION
from bva.services import (
    ProposalStore,
    ValidationError as ServiceValidationError,
    add_customer,
    add_item,
)


@pytest.fixture
def llm_conn(db_conn: sqlite3.Connection) -> sqlite3.Connection:
    """Populate a temporary database with representative kiryana items and customers."""
    add_item(
        db_conn,
        name="chawal",
        aliases=["rice", "chaawal", "basmati"],
        unit="kg",
        price=280,
        stock=50,
        reorder_level=10,
    )
    add_item(
        db_conn,
        name="anday",
        aliases=["eggs", "anda"],
        unit="dozen",
        price=360,
        stock=20,
        reorder_level=5,
    )
    add_item(
        db_conn,
        name="chini",
        aliases=["sugar", "cheeni"],
        unit="kg",
        price=160,
        stock=40,
        reorder_level=8,
    )
    add_customer(db_conn, name="Ali Raza", aliases=["ali", "ali bhai"])
    add_customer(db_conn, name="Bilal", aliases=["bilal khan"])
    return db_conn


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def test_load_system_prompt_reads_parse_system_md() -> None:
    text = load_system_prompt()
    assert "credit_sale" in text
    assert "undo_last" in text
    assert "Never output prices" in text


def test_load_system_prompt_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_system_prompt(tmp_path / "does_not_exist.md")


def test_build_user_prompt_includes_normalised_when_different() -> None:
    prompt = build_user_prompt("do kilo chawal", normalised_text="2 kg chawal")
    assert "Command: do kilo chawal" in prompt
    assert "Normalised: 2 kg chawal" in prompt

    same = build_user_prompt("2 kg chawal", normalised_text="2 kg chawal")
    assert same == "Command: 2 kg chawal"


# ---------------------------------------------------------------------------
# Strict Pydantic validation (Hard Rules 4 & 5)
# ---------------------------------------------------------------------------


def test_parse_llm_json_accepts_valid_and_fenced_json() -> None:
    fenced = """```json
    {
      "intent": "credit_sale",
      "customer": "Ali",
      "items": [{"name": "chawal", "quantity": 2, "unit": "kg"}],
      "payment_type": "credit",
      "amount": null,
      "date": null
    }
    ```"""
    payload = parse_llm_json(fenced)
    assert isinstance(payload, LLMParsedPayload)
    assert payload.intent == "credit_sale"
    assert payload.customer == "Ali"
    assert payload.items[0].quantity == Decimal("2")


@pytest.mark.parametrize(
    "bad_payload",
    [
        # Extra price/rate/total fields must be rejected (Hard Rule 4 & 5)
        {
            "intent": "cash_sale",
            "customer": None,
            "items": [{"name": "chawal", "quantity": 1, "unit": "kg", "price": 280}],
            "payment_type": "cash",
            "amount": None,
            "date": None,
        },
        {
            "intent": "cash_sale",
            "customer": None,
            "items": [{"name": "chawal", "quantity": 1, "unit": "kg"}],
            "payment_type": "cash",
            "amount": None,
            "date": None,
            "total": 280,
        },
        # Float amount must be rejected (Hard Rule 3)
        {
            "intent": "payment_received",
            "customer": "Ali",
            "items": [],
            "payment_type": "cash",
            "amount": 500.5,
            "date": None,
        },
        # Boolean amount or quantity must be rejected
        {
            "intent": "payment_received",
            "customer": "Ali",
            "items": [],
            "payment_type": "cash",
            "amount": True,
            "date": None,
        },
        {
            "intent": "cash_sale",
            "customer": None,
            "items": [{"name": "chawal", "quantity": 0, "unit": "kg"}],
            "payment_type": "cash",
            "amount": None,
            "date": None,
        },
        # Invalid date format
        {
            "intent": "daily_summary",
            "customer": None,
            "items": [],
            "payment_type": "unknown",
            "amount": None,
            "date": "07-12-2026",
        },
        # Unknown intent outside enum
        {
            "intent": "delete_ledger",
            "customer": None,
            "items": [],
            "payment_type": "unknown",
            "amount": None,
            "date": None,
        },
    ],
)
def test_parse_llm_json_rejects_invalid_payloads(bad_payload: dict) -> None:
    with pytest.raises((ValidationError, ValueError)):
        parse_llm_json(json.dumps(bad_payload))


# ---------------------------------------------------------------------------
# FakeLLMClient + parse_with_llm
# ---------------------------------------------------------------------------


def test_fake_client_satisfies_protocol() -> None:
    client = FakeLLMClient()
    assert isinstance(client, LLMClient)


def test_parse_with_llm_credit_sale_resolves_and_builds_proposal(
    llm_conn: sqlite3.Connection,
) -> None:
    fake = FakeLLMClient(
        default_response={
            "intent": "credit_sale",
            "customer": "Ali",
            "items": [
                {"name": "chawal", "quantity": 2, "unit": "kg"},
                {"name": "anday", "quantity": 1, "unit": "dozen"},
            ],
            "payment_type": "credit",
            "amount": None,
            "date": None,
        }
    )
    parsed = parse_with_llm(llm_conn, "Ali ke khate mein 2 kilo chawal 1 darjan anday", fake)

    assert parsed.source == "llm"
    assert parsed.intent == "credit_sale"
    assert parsed.understood is True
    assert parsed.is_ready is True
    assert parsed.customer_resolution is not None
    assert parsed.customer_resolution.match is not None
    assert parsed.customer_resolution.match.name == "Ali Raza"
    assert len(parsed.items) == 2

    store = ProposalStore()
    proposal = proposal_from_parsed(llm_conn, store, parsed)
    assert proposal.type == "credit_sale"
    assert proposal.total_amount == 2 * 280 + 1 * 360


def test_parse_with_llm_asks_payment_type_when_customer_named_and_unknown_type(
    llm_conn: sqlite3.Connection,
) -> None:
    fake = FakeLLMClient(
        default_response={
            "intent": "cash_sale",
            "customer": "Ali",
            "items": [{"name": "chini", "quantity": 1, "unit": "kg"}],
            "payment_type": "unknown",
            "amount": None,
            "date": None,
        }
    )
    parsed = parse_with_llm(llm_conn, "Ali ko 1 kg chini", fake)
    assert parsed.source == "llm"
    assert parsed.intent == "sale"
    assert "payment_type" in parsed.missing_slots
    assert PAYMENT_TYPE_QUESTION in parsed.questions


def test_parse_with_llm_payment_received_and_queries(
    llm_conn: sqlite3.Connection,
) -> None:
    fake = FakeLLMClient(
        responses={
            "paise": {
                "intent": "payment_received",
                "customer": "Bilal",
                "items": [],
                "payment_type": "cash",
                "amount": 1500,
                "date": None,
            },
            "kitna": {
                "intent": "balance_query",
                "customer": "Ali",
                "items": [],
                "payment_type": "unknown",
                "amount": None,
                "date": None,
            },
            "bache": {
                "intent": "stock_query",
                "customer": None,
                "items": [{"name": "chawal", "quantity": None, "unit": None}],
                "payment_type": "unknown",
                "amount": None,
                "date": None,
            },
            "hisab": {
                "intent": "daily_summary",
                "customer": None,
                "items": [],
                "payment_type": "unknown",
                "amount": None,
                "date": "2026-12-07",
            },
            "wapas": {
                "intent": "undo_last",
                "customer": None,
                "items": [],
                "payment_type": "unknown",
                "amount": None,
                "date": None,
            },
        }
    )

    pay = parse_with_llm(llm_conn, "Bilal ne paise diye 1500", fake)
    assert pay.source == "llm"
    assert pay.intent == "payment_received"
    assert pay.amount == 1500
    assert pay.is_ready is True

    bal = parse_with_llm(llm_conn, "Ali ka kitna", fake)
    assert bal.source == "llm"
    assert bal.intent == "balance_query"
    assert bal.is_ready is True

    stk = parse_with_llm(llm_conn, "chawal kitne bache", fake)
    assert stk.source == "llm"
    assert stk.intent == "stock_query"
    assert stk.items[0].resolution is not None
    assert stk.items[0].resolution.match is not None
    assert stk.items[0].resolution.match.name == "chawal"
    assert stk.is_ready is True

    summary = parse_with_llm(llm_conn, "aaj ka hisab", fake)
    assert summary.source == "llm"
    assert summary.intent == "daily_summary"
    assert summary.target_date == "2026-12-07"

    undo = parse_with_llm(llm_conn, "pichla wapas", fake)
    assert undo.source == "llm"
    assert undo.intent == "undo_last"
    assert undo.is_ready is True


def test_parse_with_llm_handles_bad_json_and_errors_safely(
    llm_conn: sqlite3.Connection,
) -> None:
    bad_json_client = FakeLLMClient(default_response="not valid json at all")
    res1 = parse_with_llm(llm_conn, "kuch ajeeb baat", bad_json_client)
    assert res1.source == "rules"
    assert res1.intent == "unknown"
    assert res1.understood is False

    err_client = FakeLLMClient(error=LLMError("timeout"))
    res2 = parse_with_llm(llm_conn, "kuch ajeeb baat", err_client)
    assert res2.source == "rules"
    assert res2.intent == "unknown"
    assert res2.understood is False

    empty_res = parse_with_llm(llm_conn, "   ", err_client)
    assert empty_res.source == "llm"
    assert empty_res.understood is False
    assert len(err_client.calls) == 1  # empty input did not invoke LLM


def test_parse_with_llm_falls_back_to_rules_on_unknown_or_validation_error(
    llm_conn: sqlite3.Connection,
) -> None:
    unknown_client = FakeLLMClient(
        default_response={
            "intent": "unknown",
            "customer": None,
            "items": [],
            "payment_type": "unknown",
            "amount": None,
            "date": None,
        }
    )
    res_unknown = parse_with_llm(llm_conn, "Bilal ne 300 rupay diye", unknown_client)
    assert res_unknown.source == "rules"
    assert res_unknown.intent == "payment_received"
    assert res_unknown.understood is True
    assert res_unknown.amount == 300

    invalid_client = FakeLLMClient(
        default_response={
            "intent": "credit_sale",
            "customer": "Ali",
            "items": [{"name": "chawal", "quantity": 2, "unit": "kg", "price": 280}],
            "payment_type": "credit",
            "amount": None,
            "date": None,
        }
    )
    res_invalid = parse_with_llm(
        llm_conn, "Ali ko 2 kilo chawal udhaar do", invalid_client
    )
    assert res_invalid.source == "rules"
    assert res_invalid.intent == "credit_sale"
    assert res_invalid.understood is True


# ---------------------------------------------------------------------------
# Hybrid fallback & source field tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("utterance", "expected_intent"),
    [
        ("Ali ke khate mein 2 kilo chawal likh do", "credit_sale"),
        ("2 kilo chawal cash sale", "cash_sale"),
        ("Bilal ne 500 diye", "payment_received"),
        ("10 kg chawal khareeda", "stock_purchase"),
        ("Ali ka udhaar kitna hai", "balance_query"),
        ("chawal ka stock kitna hai", "stock_query"),
        ("aaj ka hisab", "daily_summary"),
        ("undo", "undo_last"),
        ("kuch samajh na aane wali baat", "unknown"),
    ],
)
def test_rule_parser_sets_source_rules(
    llm_conn: sqlite3.Connection, utterance: str, expected_intent: str
) -> None:
    parsed = parse_command(llm_conn, utterance)
    assert parsed.intent == expected_intent
    assert parsed.source == "rules"


def test_parse_command_hybrid_prefers_rules_and_falls_back_to_llm(
    llm_conn: sqlite3.Connection,
) -> None:
    fake = FakeLLMClient(
        default_response={
            "intent": "balance_query",
            "customer": "Ali",
            "items": [],
            "payment_type": "unknown",
            "amount": None,
            "date": None,
        }
    )

    # Clear rule match -> no LLM call
    rule_hit = parse_command_hybrid(llm_conn, "Ali ka udhaar kitna hai", fake)
    assert rule_hit.source == "rules"
    assert rule_hit.intent == "balance_query"
    assert len(fake.calls) == 0

    # Unrecognised phrasing -> falls back to LLM
    llm_hit = parse_command_hybrid(llm_conn, "zara check karna Ali ka kya scene hai", fake)
    assert llm_hit.source == "llm"
    assert llm_hit.intent == "balance_query"
    assert llm_hit.customer_resolution is not None
    assert llm_hit.customer_resolution.match is not None
    assert llm_hit.customer_resolution.match.name == "Ali Raza"
    assert len(fake.calls) == 1


# ---------------------------------------------------------------------------
# GroqLLMClient (mocked, no live Groq calls)
# ---------------------------------------------------------------------------


def test_groq_client_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        GroqLLMClient(load_env=False)


def test_groq_client_uses_injected_sdk_client(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded_kwargs: dict = {}

    class _FakeCompletions:
        def create(self, **kwargs):
            recorded_kwargs.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"intent": "undo_last"}')
                    )
                ]
            )

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    client = GroqLLMClient(client=fake_sdk, load_env=False)

    out = client.complete("sys", "usr")
    assert out == '{"intent": "undo_last"}'
    assert recorded_kwargs["model"] == DEFAULT_GROQ_MODEL
    assert recorded_kwargs["temperature"] == 0
    assert recorded_kwargs["response_format"] == {"type": "json_object"}
    assert recorded_kwargs["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]


def test_llm_doodh_kg_mismatch_raises_litre_question(
    llm_conn: sqlite3.Connection,
) -> None:
    add_item(
        llm_conn,
        name="doodh",
        aliases=["milk"],
        unit="litre",
        price=260,
        stock=24,
        reorder_level=6,
    )
    fake = FakeLLMClient(
        default_response={
            "intent": "credit_sale",
            "customer": "Bilal",
            "items": [{"name": "doodh", "quantity": 2, "unit": "kg"}],
            "payment_type": "credit",
            "amount": None,
            "date": None,
        }
    )
    parsed = parse_with_llm(llm_conn, "Bilal ko 2 kilo doodh dena udhaar", fake)
    assert parsed.source == "llm"
    assert parsed.intent == "credit_sale"
    assert not parsed.is_ready
    assert any("litre" in q.lower() for q in parsed.questions)

    with pytest.raises(ServiceValidationError, match="litre"):
        proposal_from_parsed(llm_conn, ProposalStore(), parsed)
