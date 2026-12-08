"""Offline tests for Phase 4b tool-calling agent and GroqLLMClient.complete_with_tools."""

from __future__ import annotations

import sqlite3
from decimal import Decimal
from types import SimpleNamespace

import pytest

from bva.agent import run_agent
from bva.llm import FakeLLMClient, GroqLLMClient, LLMError, ToolCall, ToolCompletion
from bva.mcp_server.tools import UndoProposalStore
from bva.nlp.parser import PAYMENT_TYPE_QUESTION
from bva.services import ProposalStore, add_customer, add_item, confirm_proposal


@pytest.fixture
def agent_conn(db_conn: sqlite3.Connection) -> sqlite3.Connection:
    """Populate a temporary DB with representative items and customers."""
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
    add_item(
        db_conn,
        name="doodh",
        aliases=["milk"],
        unit="litre",
        price=260,
        stock=24,
        reorder_level=6,
    )
    add_customer(db_conn, name="Ali Raza", aliases=["Ali"])
    add_customer(db_conn, name="Bilal Ahmed", aliases=["Bilal"])
    return db_conn


def test_agent_keeps_spoken_names_normalises_units_and_never_commits(
    agent_conn: sqlite3.Connection,
) -> None:
    store = ProposalStore()
    undo_store = UndoProposalStore()
    fake = FakeLLMClient(
        default_tool_completion=ToolCompletion(
            tool_calls=(
                ToolCall(
                    name="record_credit_sale",
                    arguments={
                        "customer_name": "Ali",
                        "items": [
                            {"name": "chawal", "quantity": 2, "unit": "kilo"},
                            {"name": "anday", "quantity": 1, "unit": "dozen"},
                        ],
                    },
                ),
            )
        )
    )

    tx_before = agent_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]
    res = run_agent(
        agent_conn,
        "Ali ko 2 kilo chawal aur 1 dozen anday udhaar do",
        llm_client=fake,
        store=store,
        undo_store=undo_store,
    )

    assert res.used_fallback is False
    assert res.tool_name == "record_credit_sale"
    assert res.parsed.source == "llm"
    assert res.parsed.intent == "credit_sale"
    # Names kept as spoken, resolved via existing resolver
    assert res.parsed.customer_name == "Ali"
    assert res.parsed.customer_resolution is not None
    assert res.parsed.customer_resolution.match is not None
    assert res.parsed.customer_resolution.match.name == "Ali Raza"
    assert res.parsed.items[0].raw_name == "chawal"
    assert res.parsed.items[1].raw_name == "anday"
    # Units normalised through rules normaliser: "kilo" -> "kg", "dozen" -> "dozen"
    assert res.parsed.items[0].unit == "kg"
    assert res.parsed.items[1].unit == "dozen"

    # Preview proposal uses catalogue prices (2*280 + 1*360 = 920); nothing committed
    assert res.proposal is not None
    assert res.proposal.total_amount == 920
    assert agent_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == tx_before


def test_agent_rejects_llm_prices_and_falls_back_to_rules(
    agent_conn: sqlite3.Connection,
) -> None:
    store = ProposalStore()
    fake = FakeLLMClient(
        default_tool_completion=ToolCompletion(
            tool_calls=(
                ToolCall(
                    name="record_cash_sale",
                    arguments={
                        "items": [
                            {
                                "name": "chawal",
                                "quantity": 2,
                                "unit": "kilo",
                                "price": 999,
                            }
                        ]
                    },
                ),
            )
        )
    )

    res = run_agent(
        agent_conn,
        "2 kilo chawal cash sale",
        llm_client=fake,
        store=store,
    )
    assert res.used_fallback is True
    assert res.parsed.source == "rules"
    assert res.proposal is not None
    # Catalogue price 280 * 2 = 560, never LLM's 999
    assert res.proposal.total_amount == 560


def test_agent_enforces_unit_mismatch_and_payment_type_and_missing_slot_checks(
    agent_conn: sqlite3.Connection,
) -> None:
    store = ProposalStore()

    # 1. Unit mismatch: kg doodh -> asks litre question, no proposal
    unit_fake = FakeLLMClient(
        default_tool_completion=ToolCompletion(
            tool_calls=(
                ToolCall(
                    name="record_credit_sale",
                    arguments={
                        "customer_name": "Bilal",
                        "items": [{"name": "doodh", "quantity": 2, "unit": "kilo"}],
                    },
                ),
            )
        )
    )
    unit_res = run_agent(
        agent_conn,
        "Bilal ko 2 kilo doodh dena udhaar",
        llm_client=unit_fake,
        store=store,
    )
    assert unit_res.used_fallback is False
    assert unit_res.proposal is None
    assert any("litre" in q.lower() for q in unit_res.parsed.questions)

    # 2. Ambiguous payment type with named customer -> asks "Cash hai ya udhaar?"
    #    regardless of whether LLM picked record_cash_sale or record_credit_sale
    for chosen_tool in ("record_cash_sale", "record_credit_sale"):
        pay_fake = FakeLLMClient(
            default_tool_completion=ToolCompletion(
                tool_calls=(
                    ToolCall(
                        name=chosen_tool,
                        arguments={
                            "customer_name": "Ali",
                            "items": [{"name": "chawal", "quantity": 2, "unit": "kilo"}],
                        },
                    ),
                )
            )
        )
        pay_res = run_agent(
            agent_conn,
            "Ali ko 2 kilo chawal dena",
            llm_client=pay_fake,
            store=store,
        )
        assert pay_res.parsed.intent == "sale"
        assert pay_res.proposal is None
        assert PAYMENT_TYPE_QUESTION in pay_res.parsed.questions

    # 3. Missing required slot (customer_name missing on credit sale)
    missing_fake = FakeLLMClient(
        default_tool_completion=ToolCompletion(
            tool_calls=(
                ToolCall(
                    name="record_credit_sale",
                    arguments={
                        "customer_name": None,
                        "items": [{"name": "chawal", "quantity": 1, "unit": "kg"}],
                    },
                ),
            )
        )
    )
    missing_res = run_agent(
        agent_conn,
        "1 kg chawal udhaar likh do",
        llm_client=missing_fake,
        store=store,
    )
    assert missing_res.proposal is None
    assert "customer" in missing_res.parsed.missing_slots


def test_agent_handles_undo_reads_and_fallbacks(agent_conn: sqlite3.Connection) -> None:
    store = ProposalStore()
    undo_store = UndoProposalStore()

    # Undo creates pending UndoProposal without touching ledger
    undo_fake = FakeLLMClient(
        default_tool_completion=ToolCompletion(
            tool_calls=(ToolCall(name="undo_last", arguments={}),)
        )
    )
    undo_res = run_agent(
        agent_conn, "undo", llm_client=undo_fake, store=store, undo_store=undo_store
    )
    assert undo_res.undo_proposal is not None
    assert undo_res.undo_proposal.status == "pending"

    # Read tool: get_balance
    bal_fake = FakeLLMClient(
        default_tool_completion=ToolCompletion(
            tool_calls=(ToolCall(name="get_balance", arguments={"customer_name": "Ali"}),)
        )
    )
    bal_res = run_agent(agent_conn, "Ali ka hisab", llm_client=bal_fake, store=store)
    assert bal_res.answer is not None
    assert "Ali Raza" in bal_res.answer

    # Error / timeout falls back to parse_command_hybrid
    err_fake = FakeLLMClient(error=LLMError("timeout"))
    fb_res = run_agent(
        agent_conn, "Bilal ne 300 diye", llm_client=err_fake, store=store
    )
    assert fb_res.used_fallback is True
    assert fb_res.parsed.source == "rules"
    assert fb_res.proposal is not None
    assert fb_res.proposal.total_amount == 300

    # Confirming proposal commits normally
    confirm_proposal(agent_conn, store, fb_res.proposal.proposal_id)
    assert agent_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == 1


def test_groq_client_complete_with_tools_mocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_kwargs: dict = {}

    class _FakeCompletions:
        def create(self, **kwargs):
            recorded_kwargs.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id="call_1",
                                    function=SimpleNamespace(
                                        name="record_credit_sale",
                                        arguments='{"customer_name": "Ali", "items": [{"name": "chawal", "quantity": 2, "unit": "kilo"}]}',
                                    ),
                                )
                            ],
                        )
                    )
                ]
            )

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    client = GroqLLMClient(client=fake_sdk, model="openai/gpt-oss-20b", load_env=False)
    completion = client.complete_with_tools(
        "sys", "Ali ko 2 kilo chawal udhaar do", [{"type": "function"}]
    )

    assert recorded_kwargs["tool_choice"] == "auto"
    assert recorded_kwargs["tools"] == [{"type": "function"}]
    assert len(completion.tool_calls) == 1
    assert completion.tool_calls[0].name == "record_credit_sale"
    assert completion.tool_calls[0].arguments["items"][0]["name"] == "chawal"
