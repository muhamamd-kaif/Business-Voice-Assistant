"""Unit tests for Phase 5 pure-Python UI handlers (no Streamlit rendering)."""

from __future__ import annotations

import sqlite3
from decimal import Decimal

import pytest

from bva.llm import FakeLLMClient, ToolCall, ToolCompletion, parse_command_hybrid
from bva.mcp_server.tools import (
    SHARED_PROPOSAL_STORE,
    SHARED_UNDO_STORE,
    UndoProposalStore,
)
from bva.nlp.parser import PAYMENT_TYPE_QUESTION
from bva.services import ProposalStore, add_customer, add_item
from bva.ui.handlers import (
    build_followup_phrase,
    cancel_ui_proposal,
    cancel_ui_undo,
    confirm_ui_proposal,
    confirm_ui_undo,
    execute_undo,
    get_balances_view,
    get_stock_view,
    process_command,
    process_command_agent,
)


@pytest.fixture
def ui_conn(db_conn: sqlite3.Connection) -> sqlite3.Connection:
    """Populate a temporary DB with representative items and customers."""
    add_item(
        db_conn,
        name="chawal",
        aliases=["rice"],
        unit="kg",
        price=280,
        stock=50,
        reorder_level=10,
    )
    add_item(
        db_conn,
        name="doodh",
        aliases=["milk"],
        unit="litre",
        price=260,
        stock=5,
        reorder_level=6,
    )
    add_customer(db_conn, name="Ali Raza", aliases=["Ali"], phone="03001234567")
    add_customer(db_conn, name="Bilal Ahmed", aliases=["Bilal"])
    return db_conn


def test_process_command_passes_source_unchanged_and_never_writes_before_confirm(
    ui_conn: sqlite3.Connection,
) -> None:
    store = ProposalStore()
    tx_before = ui_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]

    # Rules path
    res_rules = process_command(
        ui_conn, store, "Ali ke khate mein 2 kilo chawal likh do"
    )
    assert res_rules.source == "rules"
    assert res_rules.parsed.source == "rules"
    assert res_rules.proposal is not None
    assert res_rules.proposal.total_amount == 560
    assert ui_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == tx_before

    # LLM fallback path
    fake = FakeLLMClient(
        default_response={
            "intent": "cash_sale",
            "customer": None,
            "items": [{"name": "chawal", "quantity": 1, "unit": "kg"}],
            "payment_type": "cash",
            "amount": None,
            "date": None,
        }
    )
    res_llm = process_command(
        ui_conn, store, "zara chawal bhijwa dein", llm_client=fake
    )
    assert res_llm.source == "llm"
    assert res_llm.parsed.source == "llm"
    assert res_llm.proposal is not None
    assert res_llm.proposal.total_amount == 280
    assert ui_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == tx_before


def test_confirm_and_cancel_ui_proposal(ui_conn: sqlite3.Connection) -> None:
    store = ProposalStore()
    res1 = process_command(ui_conn, store, "Ali ke khate mein 2 kilo chawal likh do")
    assert res1.proposal is not None

    cancelled = cancel_ui_proposal(store, res1.proposal.proposal_id)
    assert cancelled.ok is True
    assert ui_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == 0

    res2 = process_command(ui_conn, store, "Ali ke khate mein 2 kilo chawal likh do")
    assert res2.proposal is not None
    confirmed = confirm_ui_proposal(ui_conn, store, res2.proposal.proposal_id)
    assert confirmed.ok is True
    assert confirmed.result is not None
    assert confirmed.result.transaction_result.transaction.total_amount == 560
    assert ui_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == 1


def test_followup_phrase_parses_for_litre_and_payment_type_questions(
    ui_conn: sqlite3.Connection,
) -> None:
    # 1. Litre unit question
    initial_litre = parse_command_hybrid(ui_conn, "Bilal ko 2 kilo doodh dena udhaar")
    assert not initial_litre.is_ready
    assert any("litre" in q.lower() for q in initial_litre.questions)

    combined_litre = build_followup_phrase("Bilal ko 2 kilo doodh dena udhaar", "2 litre")
    resolved_litre = parse_command_hybrid(ui_conn, combined_litre)
    assert resolved_litre.intent == "credit_sale"
    assert resolved_litre.is_ready is True
    assert resolved_litre.items[0].quantity == Decimal("2")
    assert resolved_litre.items[0].unit == "litre"

    # 2. Payment type question
    initial_pay = parse_command_hybrid(ui_conn, "Ali ko 2 kilo chawal dena")
    assert initial_pay.intent == "sale"
    assert not initial_pay.is_ready

    combined_cash = build_followup_phrase("Ali ko 2 kilo chawal dena", "cash")
    resolved_cash = parse_command_hybrid(ui_conn, combined_cash)
    assert resolved_cash.intent == "cash_sale"
    assert resolved_cash.is_ready is True


def test_balances_stock_and_readonly_queries(ui_conn: sqlite3.Connection) -> None:
    store = ProposalStore()
    res = process_command(ui_conn, store, "Ali ke khate mein 2 kilo chawal likh do")
    assert res.proposal is not None
    confirm_ui_proposal(ui_conn, store, res.proposal.proposal_id)

    bal_rows = get_balances_view(ui_conn, "Ali")
    assert len(bal_rows) == 1
    assert bal_rows[0].name == "Ali Raza"
    assert bal_rows[0].balance == 560

    stock_rows = get_stock_view(ui_conn)
    by_name = {r.name: r for r in stock_rows}
    assert by_name["chawal"].stock == Decimal("48")
    assert by_name["chawal"].is_low_stock is False
    assert by_name["doodh"].is_low_stock is True

    bal_query = process_command(ui_conn, store, "Ali ka udhaar kitna hai")
    assert bal_query.answer is not None
    assert "560" in bal_query.answer

    stock_query = process_command(ui_conn, store, "chawal ka stock kitna hai")
    assert stock_query.answer is not None
    assert "48" in stock_query.answer


def test_execute_undo_returns_clear_error_when_empty_and_reverses_when_present(
    ui_conn: sqlite3.Connection,
) -> None:
    empty_undo = execute_undo(ui_conn)
    assert empty_undo.ok is False
    assert empty_undo.result is None
    assert empty_undo.error is not None and len(empty_undo.error) > 0

    store = ProposalStore()
    res = process_command(ui_conn, store, "Ali ke khate mein 2 kilo chawal likh do")
    assert res.proposal is not None
    confirm_ui_proposal(ui_conn, store, res.proposal.proposal_id)

    undo_res = execute_undo(ui_conn)
    assert undo_res.ok is True
    assert undo_res.result is not None
    assert undo_res.result.transaction.type == "reversal"
    assert get_balances_view(ui_conn, "Ali")[0].balance == 0


def test_process_command_agent_sale_preview_and_ledger_count_only_increases_on_confirm(
    ui_conn: sqlite3.Connection,
) -> None:
    fake = FakeLLMClient(
        default_tool_completion=ToolCompletion(
            tool_calls=(
                ToolCall(
                    name="record_credit_sale",
                    arguments={
                        "customer_name": "Ali",
                        "items": [{"name": "chawal", "quantity": 2, "unit": "kilo"}],
                    },
                ),
            )
        )
    )
    tx_before = ui_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]

    res = process_command_agent(
        ui_conn,
        SHARED_PROPOSAL_STORE,
        SHARED_UNDO_STORE,
        "Ali ko 2 kilo chawal udhaar do",
        llm_client=fake,
    )
    assert res.source == "llm"
    assert res.used_fallback is False
    assert res.proposal is not None
    assert res.proposal.total_amount == 560
    # Ledger row count must remain unchanged before confirm
    assert ui_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == tx_before

    confirmed = confirm_ui_proposal(
        ui_conn, SHARED_PROPOSAL_STORE, res.proposal.proposal_id
    )
    assert confirmed.ok is True
    assert (
        ui_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]
        == tx_before + 1
    )


def test_process_command_agent_payment_type_question_and_followup(
    ui_conn: sqlite3.Connection,
) -> None:
    store = ProposalStore()
    undo_store = UndoProposalStore()
    fake = FakeLLMClient(
        tool_responses={
            "Ali ko 2 kilo chawal dena cash": ToolCompletion(
                tool_calls=(
                    ToolCall(
                        name="record_cash_sale",
                        arguments={
                            "customer_name": "Ali",
                            "items": [{"name": "chawal", "quantity": 2, "unit": "kilo"}],
                        },
                    ),
                )
            ),
            "Ali ko 2 kilo chawal dena": ToolCompletion(
                tool_calls=(
                    ToolCall(
                        name="record_credit_sale",
                        arguments={
                            "customer_name": "Ali",
                            "items": [{"name": "chawal", "quantity": 2, "unit": "kilo"}],
                        },
                    ),
                )
            ),
        }
    )

    ambig = process_command_agent(
        ui_conn,
        store,
        undo_store,
        "Ali ko 2 kilo chawal dena",
        llm_client=fake,
    )
    assert ambig.proposal is None
    assert PAYMENT_TYPE_QUESTION in ambig.parsed.questions

    followup = build_followup_phrase("Ali ko 2 kilo chawal dena", "cash")
    resolved = process_command_agent(
        ui_conn, store, undo_store, followup, llm_client=fake
    )
    assert resolved.parsed.intent == "cash_sale"
    assert resolved.proposal is not None
    assert resolved.proposal.total_amount == 560

    # Rules-only toggle path still works with llm_client=None
    rules_only = process_command(
        ui_conn, store, "Ali ke khate mein 2 kilo chawal likh do", llm_client=None
    )
    assert rules_only.source == "rules"
    assert rules_only.proposal is not None


def test_process_command_agent_undo_flow_and_expired_or_finalized_errors(
    ui_conn: sqlite3.Connection,
) -> None:
    store = ProposalStore()
    undo_store = UndoProposalStore()

    # Commit one sale first
    sale_res = process_command(
        ui_conn, store, "Ali ke khate mein 2 kilo chawal likh do"
    )
    assert sale_res.proposal is not None
    confirm_ui_proposal(ui_conn, store, sale_res.proposal.proposal_id)
    assert get_balances_view(ui_conn, "Ali")[0].balance == 560

    undo_fake = FakeLLMClient(
        default_tool_completion=ToolCompletion(
            tool_calls=(ToolCall(name="undo_last", arguments={}),)
        )
    )
    agent_undo = process_command_agent(
        ui_conn, store, undo_store, "undo", llm_client=undo_fake
    )
    assert agent_undo.undo_proposal is not None
    assert agent_undo.undo_proposal.status == "pending"
    # Not reversed before explicit confirm
    assert get_balances_view(ui_conn, "Ali")[0].balance == 560

    # Confirm reverses and marks proposal confirmed; re-confirming returns ok=False
    confirmed = confirm_ui_undo(
        ui_conn, undo_store, agent_undo.undo_proposal.proposal_id
    )
    assert confirmed.ok is True
    assert get_balances_view(ui_conn, "Ali")[0].balance == 0

    already_confirmed = confirm_ui_undo(
        ui_conn, undo_store, agent_undo.undo_proposal.proposal_id
    )
    assert already_confirmed.ok is False
    assert already_confirmed.error is not None

    # Cancelled undo proposal cannot be confirmed
    agent_undo2 = process_command_agent(
        ui_conn, store, undo_store, "undo", llm_client=undo_fake
    )
    assert agent_undo2.undo_proposal is not None
    cancelled = cancel_ui_undo(undo_store, agent_undo2.undo_proposal.proposal_id)
    assert cancelled.ok is True
    after_cancel = confirm_ui_undo(
        ui_conn, undo_store, agent_undo2.undo_proposal.proposal_id
    )
    assert after_cancel.ok is False
    assert after_cancel.error is not None

    # Expired undo proposal returns UndoUIResult(ok=False, error=...)
    expired_store = UndoProposalStore(ttl_seconds=-1)
    expired_res = process_command_agent(
        ui_conn, store, expired_store, "undo", llm_client=undo_fake
    )
    assert expired_res.undo_proposal is not None
    expired_confirm = confirm_ui_undo(
        ui_conn, expired_store, expired_res.undo_proposal.proposal_id
    )
    assert expired_confirm.ok is False
    assert expired_confirm.error is not None
    assert "expired" in expired_confirm.error.lower()
