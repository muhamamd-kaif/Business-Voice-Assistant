"""Unit tests for Phase 5 pure-Python UI handlers (no Streamlit rendering)."""

from __future__ import annotations

import base64
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from bva.llm import FakeLLMClient, ToolCall, ToolCompletion, parse_command_hybrid
from bva.mcp_server.tools import (
    SHARED_PROPOSAL_STORE,
    SHARED_UNDO_STORE,
    UndoProposalStore,
)
from bva.nlp.parser import PAYMENT_TYPE_QUESTION
from bva.services import (
    LineItemInput,
    ProposalStore,
    add_customer,
    add_item,
    get_customer_balance,
    list_transactions_between,
    record_cash_sale,
    record_credit_sale,
    record_payment,
    undo_transaction,
)
from bva.ui.handlers import (
    add_stock_item_ui,
    apply_word_replacement,
    build_followup_phrase,
    build_resubmit_phrase,
    cancel_ui_proposal,
    cancel_ui_undo,
    confirm_ui_proposal,
    confirm_ui_undo,
    decode_recorded_audio_payload,
    delete_stock_item_ui,
    ensure_default_items_seeded,
    execute_undo,
    find_fuzzy_suggestions,
    get_balances_view,
    get_catalogue_names,
    get_customer_ledger_entries,
    get_stock_view,
    get_todays_collection_view,
    process_command,
    process_command_agent,
    rewrite_command,
    suggest_corrections,
    update_stock_quantity_ui,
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


def test_list_transactions_between_window_and_no_writes(
    ui_conn: sqlite3.Connection,
) -> None:
    item_id = ui_conn.execute("SELECT id FROM items WHERE name = 'chawal';").fetchone()[0]
    tx1 = record_cash_sale(
        ui_conn, lines=[LineItemInput(item_id=item_id, quantity=1)]
    ).transaction
    tx2 = record_cash_sale(
        ui_conn, lines=[LineItemInput(item_id=item_id, quantity=2)]
    ).transaction

    t1 = datetime.fromisoformat(tx1.timestamp.replace("Z", "+00:00"))
    t2 = datetime.fromisoformat(tx2.timestamp.replace("Z", "+00:00"))
    start_utc = t1 - timedelta(seconds=1)
    end_utc = t2 + timedelta(seconds=1)

    changes_before = ui_conn.total_changes
    audit_before = ui_conn.execute("SELECT COUNT(*) FROM audit_log;").fetchone()[0]
    tx_before = ui_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]

    ui_conn.execute("PRAGMA query_only = ON;")
    try:
        in_window = list_transactions_between(ui_conn, start_utc, end_utc)
        before_window = list_transactions_between(
            ui_conn, start_utc - timedelta(days=2), start_utc - timedelta(days=1)
        )
        after_window = list_transactions_between(
            ui_conn, end_utc + timedelta(days=1), end_utc + timedelta(days=2)
        )
    finally:
        ui_conn.execute("PRAGMA query_only = OFF;")

    assert [t.id for t in in_window] == [tx1.id, tx2.id]
    assert len(in_window[0].lines) == 1
    assert before_window == []
    assert after_window == []
    assert ui_conn.total_changes == changes_before
    assert ui_conn.execute("SELECT COUNT(*) FROM audit_log;").fetchone()[0] == audit_before
    assert ui_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == tx_before


def test_todays_collection_sums_cash_and_payments_excludes_credit_and_nets_reversals(
    ui_conn: sqlite3.Connection,
) -> None:
    chawal_id = ui_conn.execute(
        "SELECT id FROM items WHERE name = 'chawal';"
    ).fetchone()[0]
    ali_id = ui_conn.execute(
        "SELECT id FROM customers WHERE name = 'Ali Raza';"
    ).fetchone()[0]

    cash_tx = record_cash_sale(
        ui_conn, lines=[LineItemInput(item_id=chawal_id, quantity=2)]
    ).transaction
    pay_tx = record_payment(ui_conn, customer_id=ali_id, amount=400).transaction
    credit_tx = record_credit_sale(
        ui_conn,
        customer_id=ali_id,
        lines=[LineItemInput(item_id=chawal_id, quantity=1)],
    ).transaction

    view = get_todays_collection_view(ui_conn)
    assert view.cash_sales == 560
    assert view.payments_received == 400
    assert view.total_collection == 960
    assert view.has_reversal_today is False
    assert [e.transaction_id for e in view.entries] == [cash_tx.id, pay_tx.id]
    assert view.entries[0].customer_name == "walk-in"
    assert view.entries[0].description == "2 kg chawal"
    assert view.entries[1].customer_name == "Ali Raza"
    assert view.entries[1].description == "payment received"

    # Reversing today's cash sale subtracts from today's collection
    rev_cash = undo_transaction(ui_conn, cash_tx.id).transaction
    view_after_cash_rev = get_todays_collection_view(ui_conn)
    assert view_after_cash_rev.cash_sales == 0
    assert view_after_cash_rev.payments_received == 400
    assert view_after_cash_rev.total_collection == 400
    assert view_after_cash_rev.has_reversal_today is True
    assert any(
        e.transaction_id == rev_cash.id and e.amount == -560
        for e in view_after_cash_rev.entries
    )

    # Reversing today's credit sale does not affect cash collection
    undo_transaction(ui_conn, credit_tx.id)
    view_after_credit_rev = get_todays_collection_view(ui_conn)
    assert view_after_credit_rev.total_collection == 400


def test_todays_collection_yesterday_cash_sale_reversed_today_does_not_reduce_today(
    ui_conn: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import bva.services.ledger as ledger_mod

    chawal_id = ui_conn.execute(
        "SELECT id FROM items WHERE name = 'chawal';"
    ).fetchone()[0]
    doodh_id = ui_conn.execute(
        "SELECT id FROM items WHERE name = 'doodh';"
    ).fetchone()[0]

    # Yesterday (2026-12-08 12:00 PKT == 2026-12-08 07:00 UTC)
    monkeypatch.setattr(ledger_mod, "utc_now_iso", lambda: "2026-12-08T07:00:00+00:00")
    yest_cash = record_cash_sale(
        ui_conn, lines=[LineItemInput(item_id=chawal_id, quantity=1)]
    ).transaction  # Rs 280

    # Today (2026-12-09 12:00 PKT == 2026-12-09 07:00 UTC)
    monkeypatch.setattr(ledger_mod, "utc_now_iso", lambda: "2026-12-09T07:00:00+00:00")
    record_cash_sale(
        ui_conn, lines=[LineItemInput(item_id=chawal_id, quantity=2)]
    )  # Rs 560
    today_cash_to_undo = record_cash_sale(
        ui_conn, lines=[LineItemInput(item_id=doodh_id, quantity=1)]
    ).transaction  # Rs 260

    # Reverse yesterday's cash sale today -> must NOT reduce today's collection
    undo_transaction(ui_conn, yest_cash.id)
    view_after_yest_undo = get_todays_collection_view(ui_conn, target_date="2026-12-09")
    assert view_after_yest_undo.cash_sales == 820
    assert view_after_yest_undo.total_collection == 820
    assert view_after_yest_undo.has_reversal_today is False

    # Reverse today's cash sale today -> MUST reduce today's collection
    undo_transaction(ui_conn, today_cash_to_undo.id)
    view_after_today_undo = get_todays_collection_view(ui_conn, target_date="2026-12-09")
    assert view_after_today_undo.cash_sales == 560
    assert view_after_today_undo.total_collection == 560
    assert view_after_today_undo.has_reversal_today is True


def test_customer_ledger_entries_descriptions_and_running_balance(
    ui_conn: sqlite3.Connection,
) -> None:
    chawal_id = ui_conn.execute(
        "SELECT id FROM items WHERE name = 'chawal';"
    ).fetchone()[0]
    ali_id = ui_conn.execute(
        "SELECT id FROM customers WHERE name = 'Ali Raza';"
    ).fetchone()[0]
    bilal_id = ui_conn.execute(
        "SELECT id FROM customers WHERE name = 'Bilal Ahmed';"
    ).fetchone()[0]

    t1 = record_credit_sale(
        ui_conn,
        customer_id=ali_id,
        lines=[LineItemInput(item_id=chawal_id, quantity=2)],
    ).transaction  # +560 -> 560
    # Other customer entry in between (must be excluded from Ali's entries)
    record_credit_sale(
        ui_conn,
        customer_id=bilal_id,
        lines=[LineItemInput(item_id=chawal_id, quantity=1)],
    )
    t2 = record_payment(ui_conn, customer_id=ali_id, amount=200).transaction  # -200 -> 360
    t3 = record_cash_sale(
        ui_conn,
        customer_id=ali_id,
        lines=[LineItemInput(item_id=chawal_id, quantity=1)],
    ).transaction  # cash sale -> excluded from Udhaar Khata
    undo_transaction(ui_conn, t3.id)  # reversal of cash sale -> also excluded
    t4 = undo_transaction(ui_conn, t2.id).transaction  # reverses payment -> +200 -> 560
    t5 = undo_transaction(ui_conn, t1.id).transaction  # reverses credit -> -560 -> 0

    entries = get_customer_ledger_entries(ui_conn, ali_id)
    assert [e.transaction_id for e in entries] == [t1.id, t2.id, t4.id, t5.id]
    assert [e.running_balance for e in entries] == [560, 360, 560, 0]
    assert entries[0].description == "2 kg chawal"
    assert entries[1].description == "payment received"
    assert "Reversal" in entries[2].description and "payment received" in entries[2].description
    assert "Reversal" in entries[3].description and "2 kg chawal" in entries[3].description
    assert entries[-1].running_balance == get_customer_balance(ui_conn, ali_id)


def test_customer_ledger_udhaar_filtering_running_balance_and_duplicate_id_error(
    ui_conn: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import bva.ui.handlers as handlers_mod
    from bva.services import NotFoundError, get_transaction as real_get_transaction

    chawal_id = ui_conn.execute(
        "SELECT id FROM items WHERE name = 'chawal';"
    ).fetchone()[0]
    ali_id = ui_conn.execute(
        "SELECT id FROM customers WHERE name = 'Ali Raza';"
    ).fetchone()[0]

    # 1. One cash_sale and one credit_sale -> only the credit_sale appears
    cash1 = record_cash_sale(
        ui_conn,
        customer_id=ali_id,
        lines=[LineItemInput(item_id=chawal_id, quantity=1)],
    ).transaction  # Rs 280 cash (excluded)
    cred1 = record_credit_sale(
        ui_conn,
        customer_id=ali_id,
        lines=[LineItemInput(item_id=chawal_id, quantity=2)],
    ).transaction  # +560 -> 560

    entries_initial = get_customer_ledger_entries(ui_conn, ali_id)
    assert [e.transaction_id for e in entries_initial] == [cred1.id]
    assert entries_initial[0].running_balance == 560

    # 2. Cash sale (and its reversal) between two credit_sales neither appears nor alters running balance
    cash2 = record_cash_sale(
        ui_conn,
        customer_id=ali_id,
        lines=[LineItemInput(item_id=chawal_id, quantity=1)],
    ).transaction  # Rs 280 cash (excluded)
    rev_cash2 = undo_transaction(ui_conn, cash2.id).transaction  # reversal of cash_sale (excluded)
    cred2 = record_credit_sale(
        ui_conn,
        customer_id=ali_id,
        lines=[LineItemInput(item_id=chawal_id, quantity=1)],
    ).transaction  # +280 -> 840

    entries_after_second_credit = get_customer_ledger_entries(ui_conn, ali_id)
    assert [e.transaction_id for e in entries_after_second_credit] == [cred1.id, cred2.id]
    assert [e.running_balance for e in entries_after_second_credit] == [560, 840]

    # 3. Payment received ("payment received") + reversal of credit_sale drops running balance
    pay = record_payment(ui_conn, customer_id=ali_id, amount=240).transaction  # -240 -> 600
    rev_cred2 = undo_transaction(ui_conn, cred2.id).transaction  # -280 -> 320

    entries = get_customer_ledger_entries(ui_conn, ali_id)
    tx_ids = [e.transaction_id for e in entries]
    assert tx_ids == [cred1.id, cred2.id, pay.id, rev_cred2.id]
    assert cash1.id not in tx_ids
    assert cash2.id not in tx_ids
    assert rev_cash2.id not in tx_ids
    assert [e.running_balance for e in entries] == [560, 840, 600, 320]
    assert entries[2].description == "payment received"
    assert entries[-1].running_balance == get_customer_balance(ui_conn, ali_id) == 320

    # 4. Never listed twice, and raises ValueError (no silent dedupe) if a transaction ID repeats
    assert len(tx_ids) == len(set(tx_ids))

    first_tx = real_get_transaction(ui_conn, cred1.id)

    def _dup_get_transaction(conn: sqlite3.Connection, tx_id: int):
        if tx_id in (1, 2):
            return first_tx
        raise NotFoundError(f"Transaction {tx_id} not found")

    monkeypatch.setattr(handlers_mod, "get_transaction", _dup_get_transaction)
    with pytest.raises(ValueError, match="Duplicate transaction ID"):
        get_customer_ledger_entries(ui_conn, ali_id)


def test_stock_reduced_by_cash_and_credit_sales_and_unchanged_by_cancelled_proposal(
    ui_conn: sqlite3.Connection,
) -> None:
    store = ProposalStore()

    def _chawal_stock() -> Decimal:
        return next(r.stock for r in get_stock_view(ui_conn, "chawal") if r.name == "chawal")

    assert _chawal_stock() == Decimal("50")

    # Cancelled proposal must not change stock
    cancelled_prop = process_command(
        ui_conn, store, "Ali ke khate mein 3 kilo chawal likh do"
    )
    assert cancelled_prop.proposal is not None
    assert cancel_ui_proposal(store, cancelled_prop.proposal.proposal_id).ok is True
    assert _chawal_stock() == Decimal("50")

    # Cash sale reduces stock
    cash_prop = process_command(ui_conn, store, "2 kilo chawal cash")
    assert cash_prop.proposal is not None
    assert confirm_ui_proposal(ui_conn, store, cash_prop.proposal.proposal_id).ok is True
    assert _chawal_stock() == Decimal("48")

    # Credit sale reduces stock
    credit_prop = process_command(
        ui_conn, store, "Ali ke khate mein 4 kilo chawal likh do"
    )
    assert credit_prop.proposal is not None
    assert confirm_ui_proposal(ui_conn, store, credit_prop.proposal.proposal_id).ok is True
    assert _chawal_stock() == Decimal("44")


def test_resubmit_uses_edited_command_text_and_scopes_item_unit(
    ui_conn: sqlite3.Connection,
) -> None:
    # Shopkeeper edits misheard "doud" -> "doodh" in the command box before answering
    edited_box_text = "Ali ko 2 kilo doodh dena"
    combined = build_resubmit_phrase(edited_box_text, "2 litre", item_name="doodh")
    assert "doud" not in combined
    assert "2 litre doodh" in combined

    with_cash = build_resubmit_phrase(combined, "cash")
    parsed = parse_command_hybrid(ui_conn, with_cash)
    assert parsed.intent == "cash_sale"
    assert parsed.is_ready is True
    assert parsed.items[0].resolution is not None
    assert parsed.items[0].resolution.match is not None
    assert parsed.items[0].resolution.match.name == "doodh"
    assert parsed.items[0].unit == "litre"

    # Per-item unit replacement must only update the targeted item's unit
    multi = "2 kilo chawal aur 2 kilo doodh Ali ko udhaar"
    updated_multi = build_resubmit_phrase(multi, "2 litre", item_name="doodh")
    assert "2 kilo chawal" in updated_multi
    assert "2 litre doodh" in updated_multi


def test_fuzzy_suggestions_single_match_does_not_mutate_until_confirmed(
    ui_conn: sqlite3.Connection,
) -> None:
    cmd = "Ali ko 2 kilo dood cash"
    suggestions = find_fuzzy_suggestions(ui_conn, cmd)
    assert len(suggestions) == 1
    assert suggestions[0].token == "dood"
    assert suggestions[0].entity_kind == "item"
    assert suggestions[0].candidates == ("doodh",)
    assert suggestions[0].score >= 80.0
    # Original command text is unchanged until explicit confirmation
    assert cmd == "Ali ko 2 kilo dood cash"

    confirmed = apply_word_replacement(cmd, suggestions[0].token, suggestions[0].candidates[0])
    assert confirmed == "Ali ko 2 kilo doodh cash"


def test_fuzzy_suggestions_multiple_candidates_and_separate_customer_item_groups(
    ui_conn: sqlite3.Connection,
) -> None:
    add_customer(ui_conn, name="Usman", aliases=[])
    add_customer(ui_conn, name="Usama", aliases=[])

    multi_cust = find_fuzzy_suggestions(ui_conn, "Usma ko 2 kilo chawal udhaar")
    cust_only = [s for s in multi_cust if s.entity_kind == "customer"]
    assert len(cust_only) == 1
    assert set(cust_only[0].candidates) == {"Usman", "Usama"}
    assert len(cust_only[0].candidates) == len(set(cust_only[0].candidates))

    # When both a customer and an item match the same token, return two separate groups
    add_customer(ui_conn, name="Chawala", aliases=[])
    both = find_fuzzy_suggestions(ui_conn, "chawla")
    kinds = {s.entity_kind for s in both}
    assert kinds == {"customer", "item"}
    by_kind = {s.entity_kind: s for s in both}
    assert "Chawala" in by_kind["customer"].candidates
    assert "chawal" in by_kind["item"].candidates
    assert "chawal" not in by_kind["customer"].candidates
    assert "Chawala" not in by_kind["item"].candidates


def test_fuzzy_suggestions_no_match_and_stopwords_produce_no_suggestion(
    ui_conn: sqlite3.Connection,
) -> None:
    assert find_fuzzy_suggestions(ui_conn, "Ali ko 2 kilo xyzqwert cash") == []

    stopword_phrase = (
        "ko ka ke ki mein may aur cash udhaar kilo kg litre dozen "
        "do de dena diye likh kar hai hain"
    )
    assert find_fuzzy_suggestions(ui_conn, stopword_phrase) == []


def test_suggest_corrections_valid_whole_word_case_insensitive_and_no_mutation(
    ui_conn: sqlite3.Connection,
) -> None:
    catalogue = get_catalogue_names(ui_conn)
    fake = FakeLLMClient(
        default_response={
            "corrections": [
                {"from_word": "DUT", "to_word": "doodh", "reason": "Likely Roman-Urdu milk"},
                # Partial substring of "dut" must be rejected
                {"from_word": "ut", "to_word": "chawal", "reason": "Substring should fail"},
            ]
        }
    )
    cmd = "Ali ko 2 litre dut cash"
    result = suggest_corrections(fake, cmd, catalogue)
    assert result.error is None
    assert result.corrections == (("DUT", "doodh", "Likely Roman-Urdu milk"),)
    # Command text is untouched until explicit confirmation via apply_word_replacement
    assert cmd == "Ali ko 2 litre dut cash"
    assert apply_word_replacement(cmd, "DUT", "doodh") == "Ali ko 2 litre doodh cash"


def test_suggest_corrections_rejects_non_catalogue_and_number_or_unit_changes() -> None:
    # Include a unit word in catalogue_names to prove unit words are still rejected
    catalogue = ("doodh", "chawal", "Usman", "litre", "kg")
    fake = FakeLLMClient(
        default_response={
            "corrections": [
                {"from_word": "dut", "to_word": "unknown_item", "reason": "Not in catalogue"},
                {"from_word": "2", "to_word": "Usman", "reason": "Number change"},
                {"from_word": "kilo", "to_word": "litre", "reason": "Unit change"},
                {"from_word": "dut", "to_word": "kg", "reason": "to_word is unit"},
                {"from_word": "dut", "to_word": "litre", "reason": "to_word is unit"},
                {"from_word": "Aisman", "to_word": "Usman", "reason": "Valid customer"},
            ]
        }
    )
    result = suggest_corrections(fake, "Aisman ko 2 kilo dut cash", catalogue)
    assert result.error is None
    assert result.corrections == (("Aisman", "Usman", "Valid customer"),)


def test_suggest_corrections_malformed_json_extra_fields_and_client_errors() -> None:
    catalogue = ("doodh", "chawal")

    # Malformed JSON
    bad_json_client = FakeLLMClient(default_response="{not valid json")
    res_bad = suggest_corrections(bad_json_client, "2 litre dut", catalogue)
    assert res_bad.corrections == ()
    assert res_bad.error is not None

    # Extra forbidden field (e.g., price) rejected by Pydantic extra="forbid"
    extra_field_client = FakeLLMClient(
        default_response={
            "corrections": [
                {"from_word": "dut", "to_word": "doodh", "reason": "ok", "price": 260}
            ]
        }
    )
    res_extra = suggest_corrections(extra_field_client, "2 litre dut", catalogue)
    assert res_extra.corrections == ()
    assert res_extra.error is not None

    # Client exception does not crash
    err_client = FakeLLMClient(error=RuntimeError("quota exceeded"))
    res_err = suggest_corrections(err_client, "2 litre dut", catalogue)
    assert res_err.corrections == ()
    assert res_err.error is not None and "quota exceeded" in res_err.error

    # None client does not crash
    res_none = suggest_corrections(None, "2 litre dut", catalogue)
    assert res_none.corrections == ()
    assert res_none.error is not None


def test_rewrite_command_full_rewrite_lists_changes_and_allows_valid_unit_fix(
    ui_conn: sqlite3.Connection,
) -> None:
    fake = FakeLLMClient(
        default_response={
            "corrected_text": "Ali ko 2 litre doodh dena",
            "changes": [
                {"from_word": "dut", "to_word": "doodh", "reason": "Roman-Urdu milk"},
                {"from_word": "kilo", "to_word": "litre", "reason": "doodh is sold in litre"},
            ],
            "unknown_words": [],
        }
    )
    orig = "Ali ko 2 kilo dut dena"
    res = rewrite_command(ui_conn, fake, orig)
    assert res.error is None
    assert res.original_text == orig
    assert res.corrected_text == "Ali ko 2 litre doodh dena"
    assert [(c.from_word, c.to_word) for c in res.changes] == [
        ("kilo", "litre"),
        ("dut", "doodh"),
    ]
    assert res.unknown_words == ()


def test_rewrite_command_rejects_kg_item_changed_to_litre_and_quantity_changes(
    ui_conn: sqlite3.Connection,
) -> None:
    # chawal is a kg item -> changing kilo/kg to litre must be reverted
    bad_unit_fake = FakeLLMClient(
        default_response={
            "corrected_text": "Ali ko 2 litre chawal dena",
            "changes": [
                {"from_word": "kilo", "to_word": "litre", "reason": "wrong unit"},
            ],
            "unknown_words": [],
        }
    )
    orig_chawal = "Ali ko 2 kilo chawal dena"
    res_unit = rewrite_command(ui_conn, bad_unit_fake, orig_chawal)
    assert res_unit.error is None
    assert res_unit.corrected_text == "Ali ko 2 kg chawal dena"
    assert ("litre", "kg", "catalogue se match nahi") in [
        (c.from_word, c.to_word, c.reason) for c in res_unit.changes
    ]

    # Quantity change (2 -> 5) must be reverted
    bad_qty_fake = FakeLLMClient(
        default_response={
            "corrected_text": "Ali ko 5 kilo chawal dena",
            "changes": [
                {"from_word": "2", "to_word": "5", "reason": "changed qty"},
            ],
            "unknown_words": [],
        }
    )
    res_qty = rewrite_command(ui_conn, bad_qty_fake, orig_chawal)
    assert res_qty.error is None
    assert res_qty.corrected_text == "Ali ko 2 kg chawal dena"
    assert ("5", "2", "quantity cannot change") in [
        (c.from_word, c.to_word, c.reason) for c in res_qty.changes
    ]


def test_rewrite_command_reports_unknown_item_and_handles_malformed_or_error_output(
    ui_conn: sqlite3.Connection,
) -> None:
    # Unknown item kept unchanged and reported in unknown_words
    unknown_fake = FakeLLMClient(
        default_response={
            "corrected_text": "Ali ko 2 kilo zaffran dena",
            "changes": [],
            "unknown_words": ["zaffran"],
        }
    )
    orig = "Ali ko 2 kilo zaffran dena"
    res_unk = rewrite_command(ui_conn, unknown_fake, orig)
    assert res_unk.error is None
    assert res_unk.corrected_text == orig
    assert "zaffran" in res_unk.unknown_words

    # Malformed JSON keeps original text with error
    res_bad_json = rewrite_command(
        ui_conn, FakeLLMClient(default_response="{broken json"), orig
    )
    assert res_bad_json.corrected_text == orig
    assert res_bad_json.error is not None

    # Extra forbidden fields (price, rate, total, stock) rejected by strict Pydantic
    for forbidden_key in ("price", "rate", "total", "stock"):
        res_extra = rewrite_command(
            ui_conn,
            FakeLLMClient(
                default_response={
                    "corrected_text": orig,
                    "unknown_words": [],
                    forbidden_key: 500,
                }
            ),
            orig,
        )
        assert res_extra.corrected_text == orig
        assert res_extra.error is not None

    # LLM-provided `changes` field is ignored by the deterministic diff
    res_ignored_changes = rewrite_command(
        ui_conn,
        FakeLLMClient(
            default_response={
                "corrected_text": orig,
                "changes": [{"bogus": "ignored"}],
                "unknown_words": ["zaffran"],
            }
        ),
        orig,
    )
    assert res_ignored_changes.error is None
    assert res_ignored_changes.corrected_text == orig
    assert res_ignored_changes.changes == ()

    # Client exception & None client keep original text with error
    res_err = rewrite_command(
        ui_conn, FakeLLMClient(error=RuntimeError("rate limit")), orig
    )
    assert res_err.corrected_text == orig
    assert res_err.error is not None and "rate limit" in res_err.error

    res_none = rewrite_command(ui_conn, None, orig)
    assert res_none.corrected_text == orig
    assert res_none.error is not None


def test_rewrite_command_two_arg_json_string_client_applies_rewrite_and_records_unit_changes(
    ui_conn: sqlite3.Connection,
) -> None:
    add_customer(ui_conn, name="Usman Tariq", aliases=["Usman"])
    add_item(
        ui_conn,
        name="chini",
        aliases=["sugar"],
        unit="kg",
        price=150,
        stock=20,
        reorder_level=5,
    )
    add_item(
        ui_conn,
        name="chai patti",
        aliases=["tea", "patti"],
        unit="packet",
        price=200,
        stock=15,
        reorder_level=3,
    )

    class _TwoArgJsonStringClient:
        def __init__(self, raw_json: str) -> None:
            self._raw_json = raw_json
            self.calls: list[tuple[str, str]] = []

        def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            self.calls.append((system_prompt, user_prompt))
            return self._raw_json

        complete = complete_json

    # 1. Exact Groq JSON output with undeclared inserted catalogue unit ("packet" for "chai patti")
    groq_payload = json.dumps(
        {
            "corrected_text": "Usman Tariq ko 1 kilo chini, 1 packet chai patti, 1 kilo dut",
            "changes": [
                {"from_word": "Usman", "to_word": "Usman Tariq", "reason": "customer alias"},
                {"from_word": "chai", "to_word": "chai patti", "reason": "item alias"},
            ],
            "unknown_words": ["dut"],
        }
    )
    client = _TwoArgJsonStringClient(groq_payload)
    orig = "Usman ko 1 kilo chini, 1 chai, 1 kilo dut"
    res = rewrite_command(ui_conn, client, orig)

    assert len(client.calls) == 1
    assert res.error is None
    assert res.corrected_text == "Usman Tariq ko 1 kg chini, 1 packet chai patti, 1 kilo dut"
    assert ("kilo", "kg", "same-unit normalisation") in [
        (c.from_word, c.to_word, c.reason) for c in res.changes
    ]
    assert ("chai", "chai patti") in [(c.from_word, c.to_word) for c in res.changes]
    assert any(c.to_word == "packet" for c in res.changes)
    assert "dut" in res.unknown_words

    # 2. Same-canonical-unit normalization ("kilo" -> "kg") when another "kilo" follows later
    multi_kilo_client = _TwoArgJsonStringClient(
        json.dumps(
            {
                "corrected_text": "Usman ko 1 kg chini, 1 chai patti, 1 kilo dut",
                "changes": [
                    {"from_word": "kilo", "to_word": "kg", "reason": "unit mismatch"},
                    {"from_word": "chai", "to_word": "chai patti", "reason": "item name correction"},
                ],
                "unknown_words": ["dut"],
            }
        )
    )
    res_syn = rewrite_command(ui_conn, multi_kilo_client, orig)
    assert res_syn.error is None
    assert res_syn.corrected_text == "Usman ko 1 kg chini, 1 chai patti, 1 kilo dut"
    assert ("kilo", "kg") in [(c.from_word, c.to_word) for c in res_syn.changes]
    assert ("chai", "chai patti") in [(c.from_word, c.to_word) for c in res_syn.changes]

    # 3. Invalid inserted unit ("litre" for kg item "chawal") is reverted
    bad_insert_client = _TwoArgJsonStringClient(
        json.dumps(
            {
                "corrected_text": "Ali ko 2 litre chawal udhaar",
                "changes": [],
                "unknown_words": [],
            }
        )
    )
    res_bad = rewrite_command(ui_conn, bad_insert_client, "Ali ko 2 chawal udhaar")
    assert res_bad.error is None
    assert res_bad.corrected_text == "Ali ko 2 chawal udhaar"
    assert ("litre", "(none)", "catalogue se match nahi") in [
        (c.from_word, c.to_word, c.reason) for c in res_bad.changes
    ]


def test_rewrite_command_kilo_to_kg_for_chini_and_rejects_cross_unit_or_doodh_kg(
    ui_conn: sqlite3.Connection,
) -> None:
    add_item(
        ui_conn,
        name="chini",
        aliases=["sugar"],
        unit="kg",
        price=150,
        stock=20,
        reorder_level=5,
    )
    add_item(
        ui_conn,
        name="chai patti",
        aliases=["tea", "patti"],
        unit="packet",
        price=200,
        stock=15,
        reorder_level=3,
    )

    orig = "Ali ko 1 kilo chini, 1 chayepati, 1 kilo dhud. cash"

    # 1. kilo -> kg applied for chini in corrected_text
    fake_applied = FakeLLMClient(
        default_response={
            "corrected_text": "Ali ko 1 kg chini, 1 chai patti, 1 kilo doodh. cash",
            "unknown_words": [],
        }
    )
    res_applied = rewrite_command(ui_conn, fake_applied, orig)
    assert res_applied.error is None
    assert res_applied.corrected_text == "Ali ko 1 kg chini, 1 chai patti, 1 kilo doodh. cash"

    # 2. Cross-unit change "1 kilo chini" kilo -> litre is reverted to kg
    fake_chini_litre = FakeLLMClient(
        default_response={
            "corrected_text": "1 litre chini",
            "unknown_words": [],
        }
    )
    res_chini_litre = rewrite_command(ui_conn, fake_chini_litre, "1 kilo chini")
    assert res_chini_litre.error is None
    assert res_chini_litre.corrected_text == "1 kg chini"
    assert ("litre", "kg", "catalogue se match nahi") in [
        (c.from_word, c.to_word, c.reason) for c in res_chini_litre.changes
    ]

    # 3. Quantity change "1 kilo chini" -> "2 kilo chini" is reverted
    fake_qty_change = FakeLLMClient(
        default_response={
            "corrected_text": "2 kg chini",
            "unknown_words": [],
        }
    )
    res_qty = rewrite_command(ui_conn, fake_qty_change, "1 kilo chini")
    assert res_qty.error is None
    assert res_qty.corrected_text == "1 kg chini"
    assert ("2", "1", "quantity cannot change") in [
        (c.from_word, c.to_word, c.reason) for c in res_qty.changes
    ]

    # 4. "1 kilo doodh" with kilo -> kg is reverted to kilo even when "chini" (unit kg) is in the same text
    fake_doodh_kg_with_chini = FakeLLMClient(
        default_response={
            "corrected_text": "1 kg chini, 1 kg doodh",
            "unknown_words": [],
        }
    )
    res_doodh_kg = rewrite_command(
        ui_conn, fake_doodh_kg_with_chini, "1 kilo chini, 1 kilo doodh"
    )
    assert res_doodh_kg.error is None
    assert res_doodh_kg.corrected_text == "1 kg chini, 1 kilo doodh"
    assert ("kg", "kilo", "catalogue se match nahi") in [
        (c.from_word, c.to_word, c.reason) for c in res_doodh_kg.changes
    ]

    fake_doodh_only = FakeLLMClient(
        default_response={
            "corrected_text": "1 kg doodh",
            "unknown_words": [],
        }
    )
    res_doodh_only = rewrite_command(ui_conn, fake_doodh_only, "1 kilo doodh")
    assert res_doodh_only.error is None
    assert res_doodh_only.corrected_text == "1 kilo doodh"
    assert ("kg", "kilo", "catalogue se match nahi") in [
        (c.from_word, c.to_word, c.reason) for c in res_doodh_only.changes
    ]


def test_rewrite_command_live_step1_raw_json_regression_and_doodh_litre_question(
    ui_conn: sqlite3.Connection,
) -> None:
    add_item(
        ui_conn,
        name="chini",
        aliases=["sugar"],
        unit="kg",
        price=150,
        stock=20,
        reorder_level=5,
    )
    add_item(
        ui_conn,
        name="chai patti",
        aliases=["tea", "patti"],
        unit="packet",
        price=200,
        stock=15,
        reorder_level=3,
    )

    orig = "Ali ko 1 kilo chini, 1 chayepati, 1 kilo dhud. cash"
    step1_raw_json = json.dumps(
        {
            "corrected_text": "Ali ko 1 kg chini, 1 chai patti, 1 kg doodh. cash",
            "changes": [
                {"from_word": "kilo", "to_word": "kg", "reason": "unit mismatch"},
                {"from_word": "chayepati", "to_word": "chai patti", "reason": "item name correction"},
                {"from_word": "dhud", "to_word": "doodh", "reason": "item name correction"},
            ],
            "unknown_words": ["cash"],
        }
    )

    class _Step1ReplayClient:
        def __init__(self, raw: str) -> None:
            self._raw = raw
            self.seen_user_prompts: list[str] = []

        def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            self.seen_user_prompts.append(user_prompt)
            return self._raw

        complete = complete_json

    client = _Step1ReplayClient(step1_raw_json)
    res = rewrite_command(ui_conn, client, orig)

    # 1. Pre-normalisation turned "1 kilo chini" -> "1 kg chini" before LLM call, left "1 kilo dhud" alone
    sent_payload = json.loads(client.seen_user_prompts[0])
    assert sent_payload["command_text"] == "Ali ko 1 kg chini, 1 chayepati, 1 kilo dhud. cash"

    # 2. chini kilo->kg applied, invalid doodh kg->kilo reverted, valid item changes kept, error None
    assert res.error is None
    assert res.corrected_text == "Ali ko 1 kg chini, 1 chai patti, 1 kilo doodh. cash"
    assert ("kilo", "kg", "same-unit normalisation") in [
        (c.from_word, c.to_word, c.reason) for c in res.changes
    ]
    assert ("kg", "kilo", "catalogue se match nahi") in [
        (c.from_word, c.to_word, c.reason) for c in res.changes
    ]
    assert ("chayepati", "chai patti") in [(c.from_word, c.to_word) for c in res.changes]
    assert ("dhud", "doodh") in [(c.from_word, c.to_word) for c in res.changes]

    # 3. "cash" is a stopword, not in unknown_words
    assert "cash" not in res.unknown_words

    # 4. Parser still fires the litre question for doodh on corrected_text
    parsed = parse_command_hybrid(ui_conn, res.corrected_text)
    assert any("litre" in q.lower() for q in parsed.questions)

    # 5. Live variant 2: "1 litre doodh" is accepted cleanly
    litre_variant_client = _Step1ReplayClient(
        json.dumps(
            {
                "corrected_text": "Ali ko 1 kg chini, 1 chai patti, 1 litre doodh. cash",
                "unknown_words": [],
            }
        )
    )
    res_litre = rewrite_command(ui_conn, litre_variant_client, orig)
    assert res_litre.error is None
    assert res_litre.corrected_text == "Ali ko 1 kg chini, 1 chai patti, 1 litre doodh. cash"
    assert ("kilo", "litre", "catalogue unit for doodh") in [
        (c.from_word, c.to_word, c.reason) for c in res_litre.changes
    ]

    # 6. "1 kilo doodh cash" is not normalised to kg and still fires the litre question
    doodh_only_client = _Step1ReplayClient(
        json.dumps(
            {
                "corrected_text": "1 kilo doodh cash",
                "changes": [],
                "unknown_words": [],
            }
        )
    )
    res_doodh = rewrite_command(ui_conn, doodh_only_client, "1 kilo doodh cash")
    assert res_doodh.error is None
    assert res_doodh.corrected_text == "1 kilo doodh cash"
    assert res_doodh.changes == ()
    parsed_doodh = parse_command_hybrid(ui_conn, res_doodh.corrected_text)
    assert any("litre" in q.lower() for q in parsed_doodh.questions)


def test_rewrite_command_kg_chawal_reverts_litre_to_kg(
    ui_conn: sqlite3.Connection,
) -> None:
    fake = FakeLLMClient(
        default_response={
            "corrected_text": "Ali ko 2 litre chawal dena",
            "unknown_words": [],
        }
    )
    res = rewrite_command(ui_conn, fake, "Ali ko 2 kg chawal dena")
    assert res.error is None
    assert res.corrected_text == "Ali ko 2 kg chawal dena"
    assert ("litre", "kg", "catalogue se match nahi") in [
        (c.from_word, c.to_word, c.reason) for c in res.changes
    ]


def test_decode_recorded_audio_payload_valid_mimes_and_invalid_inputs_never_raise() -> None:
    sample_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt fake-audio-payload"
    b64_audio = base64.b64encode(sample_bytes).decode("ascii")

    # 1. Valid .webm (plain and with ;codecs=opus), .ogg (plain and with ;codecs=opus), and .wav
    for mime, expected_filename, expected_mime in (
        ("audio/webm", "recording.webm", "audio/webm"),
        ("audio/webm;codecs=opus", "recording.webm", "audio/webm"),
        ("AUDIO/WEBM; codecs=opus", "recording.webm", "audio/webm"),
        ("audio/ogg", "recording.ogg", "audio/ogg"),
        ("audio/ogg;codecs=opus", "recording.ogg", "audio/ogg"),
        ("audio/wav", "recording.wav", "audio/wav"),
        ("audio/x-wav", "recording.wav", "audio/x-wav"),
    ):
        decoded = decode_recorded_audio_payload(
            {"audio_b64": b64_audio, "mime_type": mime, "duration": 3.45}
        )
        assert decoded.ok is True
        assert decoded.error is None
        assert decoded.audio_bytes == sample_bytes
        assert decoded.filename == expected_filename
        assert decoded.mime_type == expected_mime
        assert decoded.duration == 3.45

    # Data URL prefix also decodes cleanly
    decoded_data_url = decode_recorded_audio_payload(
        {
            "audio_b64": f"data:audio/webm;codecs=opus;base64,{b64_audio}",
            "mime_type": "audio/webm;codecs=opus",
            "duration": 1.2,
        }
    )
    assert decoded_data_url.ok is True
    assert decoded_data_url.audio_bytes == sample_bytes
    assert decoded_data_url.filename == "recording.webm"

    # 2. Empty and invalid payloads return ok=False and never raise
    invalid_cases = (
        None,
        "",
        123,
        [],
        {},
        {"audio_b64": "", "mime_type": "audio/webm", "duration": 1.0},
        {
            "audio_b64": base64.b64encode(b"").decode("ascii"),
            "mime_type": "audio/webm",
            "duration": 1.0,
        },
        {"audio_b64": "!!!not-valid-base64!!!", "mime_type": "audio/webm", "duration": 1.0},
        {"audio_b64": b64_audio, "mime_type": "", "duration": 1.0},
        {"audio_b64": b64_audio, "mime_type": None, "duration": 1.0},
        {"audio_b64": b64_audio, "mime_type": "video/mp4", "duration": 1.0},
        {"audio_b64": b64_audio, "mime_type": "text/plain", "duration": 1.0},
        {"audio_b64": b64_audio, "mime_type": "audio/webm", "duration": -1.0},
        {"audio_b64": b64_audio, "mime_type": "audio/webm", "duration": float("nan")},
        {"audio_b64": b64_audio, "mime_type": "audio/webm", "duration": "bad"},
        {"audio_b64": b64_audio, "mime_type": "audio/webm", "duration": True},
    )
    for bad_payload in invalid_cases:
        res = decode_recorded_audio_payload(bad_payload)
        assert res.ok is False
        assert res.audio_bytes == b""
        assert res.filename == ""
        assert res.error is not None and len(res.error) > 0


def test_fresh_seed_items_only_and_udhaar_vs_cash_customer_creation_rules(
    db_conn: sqlite3.Connection,
) -> None:
    # 1. Fresh DB seeds items/stock only, leaving customers and transactions empty
    added = ensure_default_items_seeded(db_conn)
    assert added > 0
    assert ensure_default_items_seeded(db_conn) == 0  # idempotent
    assert get_balances_view(db_conn) == []
    assert db_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == 0
    assert len(get_stock_view(db_conn)) == added

    store = ProposalStore()

    # 2. Cash command with customer name ("Kaif ko 1 packet chai patti cash") never adds Kaif to Udhaar Khata
    cash_res = process_command(
        db_conn,
        store,
        "Kaif ko 1 packet chai patti cash",
        allow_new_customer=True,
        disambiguate_existing_customer=True,
    )
    assert cash_res.error is None
    assert cash_res.proposal is not None
    assert cash_res.proposal.type == "cash_sale"
    assert db_conn.execute("SELECT COUNT(*) FROM customers;").fetchone()[0] == 0

    cash_conf = confirm_ui_proposal(db_conn, store, cash_res.proposal.proposal_id)
    assert cash_conf.ok is True
    assert db_conn.execute("SELECT COUNT(*) FROM customers;").fetchone()[0] == 0
    assert get_balances_view(db_conn) == []
    assert get_todays_collection_view(db_conn).cash_sales == 450

    # 3. Udhaar command for new customer ("Ali ko 2 kilo chawal udhaar"): preview writes nothing; confirm creates customer
    udhaar_res = process_command(
        db_conn,
        store,
        "Ali ko 2 kilo chawal udhaar",
        allow_new_customer=True,
        disambiguate_existing_customer=True,
    )
    assert udhaar_res.error is None
    assert udhaar_res.customer_disambiguation is None
    assert udhaar_res.proposal is not None
    assert udhaar_res.proposal.pending_customer_name == "Ali"
    assert db_conn.execute("SELECT COUNT(*) FROM customers;").fetchone()[0] == 0

    udhaar_conf = confirm_ui_proposal(db_conn, store, udhaar_res.proposal.proposal_id)
    assert udhaar_conf.ok is True
    balances = get_balances_view(db_conn)
    assert len(balances) == 1
    assert balances[0].name == "Ali"
    assert balances[0].balance == 560

    # 4. Duplicate/existing name disambiguation when "Ali" already exists
    dup_res = process_command(
        db_conn,
        store,
        "Ali ko 1 kilo chini udhaar",
        allow_new_customer=True,
        disambiguate_existing_customer=True,
    )
    assert dup_res.proposal is None
    assert dup_res.customer_disambiguation is not None
    assert dup_res.customer_disambiguation.spoken_name.casefold() == "ali"
    assert len(dup_res.customer_disambiguation.candidates) == 1
    assert dup_res.customer_disambiguation.candidates[0].balance == 560

    # Choosing to create a new customer creates a second Ali only after confirm
    new_cust_res = process_command(
        db_conn,
        store,
        "Ali ko 1 kilo chini udhaar",
        allow_new_customer=True,
        disambiguate_existing_customer=True,
        create_new_customer_name="Ali",
        new_customer_phone="0300-9998887",
    )
    assert new_cust_res.proposal is not None
    assert db_conn.execute("SELECT COUNT(*) FROM customers;").fetchone()[0] == 1
    assert confirm_ui_proposal(db_conn, store, new_cust_res.proposal.proposal_id).ok is True
    all_ali = get_balances_view(db_conn, "Ali")
    assert len(all_ali) == 2
    by_phone = {row.phone: row for row in all_ali}
    assert by_phone[None].balance == 560
    assert by_phone["0300-9998887"].balance == 160


def test_stock_tab_ui_handlers_add_update_and_delete_or_archive(
    db_conn: sqlite3.Connection,
) -> None:
    add_res = add_stock_item_ui(
        db_conn, name="biscuit", unit="packet", price=50, stock="12"
    )
    assert add_res.ok is True and add_res.action == "added"
    biscuit = next(r for r in get_stock_view(db_conn) if r.name == "biscuit")
    assert biscuit.stock == Decimal("12")

    upd_res = update_stock_quantity_ui(db_conn, item_id=biscuit.item_id, new_stock="25")
    assert upd_res.ok is True and upd_res.action == "updated"
    assert next(r for r in get_stock_view(db_conn) if r.item_id == biscuit.item_id).stock == Decimal("25")

    del_res = delete_stock_item_ui(db_conn, item_id=biscuit.item_id)
    assert del_res.ok is True and del_res.action == "deleted"
    assert all(r.item_id != biscuit.item_id for r in get_stock_view(db_conn))

    # Item with historical sale is archived instead of hard-deleted
    chawal = add_stock_item_ui(
        db_conn, name="chawal", unit="kg", price=280, stock="10"
    )
    assert chawal.ok is True
    chawal_row = next(r for r in get_stock_view(db_conn) if r.name == "chawal")
    record_cash_sale(
        db_conn, lines=[LineItemInput(item_id=chawal_row.item_id, quantity=1)]
    )
    arch_res = delete_stock_item_ui(db_conn, item_id=chawal_row.item_id)
    assert arch_res.ok is True and arch_res.action == "archived"
    assert all(r.item_id != chawal_row.item_id for r in get_stock_view(db_conn))


def test_new_customer_form_save_creates_no_row_until_confirm(
    db_conn: sqlite3.Connection,
) -> None:
    ensure_default_items_seeded(db_conn)
    store = ProposalStore()

    # Step 1: Initial Process with allow_new_customer=False asks instead of creating customer
    initial_res = process_command(
        db_conn,
        store,
        "Bilal ko 1 kilo chawal udhaar",
        llm_client=None,
        allow_new_customer=False,
        disambiguate_existing_customer=True,
    )
    assert initial_res.proposal is None
    assert initial_res.parsed.customer_name == "bilal"
    assert initial_res.parsed.customer_resolution is not None
    assert initial_res.parsed.customer_resolution.match is None
    assert db_conn.execute("SELECT COUNT(*) FROM customers;").fetchone()[0] == 0

    # Step 2: Save on the new-customer form builds a pending proposal, still zero customer rows
    save_res = process_command(
        db_conn,
        store,
        "Bilal ko 1 kilo chawal udhaar",
        llm_client=None,
        allow_new_customer=False,
        disambiguate_existing_customer=True,
        create_new_customer_name="Bilal",
        new_customer_phone="0300-5551234",
    )
    assert save_res.error is None
    assert save_res.proposal is not None
    assert save_res.proposal.status == "pending"
    assert save_res.proposal.pending_customer_name == "Bilal"
    assert save_res.proposal.pending_customer_phone == "0300-5551234"
    assert db_conn.execute("SELECT COUNT(*) FROM customers;").fetchone()[0] == 0

    # Step 3: Customer row is created only inside confirm_proposal
    confirm_res = confirm_ui_proposal(db_conn, store, save_res.proposal.proposal_id)
    assert confirm_res.ok is True
    assert confirm_res.result is not None
    rows = db_conn.execute(
        "SELECT id, name, phone FROM customers ORDER BY id ASC;"
    ).fetchall()
    assert len(rows) == 1
    assert rows[0]["name"] == "Bilal"
    assert rows[0]["phone"] == "0300-5551234"
    balances = get_balances_view(db_conn)
    assert len(balances) == 1
    assert balances[0].customer_id == rows[0]["id"]
    assert balances[0].balance == 280
