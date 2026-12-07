"""Tests for Phase 2 services: search, daily summary (PKT), CSV statement, and proposals."""

from __future__ import annotations

import csv
import io
import sqlite3
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from bva.services import (
    LineItemInput,
    ProposalExpiredError,
    ProposalStaleError,
    ProposalStateError,
    ProposalStore,
    add_customer,
    add_item,
    cancel_proposal,
    confirm_proposal,
    create_proposal,
    get_customer_balance,
    get_customer_statement_csv,
    get_daily_summary,
    list_customers,
    list_items,
    record_cash_sale,
    record_credit_sale,
    record_payment,
    search_customers,
    search_items,
    undo_last_transaction,
)


def test_list_and_search_items_and_customers_substring(
    db_conn: sqlite3.Connection,
) -> None:
    add_item(db_conn, name="chawal", aliases=["rice", "basmati"], unit="kg", price=280)
    add_item(db_conn, name="chini", aliases=["sugar"], unit="kg", price=160)
    add_item(db_conn, name="anday", aliases=["eggs"], unit="dozen", price=360)

    assert [item.name for item in list_items(db_conn)] == [
        "chawal",
        "chini",
        "anday",
    ]
    assert [item.name for item in search_items(db_conn, "CH")] == ["chawal", "chini"]
    assert [item.name for item in search_items(db_conn, "BASM")] == ["chawal"]
    assert search_items(db_conn, "milk") == []

    add_customer(db_conn, name="Ali Raza", aliases=["Aloo", "Alee"])
    add_customer(db_conn, name="Bilal Khan", aliases=["Billu"])

    assert [c.name for c in list_customers(db_conn)] == ["Ali Raza", "Bilal Khan"]
    assert [c.name for c in search_customers(db_conn, "raz")] == ["Ali Raza"]
    assert [c.name for c in search_customers(db_conn, "ILLU")] == ["Bilal Khan"]
    assert search_customers(db_conn, "Zain") == []


def test_daily_summary_uses_pakistan_time_and_counts_reversal_on_creation_day(
    db_conn: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = add_item(db_conn, name="chawal", unit="kg", price=280, stock=50)
    ali = add_customer(db_conn, name="Ali Raza")

    # 2026-12-06 18:30 UTC == 2026-12-06 23:30 PKT (Day 1 in PKT)
    monkeypatch.setattr(
        "bva.services.ledger.utc_now_iso", lambda: "2026-12-06T18:30:00+00:00"
    )
    record_credit_sale(
        db_conn,
        customer_id=ali.id,
        lines=[LineItemInput(item_id=item.id, quantity=2)],  # Rs 560
    )

    # 2026-12-06 20:00 UTC == 2026-12-07 01:00 PKT (crosses midnight -> Day 2 in PKT!)
    monkeypatch.setattr(
        "bva.services.ledger.utc_now_iso", lambda: "2026-12-06T20:00:00+00:00"
    )
    record_cash_sale(
        db_conn,
        lines=[LineItemInput(item_id=item.id, quantity=1)],  # Rs 280
    )

    # Another Day 2 (PKT) payment and reversal of Day 1's credit sale on Day 2
    monkeypatch.setattr(
        "bva.services.ledger.utc_now_iso", lambda: "2026-12-07T08:00:00+00:00"
    )
    record_payment(db_conn, customer_id=ali.id, amount=200)

    # Undo Day 1's credit sale on Day 2 (first undo reverses payment, second reverses Day 1 credit sale, wait:
    # last non-reversed is payment, then cash_sale, then credit_sale; let's reverse a specific credit sale on Day 2
    # or do cash sale + payment before credit sale? Actually let's use undo_last_transaction cleanly by reversing
    # the cash_sale from Day 2 AND creating another Day 1->Day 2 reversal via undo_transaction).
    # Undo payment (Day 2), so payment nets 0 on Day 2:
    undo_last_transaction(db_conn)
    # Undo Day 2 cash sale, then re-record cash sale so we can directly undo Day 1 credit sale via undo_transaction
    from bva.services import undo_transaction

    # Find Day 1 credit sale (transaction id 1) and reverse it on Day 2
    undo_transaction(db_conn, 1)

    day1 = get_daily_summary(db_conn, "2026-12-06")
    assert day1.date == "2026-12-06"
    assert day1.credit_given == 560
    assert day1.cash_sales == 0
    assert day1.total_sales == 560
    assert day1.payments_received == 0
    assert day1.transaction_count == 1

    day2 = get_daily_summary(db_conn, "2026-12-07")
    assert day2.date == "2026-12-07"
    assert day2.cash_sales == 280
    # Reversal of Day 1's Rs 560 credit sale counts against Day 2 (when reversal was created)
    assert day2.credit_given == -560
    assert day2.total_sales == -280
    # Payment +200 and its reversal -200 net to 0 on Day 2
    assert day2.payments_received == 0
    # cash_sale + payment + reversal(payment) + reversal(day1 credit_sale) = 4
    assert day2.transaction_count == 4
    assert type(day2.total_sales) is int


def test_customer_statement_csv_includes_running_balance_and_reversals(
    db_conn: sqlite3.Connection,
) -> None:
    item = add_item(db_conn, name="chini", unit="kg", price=160, stock=20)
    ali = add_customer(db_conn, name="Ali Raza")

    record_credit_sale(
        db_conn,
        customer_id=ali.id,
        lines=[LineItemInput(item_id=item.id, quantity=Decimal("2.5"))],
        source_text="dhai kilo chini",
    )
    record_payment(db_conn, customer_id=ali.id, amount=150, source_text="150 wasool")
    undo_last_transaction(db_conn, source_text="undo payment")

    csv_text = get_customer_statement_csv(db_conn, ali.id)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 3
    assert [r["type"] for r in rows] == [
        "credit_sale",
        "payment_received",
        "reversal",
    ]
    assert [int(r["balance_effect_rs"]) for r in rows] == [400, -150, 150]
    assert [int(r["running_balance_rs"]) for r in rows] == [400, 250, 400]


def test_proposal_lifecycle_expiry_cancellation_and_price_change(
    db_conn: sqlite3.Connection,
) -> None:
    current_time = datetime(2026, 12, 7, 6, 0, 0, tzinfo=timezone.utc)
    store = ProposalStore(ttl_seconds=60, now_fn=lambda: current_time)

    item = add_item(db_conn, name="chawal", unit="kg", price=280, stock=10)
    ali = add_customer(db_conn, name="Ali Raza")

    # 1. Create proposal: nothing written to ledger
    p1 = create_proposal(
        db_conn,
        store,
        tx_type="credit_sale",
        customer_id=ali.id,
        sale_lines=[LineItemInput(item_id=item.id, quantity=2)],
    )
    assert p1.total_amount == 560
    assert db_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == 0

    # 2. Price changes before confirm -> ProposalStaleError with fresh preview
    db_conn.execute("UPDATE items SET price = 300 WHERE id = ?;", (item.id,))
    with pytest.raises(ProposalStaleError) as exc_info:
        confirm_proposal(db_conn, store, p1.proposal_id)
    assert exc_info.value.fresh_proposal.total_amount == 600
    assert exc_info.value.fresh_proposal.lines[0].unit_price == 300
    assert db_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == 0

    # Confirming again now matches the updated preview and succeeds once
    confirmed = confirm_proposal(db_conn, store, p1.proposal_id)
    assert confirmed.transaction_result.transaction.total_amount == 600
    assert get_customer_balance(db_conn, ali.id) == 600

    with pytest.raises(ProposalStateError):
        confirm_proposal(db_conn, store, p1.proposal_id)

    # 3. Cancel prevents confirm
    p2 = create_proposal(
        db_conn,
        store,
        tx_type="cash_sale",
        sale_lines=[LineItemInput(item_id=item.id, quantity=1)],
    )
    cancelled = cancel_proposal(store, p2.proposal_id)
    assert cancelled.status == "cancelled"
    with pytest.raises(ProposalStateError):
        confirm_proposal(db_conn, store, p2.proposal_id)

    # 4. Expired proposal cannot be confirmed
    p3 = create_proposal(
        db_conn,
        store,
        tx_type="cash_sale",
        sale_lines=[LineItemInput(item_id=item.id, quantity=1)],
    )
    current_time = current_time + timedelta(seconds=61)
    with pytest.raises(ProposalExpiredError):
        confirm_proposal(db_conn, store, p3.proposal_id)
