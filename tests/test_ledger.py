"""Tests for Phase 1 ledger operations, integer money, immutability, and undo."""

from __future__ import annotations

import sqlite3
from decimal import Decimal

import pytest

from bva.services import (
    InsufficientStockError,
    LineItemInput,
    PurchaseLineInput,
    UndoError,
    ValidationError,
    add_customer,
    add_item,
    get_customer_balance,
    get_item_stock,
    get_transaction,
    record_cash_sale,
    record_credit_sale,
    record_payment,
    record_stock_purchase,
    undo_last_transaction,
    undo_transaction,
)


def _snapshot_ledger(
    conn: sqlite3.Connection,
) -> tuple[list[tuple], list[tuple], list[tuple]]:
    txs = [tuple(r) for r in conn.execute("SELECT * FROM transactions ORDER BY id;")]
    lines = [
        tuple(r) for r in conn.execute("SELECT * FROM transaction_lines ORDER BY id;")
    ]
    audits = [tuple(r) for r in conn.execute("SELECT * FROM audit_log ORDER BY id;")]
    return txs, lines, audits


def test_credit_sale_cash_sale_payment_and_stock_purchase_flow(
    db_conn: sqlite3.Connection,
) -> None:
    chawal = add_item(
        db_conn, name="chawal", unit="kg", price=280, stock=10, reorder_level=4
    )
    anday = add_item(
        db_conn, name="anday", unit="dozen", price=360, stock=5, reorder_level=2
    )
    ali = add_customer(db_conn, name="Ali Raza")

    # Credit sale: 2.5 kg chawal (700) + 1 dozen anday (360) = 1060
    credit_res = record_credit_sale(
        db_conn,
        customer_id=ali.id,
        lines=[
            LineItemInput(item_id=chawal.id, quantity=Decimal("2.5")),
            LineItemInput(item_id=anday.id, quantity=1),
        ],
        source_text="dhai kilo chawal aur ek dozen anday Ali ke khate mein",
        confirmed_at="2026-12-07T11:00:00+00:00",
    )
    assert credit_res.transaction.type == "credit_sale"
    assert credit_res.transaction.total_amount == 1060
    assert credit_res.low_stock_warnings == ()
    assert get_customer_balance(db_conn, ali.id) == 1060
    assert get_item_stock(db_conn, chawal.id) == Decimal("7.5")
    assert get_item_stock(db_conn, anday.id) == Decimal("4")

    # Walk-in cash sale drops chawal below reorder_level (7.5 - 5 = 2.5 < 4)
    cash_res = record_cash_sale(
        db_conn,
        lines=[LineItemInput(item_id=chawal.id, quantity=5)],
        source_text="panch kilo chawal cash",
    )
    assert cash_res.transaction.type == "cash_sale"
    assert cash_res.transaction.customer_id is None
    assert cash_res.transaction.total_amount == 1400
    assert len(cash_res.low_stock_warnings) == 1
    assert cash_res.low_stock_warnings[0].item_id == chawal.id
    assert cash_res.low_stock_warnings[0].stock == Decimal("2.5")
    assert get_customer_balance(db_conn, ali.id) == 1060
    assert get_item_stock(db_conn, chawal.id) == Decimal("2.5")

    # Customer payment reduces udhaar
    pay_res = record_payment(
        db_conn, customer_id=ali.id, amount=460, source_text="Ali ne 460 diye"
    )
    assert pay_res.transaction.type == "payment_received"
    assert pay_res.transaction.total_amount == 460
    assert get_customer_balance(db_conn, ali.id) == 600

    # Stock purchase replenishes stock without changing customer balance or retail price
    purchase_res = record_stock_purchase(
        db_conn,
        lines=[PurchaseLineInput(item_id=chawal.id, quantity=10, unit_cost=240)],
        source_text="das kilo chawal khareeda",
    )
    assert purchase_res.transaction.type == "stock_purchase"
    assert purchase_res.transaction.total_amount == 2400
    assert get_item_stock(db_conn, chawal.id) == Decimal("12.5")
    assert get_customer_balance(db_conn, ali.id) == 600


def test_history_is_never_modified_or_deleted(db_conn: sqlite3.Connection) -> None:
    item = add_item(db_conn, name="chini", unit="kg", price=160, stock=20)
    customer = add_customer(db_conn, name="Hamza")

    sale = record_credit_sale(
        db_conn,
        customer_id=customer.id,
        lines=[LineItemInput(item_id=item.id, quantity=3)],
    ).transaction
    payment = record_payment(db_conn, customer_id=customer.id, amount=200).transaction

    txs_before, lines_before, audits_before = _snapshot_ledger(db_conn)

    rev = undo_last_transaction(db_conn).transaction
    assert rev.type == "reversal"
    assert rev.reverses_id == payment.id

    txs_after, lines_after, audits_after = _snapshot_ledger(db_conn)

    # Every pre-existing row in transactions, transaction_lines, and audit_log is untouched
    assert len(txs_after) == len(txs_before) + 1
    assert txs_after[: len(txs_before)] == txs_before
    assert lines_after[: len(lines_before)] == lines_before
    assert len(audits_after) == len(audits_before) + 1
    assert audits_after[: len(audits_before)] == audits_before

    # Original sale still intact
    assert get_transaction(db_conn, sale.id) == sale


def test_money_is_always_integer(db_conn: sqlite3.Connection) -> None:
    # Odd price * 0.5 kg uses Decimal ROUND_HALF_UP and yields pure int
    item = add_item(db_conn, name="chai", unit="packet", price=281, stock=10)
    customer = add_customer(db_conn, name="Usman")

    res = record_credit_sale(
        db_conn,
        customer_id=customer.id,
        lines=[LineItemInput(item_id=item.id, quantity=Decimal("0.5"))],
    )
    tx = res.transaction
    assert type(tx.total_amount) is int
    assert tx.total_amount == 141
    assert type(tx.lines[0].unit_price) is int
    assert type(tx.lines[0].line_total) is int

    balance = get_customer_balance(db_conn, customer.id)
    assert type(balance) is int
    assert balance == 141

    # Verify SQLite storage types are strictly integer
    tx_types = db_conn.execute(
        "SELECT typeof(total_amount) AS t FROM transactions WHERE id = ?;", (tx.id,)
    ).fetchone()
    line_types = db_conn.execute(
        "SELECT typeof(unit_price) AS up, typeof(line_total) AS lt FROM transaction_lines WHERE transaction_id = ?;",
        (tx.id,),
    ).fetchone()
    assert tx_types["t"] == "integer"
    assert line_types["up"] == "integer"
    assert line_types["lt"] == "integer"

    # Reject float/bool money inputs in services
    with pytest.raises(ValidationError, match="integer"):
        record_payment(db_conn, customer_id=customer.id, amount=50.5)  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="integer"):
        record_payment(db_conn, customer_id=customer.id, amount=True)  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="integer"):
        record_stock_purchase(
            db_conn,
            lines=[PurchaseLineInput(item_id=item.id, quantity=2, unit_cost=199.9)],  # type: ignore[arg-type]
        )


def test_insufficient_stock_check_prevents_partial_writes(
    db_conn: sqlite3.Connection,
) -> None:
    item = add_item(db_conn, name="ghee", unit="kg", price=550, stock=3)
    customer = add_customer(db_conn, name="Zain")
    before = _snapshot_ledger(db_conn)

    # Single line exceeding stock
    with pytest.raises(InsufficientStockError, match="Insufficient stock"):
        record_credit_sale(
            db_conn,
            customer_id=customer.id,
            lines=[LineItemInput(item_id=item.id, quantity=4)],
        )

    # Two lines for same item whose combined quantity exceeds stock
    with pytest.raises(InsufficientStockError, match="Insufficient stock"):
        record_cash_sale(
            db_conn,
            lines=[
                LineItemInput(item_id=item.id, quantity=2),
                LineItemInput(item_id=item.id, quantity=2),
            ],
        )

    assert _snapshot_ledger(db_conn) == before
    assert get_item_stock(db_conn, item.id) == Decimal("3")
    assert get_customer_balance(db_conn, customer.id) == 0


def test_undo_reverses_sale_payment_and_already_reversed_safely(
    db_conn: sqlite3.Connection,
) -> None:
    item = add_item(db_conn, name="daal", unit="kg", price=300, stock=10)
    customer = add_customer(db_conn, name="Salman")

    sale = record_credit_sale(
        db_conn,
        customer_id=customer.id,
        lines=[LineItemInput(item_id=item.id, quantity=2)],
    ).transaction
    payment = record_payment(db_conn, customer_id=customer.id, amount=250).transaction

    assert get_customer_balance(db_conn, customer.id) == 350
    assert get_item_stock(db_conn, item.id) == Decimal("8")

    # First undo_last reverses payment
    rev_payment = undo_last_transaction(db_conn).transaction
    assert rev_payment.reverses_id == payment.id
    assert rev_payment.total_amount == -250
    assert get_customer_balance(db_conn, customer.id) == 600

    # Second undo_last skips the already-reversed payment and reversal, reversing the sale
    rev_sale = undo_last_transaction(db_conn).transaction
    assert rev_sale.reverses_id == sale.id
    assert rev_sale.total_amount == -600
    assert rev_sale.lines[0].quantity == Decimal("-2")
    assert rev_sale.lines[0].line_total == -600
    assert get_customer_balance(db_conn, customer.id) == 0
    assert get_item_stock(db_conn, item.id) == Decimal("10")

    snapshot = _snapshot_ledger(db_conn)

    # Third undo_last has no non-reversed transactions left
    with pytest.raises(UndoError, match="No non-reversed transaction"):
        undo_last_transaction(db_conn)

    # Explicitly undoing an already-reversed transaction raises UndoError safely
    with pytest.raises(UndoError, match="already been reversed"):
        undo_transaction(db_conn, sale.id)

    # Explicitly undoing a reversal transaction raises UndoError safely
    with pytest.raises(UndoError, match="already a reversal"):
        undo_transaction(db_conn, rev_sale.id)

    assert _snapshot_ledger(db_conn) == snapshot


def test_undo_stock_purchase_fails_safely_when_stock_already_sold(
    db_conn: sqlite3.Connection,
) -> None:
    item = add_item(db_conn, name="atta", unit="kg", price=150, stock=2)

    purchase = record_stock_purchase(
        db_conn,
        lines=[PurchaseLineInput(item_id=item.id, quantity=5, unit_cost=120)],
    ).transaction
    assert get_item_stock(db_conn, item.id) == Decimal("7")

    # Sell 4 kg, leaving only 3 kg in stock (< 5 kg from the purchase)
    record_cash_sale(
        db_conn,
        lines=[LineItemInput(item_id=item.id, quantity=4)],
    )
    assert get_item_stock(db_conn, item.id) == Decimal("3")

    snapshot = _snapshot_ledger(db_conn)

    with pytest.raises(UndoError, match="already been sold"):
        undo_transaction(db_conn, purchase.id)

    # Verify all data remained completely unchanged
    assert _snapshot_ledger(db_conn) == snapshot
    assert get_item_stock(db_conn, item.id) == Decimal("3")


def test_undo_cash_sale_and_stock_purchase_when_reversible(
    db_conn: sqlite3.Connection,
) -> None:
    item = add_item(db_conn, name="namak", unit="packet", price=60, stock=5)
    customer = add_customer(db_conn, name="Tariq")

    purchase = record_stock_purchase(
        db_conn, lines=[PurchaseLineInput(item_id=item.id, quantity=4, unit_cost=45)]
    ).transaction
    assert get_item_stock(db_conn, item.id) == Decimal("9")

    cash_sale = record_cash_sale(
        db_conn,
        customer_id=customer.id,
        lines=[LineItemInput(item_id=item.id, quantity=2)],
    ).transaction
    assert get_item_stock(db_conn, item.id) == Decimal("7")
    assert get_customer_balance(db_conn, customer.id) == 0

    rev_cash = undo_last_transaction(db_conn).transaction
    assert rev_cash.reverses_id == cash_sale.id
    assert get_item_stock(db_conn, item.id) == Decimal("9")
    assert get_customer_balance(db_conn, customer.id) == 0

    rev_purchase = undo_last_transaction(db_conn).transaction
    assert rev_purchase.reverses_id == purchase.id
    assert get_item_stock(db_conn, item.id) == Decimal("5")

