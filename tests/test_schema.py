"""Tests for SQLite schema, constraints, and append-only triggers."""

from __future__ import annotations

import sqlite3

import pytest

from bva.services import LineItemInput, add_customer, add_item, record_credit_sale


def test_schema_creates_expected_tables(db_conn: sqlite3.Connection) -> None:
    rows = db_conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%';"
    ).fetchall()
    table_names = {row["name"] for row in rows}
    assert table_names == {
        "items",
        "customers",
        "transactions",
        "transaction_lines",
        "audit_log",
    }


def test_append_only_triggers_block_update_and_delete(
    db_conn: sqlite3.Connection,
) -> None:
    item = add_item(db_conn, name="chawal", unit="kg", price=280, stock=10)
    customer = add_customer(db_conn, name="Ali Raza")
    result = record_credit_sale(
        db_conn,
        customer_id=customer.id,
        lines=[LineItemInput(item_id=item.id, quantity=2)],
        source_text="do kilo chawal Ali ke khate mein",
    )
    tx_id = result.transaction.id

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db_conn.execute(
            "UPDATE transactions SET total_amount = 1 WHERE id = ?;", (tx_id,)
        )

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db_conn.execute("DELETE FROM transactions WHERE id = ?;", (tx_id,))

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db_conn.execute(
            "UPDATE transaction_lines SET line_total = 1 WHERE transaction_id = ?;",
            (tx_id,),
        )

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db_conn.execute(
            "DELETE FROM transaction_lines WHERE transaction_id = ?;", (tx_id,)
        )

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db_conn.execute("UPDATE audit_log SET action = 'TAMPERED';")

    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db_conn.execute("DELETE FROM audit_log;")


def test_db_rejects_float_money_and_double_reversal(
    db_conn: sqlite3.Connection,
) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        db_conn.execute(
            "INSERT INTO items (name, unit, price, stock) VALUES ('oil', 'litre', 499.5, 5);"
        )

    item = add_item(db_conn, name="anday", unit="dozen", price=360, stock=10)
    customer = add_customer(db_conn, name="Bilal")
    tx = record_credit_sale(
        db_conn,
        customer_id=customer.id,
        lines=[LineItemInput(item_id=item.id, quantity=1)],
    ).transaction

    with pytest.raises(sqlite3.IntegrityError):
        db_conn.execute(
            """
            INSERT INTO transactions (timestamp, type, customer_id, total_amount, confirmed_at)
            VALUES ('2026-01-01T00:00:00+00:00', 'cash_sale', NULL, 10.5, '2026-01-01T00:00:00+00:00');
            """
        )

    db_conn.execute(
        """
        INSERT INTO transactions (
            timestamp, type, customer_id, total_amount, reverses_id, source_text, confirmed_at
        )
        VALUES ('2026-01-01T00:00:00+00:00', 'reversal', ?, ?, ?, '', '2026-01-01T00:00:00+00:00');
        """,
        (customer.id, -tx.total_amount, tx.id),
    )

    with pytest.raises(sqlite3.IntegrityError):
        db_conn.execute(
            """
            INSERT INTO transactions (
                timestamp, type, customer_id, total_amount, reverses_id, source_text, confirmed_at
            )
            VALUES ('2026-01-01T00:00:01+00:00', 'reversal', ?, ?, ?, '', '2026-01-01T00:00:01+00:00');
            """,
            (customer.id, -tx.total_amount, tx.id),
        )
