"""SQLite schema definition and initialization for the BVA ledger."""

from __future__ import annotations

import sqlite3

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    aliases TEXT NOT NULL DEFAULT '[]',
    unit TEXT NOT NULL,
    price INTEGER NOT NULL CHECK (typeof(price) = 'integer' AND price >= 0),
    stock NUMERIC NOT NULL DEFAULT 0 CHECK (stock >= 0),
    reorder_level NUMERIC NOT NULL DEFAULT 0 CHECK (reorder_level >= 0),
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1))
);

CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    aliases TEXT NOT NULL DEFAULT '[]',
    phone TEXT
);

CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    type TEXT NOT NULL CHECK (
        type IN (
            'credit_sale',
            'cash_sale',
            'payment_received',
            'stock_purchase',
            'reversal'
        )
    ),
    customer_id INTEGER REFERENCES customers(id),
    total_amount INTEGER NOT NULL CHECK (typeof(total_amount) = 'integer'),
    reverses_id INTEGER REFERENCES transactions(id),
    source_text TEXT NOT NULL DEFAULT '',
    confirmed_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_transactions_unique_reversal
    ON transactions(reverses_id)
    WHERE reverses_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_transactions_customer_id
    ON transactions(customer_id);

CREATE TABLE IF NOT EXISTS transaction_lines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id INTEGER NOT NULL REFERENCES transactions(id),
    item_id INTEGER NOT NULL REFERENCES items(id),
    quantity NUMERIC NOT NULL,
    unit_price INTEGER NOT NULL CHECK (typeof(unit_price) = 'integer'),
    line_total INTEGER NOT NULL CHECK (typeof(line_total) = 'integer')
);

CREATE INDEX IF NOT EXISTS idx_transaction_lines_tx_id
    ON transaction_lines(transaction_id);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    action TEXT NOT NULL,
    details TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS trg_transactions_no_update
BEFORE UPDATE ON transactions
BEGIN
    SELECT RAISE(ABORT, 'transactions table is append-only: UPDATE is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS trg_transactions_no_delete
BEFORE DELETE ON transactions
BEGIN
    SELECT RAISE(ABORT, 'transactions table is append-only: DELETE is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS trg_transaction_lines_no_update
BEFORE UPDATE ON transaction_lines
BEGIN
    SELECT RAISE(ABORT, 'transaction_lines table is append-only: UPDATE is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS trg_transaction_lines_no_delete
BEFORE DELETE ON transaction_lines
BEGIN
    SELECT RAISE(ABORT, 'transaction_lines table is append-only: DELETE is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_log_no_update
BEFORE UPDATE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log table is append-only: UPDATE is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_log_no_delete
BEFORE DELETE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log table is append-only: DELETE is forbidden');
END;
"""


def init_db(conn: sqlite3.Connection) -> None:
    """Create all tables, indexes, and append-only triggers if not present."""
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.executescript(SCHEMA_SQL)
    cols = {
        str(row[1])
        for row in conn.execute("PRAGMA table_info(items);").fetchall()
    }
    if "is_active" not in cols:
        conn.execute(
            "ALTER TABLE items ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1 "
            "CHECK (is_active IN (0, 1));"
        )
