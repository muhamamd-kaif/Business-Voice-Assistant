"""Customer management and ledger-derived balance services."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence

from bva.db.connection import transaction
from bva.services._helpers import (
    encode_aliases,
    matches_substring,
    require_non_empty_text,
    write_audit_log,
)
from bva.services.exceptions import NotFoundError, ValidationError
from bva.services.types import Customer


def _row_to_customer(row: sqlite3.Row) -> Customer:
    return Customer(
        id=int(row["id"]),
        name=str(row["name"]),
        aliases=list(json.loads(row["aliases"])),
        phone=str(row["phone"]) if row["phone"] is not None else None,
    )


def add_customer(
    conn: sqlite3.Connection,
    *,
    name: str,
    aliases: Sequence[str] | None = None,
    phone: str | None = None,
) -> Customer:
    """Create a new customer and write a CUSTOMER_ADD audit entry."""
    clean_name = require_non_empty_text(name, "name")
    aliases_json = encode_aliases(aliases)
    clean_phone: str | None = None
    if phone is not None:
        if not isinstance(phone, str) or not phone.strip():
            raise ValidationError("phone must be a non-empty string when provided.")
        clean_phone = phone.strip()

    with transaction(conn):
        cursor = conn.execute(
            "INSERT INTO customers (name, aliases, phone) VALUES (?, ?, ?);",
            (clean_name, aliases_json, clean_phone),
        )
        customer_id = int(cursor.lastrowid)
        write_audit_log(
            conn,
            "CUSTOMER_ADD",
            {
                "customer_id": customer_id,
                "name": clean_name,
                "phone": clean_phone,
            },
        )
        return get_customer(conn, customer_id)


def get_customer(conn: sqlite3.Connection, customer_id: int) -> Customer:
    """Fetch a customer by ID or raise NotFoundError."""
    row = conn.execute(
        "SELECT * FROM customers WHERE id = ?;", (customer_id,)
    ).fetchone()
    if row is None:
        raise NotFoundError(f"Customer {customer_id} not found.")
    return _row_to_customer(row)


def get_customer_balance(conn: sqlite3.Connection, customer_id: int) -> int:
    """Compute customer udhaar balance (credit sales minus payments, with reversals) in integer rupees."""
    get_customer(conn, customer_id)
    row = conn.execute(
        """
        SELECT COALESCE(
            SUM(
                CASE
                    WHEN t.type = 'credit_sale'
                         OR (t.type = 'reversal' AND orig.type = 'credit_sale')
                        THEN t.total_amount
                    WHEN t.type = 'payment_received'
                         OR (t.type = 'reversal' AND orig.type = 'payment_received')
                        THEN -t.total_amount
                    ELSE 0
                END
            ),
            0
        ) AS balance
        FROM transactions t
        LEFT JOIN transactions orig ON t.reverses_id = orig.id
        WHERE t.customer_id = ?;
        """,
        (customer_id,),
    ).fetchone()
    return int(row["balance"])


def list_customers(
    conn: sqlite3.Connection, query: str | None = None
) -> list[Customer]:
    """List all customers, optionally filtered by case-insensitive substring on name or aliases."""
    rows = conn.execute("SELECT * FROM customers ORDER BY id ASC;").fetchall()
    customers = [_row_to_customer(row) for row in rows]
    if query is None or not query.strip():
        return customers
    return [
        customer
        for customer in customers
        if matches_substring(query, customer.name, customer.aliases)
    ]


def search_customers(conn: sqlite3.Connection, query: str) -> list[Customer]:
    """Search customers by case-insensitive substring match against name and aliases."""
    clean_query = require_non_empty_text(query, "query")
    return list_customers(conn, query=clean_query)


def find_exact_or_alias_customers(
    conn: sqlite3.Connection, name: str
) -> list[Customer]:
    """Return all customers whose name or alias matches ``name`` (case-insensitive)."""
    target = " ".join(name.strip().casefold().split())
    if not target:
        return []
    matches: list[Customer] = []
    for cust in list_customers(conn):
        terms = {" ".join(t.strip().casefold().split()) for t in (cust.name, *cust.aliases) if t.strip()}
        if target in terms:
            matches.append(cust)
    return matches
