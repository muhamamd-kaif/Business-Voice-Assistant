"""Tests for catalogue item and customer services."""

from __future__ import annotations

import json
import sqlite3
from decimal import Decimal

import pytest

from bva.services import (
    NotFoundError,
    ValidationError,
    add_customer,
    add_item,
    get_customer,
    get_customer_balance,
    get_item,
    get_item_stock,
)


def test_add_and_get_item_with_audit_log(db_conn: sqlite3.Connection) -> None:
    item = add_item(
        db_conn,
        name="chawal",
        aliases=["rice", "chaawal"],
        unit="kg",
        price=280,
        stock=Decimal("12.5"),
        reorder_level=3,
    )

    fetched = get_item(db_conn, item.id)
    assert fetched == item
    assert type(fetched.price) is int
    assert fetched.price == 280
    assert fetched.aliases == ["rice", "chaawal"]
    assert get_item_stock(db_conn, item.id) == Decimal("12.5")

    audit = db_conn.execute(
        "SELECT action, details FROM audit_log ORDER BY id DESC LIMIT 1;"
    ).fetchone()
    assert audit["action"] == "CATALOGUE_ADD_ITEM"
    assert json.loads(audit["details"])["name"] == "chawal"


def test_add_item_validation_errors(db_conn: sqlite3.Connection) -> None:
    add_item(db_conn, name="chini", unit="kg", price=160, stock=5)

    with pytest.raises(ValidationError, match="already exists"):
        add_item(db_conn, name="chini", unit="kg", price=160, stock=5)

    with pytest.raises(ValidationError, match="integer"):
        add_item(db_conn, name="ata", unit="kg", price=120.5)  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="integer"):
        add_item(db_conn, name="ata", unit="kg", price=True)  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match=">= 0"):
        add_item(db_conn, name="ata", unit="kg", price=-10)

    with pytest.raises(NotFoundError):
        get_item_stock(db_conn, 9999)


def test_add_and_get_customer_with_zero_balance(db_conn: sqlite3.Connection) -> None:
    customer = add_customer(
        db_conn,
        name="Ali Raza",
        aliases=["Ali", "Alee"],
        phone="03001234567",
    )

    fetched = get_customer(db_conn, customer.id)
    assert fetched == customer
    assert fetched.aliases == ["Ali", "Alee"]
    assert fetched.phone == "03001234567"

    balance = get_customer_balance(db_conn, customer.id)
    assert type(balance) is int
    assert balance == 0

    audit = db_conn.execute(
        "SELECT action, details FROM audit_log ORDER BY id DESC LIMIT 1;"
    ).fetchone()
    assert audit["action"] == "CUSTOMER_ADD"
    assert json.loads(audit["details"])["name"] == "Ali Raza"

    with pytest.raises(NotFoundError):
        get_customer_balance(db_conn, 9999)
