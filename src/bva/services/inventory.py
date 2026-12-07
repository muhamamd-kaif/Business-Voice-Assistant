"""Catalogue and inventory management services."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from decimal import Decimal

from bva.db.connection import transaction
from bva.services._helpers import (
    decimal_from_db,
    decimal_to_db,
    encode_aliases,
    parse_decimal,
    require_int_money,
    require_non_empty_text,
    write_audit_log,
)
from bva.services.exceptions import NotFoundError, ValidationError
from bva.services.types import Item, QuantityInput


def _row_to_item(row: sqlite3.Row) -> Item:
    return Item(
        id=int(row["id"]),
        name=str(row["name"]),
        aliases=list(json.loads(row["aliases"])),
        unit=str(row["unit"]),
        price=int(row["price"]),
        stock=decimal_from_db(row["stock"]),
        reorder_level=decimal_from_db(row["reorder_level"]),
    )


def add_item(
    conn: sqlite3.Connection,
    *,
    name: str,
    unit: str,
    price: int,
    stock: QuantityInput = 0,
    reorder_level: QuantityInput = 0,
    aliases: Sequence[str] | None = None,
) -> Item:
    """Create a new catalogue item and write a CATALOGUE_ADD_ITEM audit entry."""
    clean_name = require_non_empty_text(name, "name")
    clean_unit = require_non_empty_text(unit, "unit")
    valid_price = require_int_money(price, "price", allow_zero=True)
    valid_stock = parse_decimal(stock, "stock", allow_zero=True)
    valid_reorder = parse_decimal(reorder_level, "reorder_level", allow_zero=True)
    aliases_json = encode_aliases(aliases)

    with transaction(conn):
        try:
            cursor = conn.execute(
                """
                INSERT INTO items (name, aliases, unit, price, stock, reorder_level)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    clean_name,
                    aliases_json,
                    clean_unit,
                    valid_price,
                    decimal_to_db(valid_stock),
                    decimal_to_db(valid_reorder),
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ValidationError(
                f"Item with name {clean_name!r} already exists."
            ) from exc

        item_id = int(cursor.lastrowid)
        write_audit_log(
            conn,
            "CATALOGUE_ADD_ITEM",
            {
                "item_id": item_id,
                "name": clean_name,
                "unit": clean_unit,
                "price": valid_price,
                "stock": str(valid_stock),
                "reorder_level": str(valid_reorder),
            },
        )
        return get_item(conn, item_id)


def get_item(conn: sqlite3.Connection, item_id: int) -> Item:
    """Fetch an item by ID or raise NotFoundError."""
    row = conn.execute("SELECT * FROM items WHERE id = ?;", (item_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"Item {item_id} not found.")
    return _row_to_item(row)


def get_item_stock(conn: sqlite3.Connection, item_id: int) -> Decimal:
    """Return the current stock quantity for an item."""
    row = conn.execute(
        "SELECT stock FROM items WHERE id = ?;", (item_id,)
    ).fetchone()
    if row is None:
        raise NotFoundError(f"Item {item_id} not found.")
    return decimal_from_db(row["stock"])
