"""Catalogue and inventory management services."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from bva.db.connection import transaction
from bva.services._helpers import (
    decimal_from_db,
    decimal_to_db,
    encode_aliases,
    matches_substring,
    parse_decimal,
    require_int_money,
    require_non_empty_text,
    write_audit_log,
)
from bva.services.exceptions import NotFoundError, ValidationError
from bva.services.types import Item, QuantityInput


def _row_to_item(row: sqlite3.Row) -> Item:
    is_active = bool(row["is_active"]) if "is_active" in row.keys() else True
    return Item(
        id=int(row["id"]),
        name=str(row["name"]),
        aliases=list(json.loads(row["aliases"])),
        unit=str(row["unit"]),
        price=int(row["price"]),
        stock=decimal_from_db(row["stock"]),
        reorder_level=decimal_from_db(row["reorder_level"]),
        is_active=is_active,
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


def list_items(
    conn: sqlite3.Connection,
    query: str | None = None,
    *,
    include_inactive: bool = False,
) -> list[Item]:
    """List items, optionally filtered by substring on name/aliases and active status."""
    if include_inactive:
        rows = conn.execute("SELECT * FROM items ORDER BY id ASC;").fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM items WHERE is_active = 1 ORDER BY id ASC;"
        ).fetchall()
    items = [_row_to_item(row) for row in rows]
    if query is None or not query.strip():
        return items
    return [item for item in items if matches_substring(query, item.name, item.aliases)]


def search_items(
    conn: sqlite3.Connection,
    query: str,
    *,
    include_inactive: bool = False,
) -> list[Item]:
    """Search items by case-insensitive substring match against name and aliases."""
    clean_query = require_non_empty_text(query, "query")
    return list_items(conn, query=clean_query, include_inactive=include_inactive)


def update_item_stock(
    conn: sqlite3.Connection,
    item_id: int,
    new_stock: QuantityInput,
) -> Item:
    """Update an item's stock quantity (non-negative) and record a CATALOGUE_UPDATE_STOCK audit entry."""
    valid_stock = parse_decimal(new_stock, "stock", allow_zero=True)
    with transaction(conn):
        existing = get_item(conn, item_id)
        conn.execute(
            "UPDATE items SET stock = ? WHERE id = ?;",
            (decimal_to_db(valid_stock), item_id),
        )
        write_audit_log(
            conn,
            "CATALOGUE_UPDATE_STOCK",
            {
                "item_id": item_id,
                "name": existing.name,
                "old_stock": str(existing.stock),
                "new_stock": str(valid_stock),
            },
        )
        return get_item(conn, item_id)


@dataclass(frozen=True, slots=True)
class DeleteOrArchiveResult:
    """Outcome of deleting an unused item or archiving an item referenced by history."""

    action: Literal["deleted", "archived"]
    item: Item


def delete_or_archive_item(
    conn: sqlite3.Connection,
    item_id: int,
) -> DeleteOrArchiveResult:
    """Delete an unused item, or archive (is_active=0) if referenced by transaction_lines (Hard Rule 2)."""
    with transaction(conn):
        existing = get_item(conn, item_id)
        has_history = (
            conn.execute(
                "SELECT 1 FROM transaction_lines WHERE item_id = ? LIMIT 1;",
                (item_id,),
            ).fetchone()
            is not None
        )
        if has_history:
            conn.execute(
                "UPDATE items SET is_active = 0 WHERE id = ?;",
                (item_id,),
            )
            write_audit_log(
                conn,
                "CATALOGUE_ARCHIVE_ITEM",
                {"item_id": item_id, "name": existing.name},
            )
            return DeleteOrArchiveResult(
                action="archived",
                item=get_item(conn, item_id),
            )

        conn.execute("DELETE FROM items WHERE id = ?;", (item_id,))
        write_audit_log(
            conn,
            "CATALOGUE_DELETE_ITEM",
            {"item_id": item_id, "name": existing.name},
        )
        return DeleteOrArchiveResult(action="deleted", item=existing)


DEFAULT_CATALOGUE_ITEMS: tuple[dict[str, Any], ...] = (
    {
        "name": "chawal",
        "aliases": ("rice", "chaawal", "basmati"),
        "unit": "kg",
        "price": 280,
        "stock": 50,
        "reorder_level": 10,
    },
    {
        "name": "anday",
        "aliases": ("eggs", "anda"),
        "unit": "dozen",
        "price": 360,
        "stock": 20,
        "reorder_level": 5,
    },
    {
        "name": "chini",
        "aliases": ("sugar", "cheeni"),
        "unit": "kg",
        "price": 160,
        "stock": 40,
        "reorder_level": 8,
    },
    {
        "name": "atta",
        "aliases": ("flour", "aata"),
        "unit": "kg",
        "price": 150,
        "stock": 60,
        "reorder_level": 15,
    },
    {
        "name": "daal chana",
        "aliases": ("chana dal", "daal"),
        "unit": "kg",
        "price": 300,
        "stock": 25,
        "reorder_level": 5,
    },
    {
        "name": "cooking oil",
        "aliases": ("oil", "tail"),
        "unit": "litre",
        "price": 520,
        "stock": 30,
        "reorder_level": 6,
    },
    {
        "name": "chai patti",
        "aliases": ("tea", "patti"),
        "unit": "packet",
        "price": 450,
        "stock": 18,
        "reorder_level": 4,
    },
    {
        "name": "doodh",
        "aliases": ("milk", "tetra milk"),
        "unit": "litre",
        "price": 260,
        "stock": 24,
        "reorder_level": 6,
    },
    {
        "name": "namak",
        "aliases": ("salt",),
        "unit": "packet",
        "price": 60,
        "stock": 35,
        "reorder_level": 8,
    },
    {
        "name": "sabun",
        "aliases": ("soap", "bath soap"),
        "unit": "piece",
        "price": 120,
        "stock": 30,
        "reorder_level": 5,
    },
)


def ensure_default_items_seeded(conn: sqlite3.Connection) -> int:
    """Seed only the default items/stock catalogue when items table is completely empty."""
    if list_items(conn, include_inactive=True):
        return 0
    added = 0
    for item in DEFAULT_CATALOGUE_ITEMS:
        add_item(conn, **item)
        added += 1
    return added
