"""Seed the local SQLite database with sample kiryana items and synthetic customers."""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bva.db import connect, init_db
from bva.services import add_customer, add_item, list_customers, list_items

SAMPLE_ITEMS = [
    {
        "name": "chawal",
        "aliases": ["rice", "chaawal", "basmati"],
        "unit": "kg",
        "price": 280,
        "stock": 50,
        "reorder_level": 10,
    },
    {
        "name": "anday",
        "aliases": ["eggs", "anda"],
        "unit": "dozen",
        "price": 360,
        "stock": 20,
        "reorder_level": 5,
    },
    {
        "name": "chini",
        "aliases": ["sugar", "cheeni"],
        "unit": "kg",
        "price": 160,
        "stock": 40,
        "reorder_level": 8,
    },
    {
        "name": "atta",
        "aliases": ["flour", "aata"],
        "unit": "kg",
        "price": 150,
        "stock": 60,
        "reorder_level": 15,
    },
    {
        "name": "daal chana",
        "aliases": ["chana dal", "daal"],
        "unit": "kg",
        "price": 300,
        "stock": 25,
        "reorder_level": 5,
    },
    {
        "name": "cooking oil",
        "aliases": ["oil", "tail"],
        "unit": "litre",
        "price": 520,
        "stock": 30,
        "reorder_level": 6,
    },
    {
        "name": "chai patti",
        "aliases": ["tea", "patti"],
        "unit": "packet",
        "price": 450,
        "stock": 18,
        "reorder_level": 4,
    },
    {
        "name": "doodh",
        "aliases": ["milk", "tetra milk"],
        "unit": "litre",
        "price": 260,
        "stock": 24,
        "reorder_level": 6,
    },
    {
        "name": "namak",
        "aliases": ["salt"],
        "unit": "packet",
        "price": 60,
        "stock": 35,
        "reorder_level": 8,
    },
    {
        "name": "sabun",
        "aliases": ["soap", "bath soap"],
        "unit": "piece",
        "price": 120,
        "stock": 30,
        "reorder_level": 5,
    },
]

SAMPLE_CUSTOMERS = [
    {"name": "Ali Raza", "aliases": ["Ali"], "phone": None},
    {"name": "Bilal Ahmed", "aliases": ["Bilal"], "phone": None},
    {"name": "Usman Tariq", "aliases": ["Usman"], "phone": None},
]


def seed_items_only(db_path: Path) -> int:
    """Initialize db_path and insert missing sample items only (no customers or transactions)."""
    with closing(connect(db_path)) as conn:
        init_db(conn)
        existing_items = {
            item.name.casefold() for item in list_items(conn, include_inactive=True)
        }
        items_added = 0
        for item in SAMPLE_ITEMS:
            if item["name"].casefold() not in existing_items:
                add_item(conn, **item)
                items_added += 1
    return items_added


def seed_database(db_path: Path) -> tuple[int, int]:
    """Initialize db_path and insert missing sample items and synthetic customers."""
    with closing(connect(db_path)) as conn:
        init_db(conn)
        existing_items = {item.name.casefold() for item in list_items(conn)}
        existing_customers = {c.name.casefold() for c in list_customers(conn)}

        items_added = 0
        for item in SAMPLE_ITEMS:
            if item["name"].casefold() not in existing_items:
                add_item(conn, **item)
                items_added += 1

        customers_added = 0
        for customer in SAMPLE_CUSTOMERS:
            if customer["name"].casefold() not in existing_customers:
                add_customer(conn, **customer)
                customers_added += 1

    return items_added, customers_added


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed BVA SQLite database.")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(os.environ.get("BVA_DB_PATH", "bva.db")),
        help="Path to SQLite DB file (default: BVA_DB_PATH or bva.db)",
    )
    args = parser.parse_args()
    items_added, customers_added = seed_database(args.db)
    print(
        f"Seeded {args.db}: added {items_added} item(s) and {customers_added} customer(s)."
    )


if __name__ == "__main__":
    main()
