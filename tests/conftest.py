"""Shared pytest fixtures for BVA Phase 1 tests."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from bva.db import connect, init_db


@pytest.fixture
def db_conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    """Provide an initialized temporary SQLite database connection."""
    conn = connect(tmp_path / "test_ledger.db")
    init_db(conn)
    try:
        yield conn
    finally:
        conn.close()
