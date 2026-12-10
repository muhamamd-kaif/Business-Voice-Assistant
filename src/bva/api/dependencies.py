"""FastAPI dependencies providing request-scoped DB connections and ProposalStore."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator

from fastapi import Request

from bva.db import connect
from bva.mcp_server.tools import UndoProposalStore
from bva.services import ProposalStore


def get_db(request: Request) -> Iterator[sqlite3.Connection]:
    """Open a fresh SQLite connection for the request and close it on completion."""
    conn = connect(request.app.state.db_path)
    try:
        yield conn
    finally:
        conn.close()


def get_proposal_store(request: Request) -> ProposalStore:
    """Return the application's thread-safe ProposalStore."""
    return request.app.state.proposal_store


def get_undo_store(request: Request) -> UndoProposalStore:
    """Return the application's thread-safe UndoProposalStore."""
    return request.app.state.undo_store
