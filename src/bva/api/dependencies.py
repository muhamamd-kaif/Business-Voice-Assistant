"""FastAPI dependencies providing request-scoped DB connections and session isolation."""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from fastapi import Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from bva.db import connect, init_db
from bva.mcp_server.tools import UndoProposalStore
from bva.services import ProposalStore, ensure_default_items_seeded

SESSION_HEADER_NAME = "X-BVA-Session"
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
DEFAULT_MAX_SESSIONS = 64
DEFAULT_SESSION_TTL_SECONDS = 3600.0
_session_header_scheme = APIKeyHeader(
    name=SESSION_HEADER_NAME,
    auto_error=False,
    description="Optional per-session workspace ID (8-64 chars: A-Za-z0-9_-).",
)


def validate_session_id(raw: str | None) -> str | None:
    """Validate X-BVA-Session header; return None if omitted, or raise 400 if invalid."""
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if not _SESSION_ID_RE.fullmatch(cleaned):
        raise HTTPException(
            status_code=400,
            detail="Invalid X-BVA-Session header.",
        )
    return cleaned


@dataclass(slots=True)
class SessionEntry:
    """Isolated database path and proposal/undo stores for a single visitor session."""

    db_path: Path
    proposal_store: ProposalStore
    undo_store: UndoProposalStore
    last_used: float


class SessionManager:
    """Thread-safe, bounded (LRU + TTL) manager for per-session SQLite DBs and stores."""

    def __init__(
        self,
        *,
        base_db_path: Path,
        seed_defaults: bool,
        proposal_ttl_seconds: int = 300,
        now_fn: Callable[[], datetime] | None = None,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        session_ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._sessions_dir = (base_db_path.resolve().parent / "sessions").resolve()
        self._seed_defaults = seed_defaults
        self._proposal_ttl_seconds = proposal_ttl_seconds
        self._now_fn = now_fn
        self._max_sessions = max(1, max_sessions)
        self._session_ttl_seconds = session_ttl_seconds
        self._clock = clock_fn or time.monotonic
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, SessionEntry] = OrderedDict()

    def _remove_entry_files(self, entry: SessionEntry) -> None:
        for suffix in ("", "-wal", "-shm"):
            target = Path(f"{entry.db_path}{suffix}")
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass

    def _evict_expired_locked(self, now: float) -> None:
        if self._session_ttl_seconds <= 0:
            return
        expired_ids = [
            sid
            for sid, entry in self._sessions.items()
            if (now - entry.last_used) > self._session_ttl_seconds
        ]
        for sid in expired_ids:
            entry = self._sessions.pop(sid)
            self._remove_entry_files(entry)

    def get_or_create(self, session_id: str) -> SessionEntry:
        """Return an initialized SessionEntry for session_id, evicting expired/LRU entries."""
        with self._lock:
            now = self._clock()
            self._evict_expired_locked(now)

            existing = self._sessions.get(session_id)
            if existing is not None:
                existing.last_used = now
                self._sessions.move_to_end(session_id)
                return existing

            while len(self._sessions) >= self._max_sessions:
                _, evicted = self._sessions.popitem(last=False)
                self._remove_entry_files(evicted)

            self._sessions_dir.mkdir(parents=True, exist_ok=True)
            session_db = (self._sessions_dir / f"{session_id}.db").resolve()
            if session_db.parent != self._sessions_dir:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid X-BVA-Session path.",
                )

            with closing(connect(session_db)) as conn:
                init_db(conn)
                if self._seed_defaults:
                    ensure_default_items_seeded(conn)

            entry = SessionEntry(
                db_path=session_db,
                proposal_store=ProposalStore(
                    ttl_seconds=self._proposal_ttl_seconds,
                    now_fn=self._now_fn,
                ),
                undo_store=UndoProposalStore(ttl_seconds=self._proposal_ttl_seconds),
                last_used=now,
            )
            self._sessions[session_id] = entry
            return entry

    def active_session_ids(self) -> list[str]:
        """Return currently tracked session IDs (oldest to newest)."""
        with self._lock:
            return list(self._sessions.keys())


def get_session_entry(
    request: Request,
    x_bva_session: str | None = Security(_session_header_scheme),
) -> SessionEntry | None:
    """Resolve optional X-BVA-Session header into an isolated SessionEntry."""
    session_id = validate_session_id(x_bva_session)
    if session_id is None:
        return None
    manager: SessionManager = request.app.state.session_manager
    return manager.get_or_create(session_id)


def get_db(
    request: Request,
    entry: SessionEntry | None = Depends(get_session_entry),
) -> Iterator[sqlite3.Connection]:
    """Open a fresh SQLite connection (session-scoped when X-BVA-Session is set)."""
    db_path = entry.db_path if entry is not None else request.app.state.db_path
    conn = connect(db_path)
    try:
        yield conn
    finally:
        conn.close()


def get_proposal_store(
    request: Request,
    entry: SessionEntry | None = Depends(get_session_entry),
) -> ProposalStore:
    """Return the session-scoped or default ProposalStore."""
    if entry is not None:
        return entry.proposal_store
    return request.app.state.proposal_store


def get_undo_store(
    request: Request,
    entry: SessionEntry | None = Depends(get_session_entry),
) -> UndoProposalStore:
    """Return the session-scoped or default UndoProposalStore."""
    if entry is not None:
        return entry.undo_store
    return request.app.state.undo_store
