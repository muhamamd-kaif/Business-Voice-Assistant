"""FastAPI application factory and domain exception mapping."""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import closing
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from bva.api.dependencies import (
    DEFAULT_MAX_SESSIONS,
    DEFAULT_SESSION_TTL_SECONDS,
    SessionManager,
)
from bva.api.routes import router
from bva.api.schemas import ProposalResponse
from bva.asr import Transcriber
from bva.db import connect, init_db
from bva.mcp_server.tools import UndoProposalStore
from bva.services import (
    InsufficientStockError,
    NotFoundError,
    ProposalExpiredError,
    ProposalStaleError,
    ProposalStateError,
    ProposalStore,
    UndoError,
    ValidationError,
    ensure_default_items_seeded,
)


def _env_true(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def create_app(
    db_path: str | Path | None = None,
    *,
    proposal_ttl_seconds: int = 300,
    now_fn: Callable[[], datetime] | None = None,
    seed_defaults: bool = False,
    transcriber: Transcriber | None = None,
    max_sessions: int = DEFAULT_MAX_SESSIONS,
    session_ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS,
    session_clock_fn: Callable[[], float] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application with an initialized SQLite DB."""
    resolved_db_path = Path(
        db_path if db_path is not None else os.environ.get("BVA_DB_PATH", "bva.db")
    )
    should_seed = seed_defaults or _env_true("BVA_SEED_DEFAULTS")
    with closing(connect(resolved_db_path)) as conn:
        init_db(conn)
        if should_seed:
            ensure_default_items_seeded(conn)

    app = FastAPI(title="Business Voice Assistant API", version="0.1.0")
    app.state.db_path = resolved_db_path
    app.state.proposal_store = ProposalStore(
        ttl_seconds=proposal_ttl_seconds,
        now_fn=now_fn,
    )
    app.state.undo_store = UndoProposalStore(
        ttl_seconds=proposal_ttl_seconds,
    )
    app.state.session_manager = SessionManager(
        base_db_path=resolved_db_path,
        seed_defaults=should_seed,
        proposal_ttl_seconds=proposal_ttl_seconds,
        now_fn=now_fn,
        max_sessions=max_sessions,
        session_ttl_seconds=session_ttl_seconds,
        clock_fn=session_clock_fn,
    )
    app.state.transcriber = transcriber

    @app.exception_handler(NotFoundError)
    async def _handle_not_found(_request: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ValidationError)
    async def _handle_validation(
        _request: Request, exc: ValidationError
    ) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(ProposalExpiredError)
    async def _handle_expired(
        _request: Request, exc: ProposalExpiredError
    ) -> JSONResponse:
        return JSONResponse(status_code=410, content={"detail": str(exc)})

    @app.exception_handler(ProposalStaleError)
    async def _handle_stale(
        _request: Request, exc: ProposalStaleError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={
                "detail": str(exc),
                "proposal": ProposalResponse.from_domain(exc.fresh_proposal).model_dump(
                    mode="json"
                ),
            },
        )

    @app.exception_handler(ProposalStateError)
    async def _handle_proposal_state(
        _request: Request, exc: ProposalStateError
    ) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(InsufficientStockError)
    async def _handle_insufficient_stock(
        _request: Request, exc: InsufficientStockError
    ) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(UndoError)
    async def _handle_undo(_request: Request, exc: UndoError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    app.include_router(router)
    return app
