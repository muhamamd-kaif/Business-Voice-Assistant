"""Thin FastAPI route handlers delegating business logic to bva.services."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile, status

from bva.api.dependencies import get_db, get_proposal_store, get_undo_store
from bva.api.schemas import (
    ArchiveItemResponse,
    CommitResponse,
    CustomerBalanceResponse,
    CustomerCreateRequest,
    CustomerResponse,
    DailySummaryResponse,
    ItemCreateRequest,
    ItemResponse,
    ItemStockResponse,
    ProposalCreateRequest,
    ProposalResponse,
    SnapshotResponse,
    StockUpdateRequest,
    TransactionResponse,
    TranscribeResponse,
    UndoPreviewRequest,
    UndoPreviewResponse,
    UndoResponse,
)
from bva.asr import (
    MAX_AUDIO_BYTES,
    ASRError,
    GroqWhisperTranscriber,
    build_shop_glossary,
)
from bva.mcp_server.tools import (
    UndoProposalStore,
    cancel_undo_proposal,
    confirm_undo_proposal,
)
from bva.services import (
    LineItemInput,
    ProposalStore,
    PurchaseLineInput,
    ValidationError,
    add_customer,
    add_item,
    cancel_proposal,
    confirm_proposal,
    create_proposal,
    delete_or_archive_item,
    get_customer,
    get_customer_balance,
    get_customer_statement_csv,
    get_daily_summary,
    get_item,
    get_item_stock,
    list_customers,
    list_items,
    list_transactions_between,
    undo_last_transaction,
    update_item_stock,
)

router = APIRouter()

_SNAPSHOT_START_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
_SNAPSHOT_END_UTC = datetime(2100, 1, 1, tzinfo=timezone.utc)


@router.get("/snapshot", response_model=SnapshotResponse)
def api_get_snapshot(
    conn: sqlite3.Connection = Depends(get_db),
) -> SnapshotResponse:
    """Return a read-only snapshot of all items, customers, and transactions.

    Transactions are fetched via ``list_transactions_between`` over the UTC
    window ``[1970-01-01T00:00:00Z, 2100-01-01T00:00:00Z)``, including each
    transaction's ``lines`` and ``reverses_id``.
    """
    items = [
        ItemResponse.from_domain(item)
        for item in list_items(conn, include_inactive=True)
    ]
    customers = [CustomerResponse.from_domain(c) for c in list_customers(conn)]
    transactions = [
        TransactionResponse.from_domain(tx)
        for tx in list_transactions_between(
            conn, _SNAPSHOT_START_UTC, _SNAPSHOT_END_UTC
        )
    ]
    return SnapshotResponse(
        items=items,
        customers=customers,
        transactions=transactions,
    )


@router.get("/items", response_model=list[ItemResponse])
def api_list_items(
    q: str | None = Query(default=None, description="Case-insensitive substring filter"),
    conn: sqlite3.Connection = Depends(get_db),
) -> list[ItemResponse]:
    """List or search catalogue items."""
    return [ItemResponse.from_domain(item) for item in list_items(conn, query=q)]


@router.post("/items", response_model=ItemResponse, status_code=status.HTTP_201_CREATED)
def api_create_item(
    payload: ItemCreateRequest,
    conn: sqlite3.Connection = Depends(get_db),
) -> ItemResponse:
    """Create a new catalogue item."""
    item = add_item(
        conn,
        name=payload.name,
        unit=payload.unit,
        price=payload.price,
        stock=payload.stock,
        reorder_level=payload.reorder_level,
        aliases=payload.aliases,
    )
    return ItemResponse.from_domain(item)


@router.get("/items/{item_id}", response_model=ItemResponse)
def api_get_item(
    item_id: int,
    conn: sqlite3.Connection = Depends(get_db),
) -> ItemResponse:
    """Get a single catalogue item by ID."""
    return ItemResponse.from_domain(get_item(conn, item_id))


@router.get("/items/{item_id}/stock", response_model=ItemStockResponse)
def api_get_item_stock(
    item_id: int,
    conn: sqlite3.Connection = Depends(get_db),
) -> ItemStockResponse:
    """Get the current stock quantity for an item."""
    stock = get_item_stock(conn, item_id)
    return ItemStockResponse(item_id=item_id, stock=stock)


@router.patch("/items/{item_id}/stock", response_model=ItemResponse)
def api_update_item_stock(
    item_id: int,
    payload: StockUpdateRequest,
    conn: sqlite3.Connection = Depends(get_db),
) -> ItemResponse:
    """Update an item's stock quantity via update_item_stock."""
    updated = update_item_stock(conn, item_id, payload.stock)
    return ItemResponse.from_domain(updated)


@router.post("/items/{item_id}/archive", response_model=ArchiveItemResponse)
def api_archive_item(
    item_id: int,
    conn: sqlite3.Connection = Depends(get_db),
) -> ArchiveItemResponse:
    """Delete an unused item or archive it (is_active=0) if referenced by ledger history."""
    result = delete_or_archive_item(conn, item_id)
    return ArchiveItemResponse(
        action=result.action,
        item=ItemResponse.from_domain(result.item),
    )


@router.get("/customers", response_model=list[CustomerResponse])
def api_list_customers(
    q: str | None = Query(default=None, description="Case-insensitive substring filter"),
    conn: sqlite3.Connection = Depends(get_db),
) -> list[CustomerResponse]:
    """List or search customers."""
    return [CustomerResponse.from_domain(c) for c in list_customers(conn, query=q)]


@router.post(
    "/customers",
    response_model=CustomerResponse,
    status_code=status.HTTP_201_CREATED,
)
def api_create_customer(
    payload: CustomerCreateRequest,
    conn: sqlite3.Connection = Depends(get_db),
) -> CustomerResponse:
    """Create a new customer."""
    customer = add_customer(
        conn,
        name=payload.name,
        aliases=payload.aliases,
        phone=payload.phone,
    )
    return CustomerResponse.from_domain(customer)


@router.get("/customers/{customer_id}", response_model=CustomerResponse)
def api_get_customer(
    customer_id: int,
    conn: sqlite3.Connection = Depends(get_db),
) -> CustomerResponse:
    """Get a single customer by ID."""
    return CustomerResponse.from_domain(get_customer(conn, customer_id))


@router.get("/customers/{customer_id}/balance", response_model=CustomerBalanceResponse)
def api_get_customer_balance(
    customer_id: int,
    conn: sqlite3.Connection = Depends(get_db),
) -> CustomerBalanceResponse:
    """Get a customer's udhaar balance computed from the ledger."""
    balance = get_customer_balance(conn, customer_id)
    return CustomerBalanceResponse(customer_id=customer_id, balance=balance)


@router.post(
    "/proposals",
    response_model=ProposalResponse,
    status_code=status.HTTP_201_CREATED,
)
def api_create_proposal(
    payload: ProposalCreateRequest,
    conn: sqlite3.Connection = Depends(get_db),
    store: ProposalStore = Depends(get_proposal_store),
) -> ProposalResponse:
    """Create an uncommitted transaction proposal with catalogue-priced preview."""
    sale_lines: list[LineItemInput] = []
    purchase_lines: list[PurchaseLineInput] = []

    if payload.type == "stock_purchase":
        purchase_lines = [
            PurchaseLineInput(
                item_id=line.item_id,
                quantity=line.quantity,
                unit_cost=0,
            )
            for line in payload.lines
        ]
    else:
        for line in payload.lines:
            if line.unit is not None:
                catalogue_item = get_item(conn, line.item_id)
                if line.unit.strip().lower() != catalogue_item.unit.lower():
                    raise ValidationError(
                        f"Unit {line.unit!r} does not match catalogue unit "
                        f"{catalogue_item.unit!r} for {catalogue_item.name!r}."
                    )
            sale_lines.append(
                LineItemInput(item_id=line.item_id, quantity=line.quantity)
            )

    proposal = create_proposal(
        conn,
        store,
        tx_type=payload.type,
        customer_id=payload.customer_id,
        pending_customer_name=payload.new_customer_name,
        pending_customer_phone=payload.new_customer_phone,
        sale_lines=sale_lines,
        purchase_lines=purchase_lines,
        amount=payload.amount,
        source_text=payload.source_text,
    )
    return ProposalResponse.from_domain(proposal)


@router.post("/proposals/{proposal_id}/confirm", response_model=CommitResponse)
def api_confirm_proposal(
    proposal_id: str,
    conn: sqlite3.Connection = Depends(get_db),
    store: ProposalStore = Depends(get_proposal_store),
) -> CommitResponse:
    """Confirm and commit a pending proposal to the ledger."""
    result = confirm_proposal(conn, store, proposal_id)
    return CommitResponse.from_domain(result)


@router.post("/proposals/{proposal_id}/cancel", response_model=ProposalResponse)
def api_cancel_proposal(
    proposal_id: str,
    store: ProposalStore = Depends(get_proposal_store),
) -> ProposalResponse:
    """Discard a pending proposal without touching the ledger."""
    proposal = cancel_proposal(store, proposal_id)
    return ProposalResponse.from_domain(proposal)


@router.get("/summary/daily", response_model=DailySummaryResponse)
def api_daily_summary(
    date: str | None = Query(
        default=None,
        description="PKT date in YYYY-MM-DD format (defaults to today in UTC+5)",
    ),
    conn: sqlite3.Connection = Depends(get_db),
) -> DailySummaryResponse:
    """Get daily summary totals in Pakistan Standard Time (UTC+5)."""
    return DailySummaryResponse.from_domain(get_daily_summary(conn, target_date=date))


@router.post("/undo", response_model=UndoResponse)
def api_undo_last(
    conn: sqlite3.Connection = Depends(get_db),
) -> UndoResponse:
    """Insert a reversal entry for the most recent non-reversed transaction."""
    return UndoResponse.from_domain(undo_last_transaction(conn))


@router.post(
    "/undo/preview",
    response_model=UndoPreviewResponse,
    status_code=status.HTTP_201_CREATED,
)
def api_undo_preview(
    payload: UndoPreviewRequest | None = None,
    undo_store: UndoProposalStore = Depends(get_undo_store),
) -> UndoPreviewResponse:
    """Stage an uncommitted undo proposal without modifying the ledger."""
    source_text = payload.source_text if payload is not None else "undo"
    proposal = undo_store.create(source_text=source_text)
    return UndoPreviewResponse.from_domain(proposal)


@router.post("/undo/{proposal_id}/confirm", response_model=UndoResponse)
def api_undo_confirm(
    proposal_id: str,
    conn: sqlite3.Connection = Depends(get_db),
    undo_store: UndoProposalStore = Depends(get_undo_store),
) -> UndoResponse:
    """Confirm a pending undo proposal and insert an append-only reversal."""
    result = confirm_undo_proposal(conn, undo_store, proposal_id)
    return UndoResponse.from_domain(result)


@router.post("/undo/{proposal_id}/cancel", response_model=UndoPreviewResponse)
def api_undo_cancel(
    proposal_id: str,
    undo_store: UndoProposalStore = Depends(get_undo_store),
) -> UndoPreviewResponse:
    """Cancel a pending undo proposal without modifying the ledger."""
    cancelled = cancel_undo_proposal(undo_store, proposal_id)
    return UndoPreviewResponse.from_domain(cancelled)


@router.post("/transcribe", response_model=TranscribeResponse)
def api_transcribe(
    request: Request,
    file: UploadFile = File(...),
    conn: sqlite3.Connection = Depends(get_db),
) -> TranscribeResponse:
    """Transcribe uploaded multipart audio using bva.asr directly."""
    audio_bytes = file.file.read()
    if not audio_bytes:
        return TranscribeResponse(ok=False, error="Audio recording is empty.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        return TranscribeResponse(
            ok=False,
            error=f"Audio exceeds maximum allowed size ({MAX_AUDIO_BYTES} bytes).",
        )

    transcriber = getattr(request.app.state, "transcriber", None)
    try:
        if transcriber is None:
            transcriber = GroqWhisperTranscriber()
        glossary = build_shop_glossary(conn)
        transcript = transcriber.transcribe(
            audio_bytes,
            filename=file.filename or "audio.webm",
            prompt=glossary,
        )
    except ASRError as exc:
        return TranscribeResponse(ok=False, error=str(exc))
    except Exception as exc:  # noqa: BLE001
        return TranscribeResponse(ok=False, error=f"Transcription failed: {exc}")
    return TranscribeResponse(ok=True, transcript=transcript)


@router.get("/export/customer/{customer_id}.csv")
def api_export_customer_csv(
    customer_id: int,
    conn: sqlite3.Connection = Depends(get_db),
) -> Response:
    """Export a customer's udhaar statement as a CSV download."""
    csv_body = get_customer_statement_csv(conn, customer_id)
    return Response(
        content=csv_body,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="customer_{customer_id}.csv"'
        },
    )
