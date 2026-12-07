"""Thin FastAPI route handlers delegating business logic to bva.services."""

from __future__ import annotations

import sqlite3

from fastapi import APIRouter, Depends, Query, Response, status

from bva.api.dependencies import get_db, get_proposal_store
from bva.api.schemas import (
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
    UndoResponse,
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
    get_customer,
    get_customer_balance,
    get_customer_statement_csv,
    get_daily_summary,
    get_item,
    get_item_stock,
    list_customers,
    list_items,
    undo_last_transaction,
)

router = APIRouter()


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
                unit_cost=0 if line.unit_cost is None else line.unit_cost,
            )
            for line in payload.lines
        ]
    else:
        for line in payload.lines:
            if line.unit_cost is not None:
                raise ValidationError(
                    "Sale proposals must use catalogue prices and cannot specify unit_cost."
                )
            sale_lines.append(
                LineItemInput(item_id=line.item_id, quantity=line.quantity)
            )

    proposal = create_proposal(
        conn,
        store,
        tx_type=payload.type,
        customer_id=payload.customer_id,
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
