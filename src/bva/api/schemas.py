"""Pydantic request and response schemas for the BVA FastAPI layer."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)

from bva.mcp_server.tools import UndoProposal

from bva.services.types import (
    ConfirmProposalResult,
    Customer,
    DailySummary,
    Item,
    Proposal,
    ProposalLine,
    StockWarning,
    Transaction,
    TransactionLine,
    TransactionResult,
)


def _reject_bool_quantity(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("Quantity/stock value must not be a boolean.")
    return value


class ItemCreateRequest(BaseModel):
    """Payload to add a new item to the catalogue."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    unit: str = Field(min_length=1)
    price: StrictInt = Field(ge=0)
    stock: Decimal | StrictInt | str = 0
    reorder_level: Decimal | StrictInt | str = 0
    aliases: list[str] = Field(default_factory=list)

    @field_validator("stock", "reorder_level", mode="before")
    @classmethod
    def _validate_numeric(cls, v: object) -> object:
        return _reject_bool_quantity(v)


class ItemResponse(BaseModel):
    """Serialized catalogue item."""

    model_config = ConfigDict(extra="forbid")

    id: StrictInt
    name: str
    aliases: list[str]
    unit: str
    price: StrictInt
    stock: Decimal
    reorder_level: Decimal
    is_active: bool = True

    @classmethod
    def from_domain(cls, item: Item) -> ItemResponse:
        return cls(
            id=item.id,
            name=item.name,
            aliases=item.aliases,
            unit=item.unit,
            price=item.price,
            stock=item.stock,
            reorder_level=item.reorder_level,
            is_active=item.is_active,
        )


class StockUpdateRequest(BaseModel):
    """Payload to update an item's stock quantity."""

    model_config = ConfigDict(extra="forbid")

    stock: Decimal

    @field_validator("stock", mode="before")
    @classmethod
    def _reject_bool_stock(cls, v: object) -> object:
        return _reject_bool_quantity(v)


class ArchiveItemResponse(BaseModel):
    """Response for POST /items/{item_id}/archive."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["deleted", "archived"]
    item: ItemResponse


class ItemStockResponse(BaseModel):
    """Current stock level for a single item."""

    item_id: StrictInt
    stock: Decimal


class CustomerCreateRequest(BaseModel):
    """Payload to add a new customer."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    phone: str | None = None


class CustomerResponse(BaseModel):
    """Serialized customer."""

    id: StrictInt
    name: str
    aliases: list[str]
    phone: str | None

    @classmethod
    def from_domain(cls, customer: Customer) -> CustomerResponse:
        return cls(
            id=customer.id,
            name=customer.name,
            aliases=customer.aliases,
            phone=customer.phone,
        )


class CustomerBalanceResponse(BaseModel):
    """Ledger-computed customer udhaar balance."""

    customer_id: StrictInt
    balance: StrictInt


class ProposalLineRequest(BaseModel):
    """Single item line in a proposal creation request."""

    model_config = ConfigDict(extra="forbid")

    item_id: StrictInt = Field(gt=0)
    quantity: Decimal | StrictInt | str
    unit: str | None = None

    @field_validator("quantity", mode="before")
    @classmethod
    def _validate_quantity(cls, v: object) -> object:
        return _reject_bool_quantity(v)


class ProposalCreateRequest(BaseModel):
    """Structured transaction request creating an uncommitted proposal."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["credit_sale", "cash_sale", "payment_received", "stock_purchase"]
    customer_id: StrictInt | None = Field(default=None, gt=0)
    new_customer_name: str | None = None
    new_customer_phone: str | None = None
    lines: list[ProposalLineRequest] = Field(default_factory=list)
    amount: StrictInt | None = Field(default=None, gt=0)
    source_text: str = ""

    @model_validator(mode="after")
    def _validate_customer_target(self) -> ProposalCreateRequest:
        has_name = bool(self.new_customer_name and self.new_customer_name.strip())
        if self.customer_id is not None and has_name:
            raise ValueError(
                "Specify at most one of customer_id or new_customer_name, not both."
            )
        if self.type == "credit_sale" and self.customer_id is None and not has_name:
            raise ValueError(
                "credit_sale requires either customer_id or new_customer_name."
            )
        return self


class ProposalLineResponse(BaseModel):
    """Catalogue-priced line preview in a proposal."""

    model_config = ConfigDict(extra="forbid")

    item_id: StrictInt
    item_name: str
    unit: str
    quantity: Decimal
    unit_price: StrictInt
    line_total: StrictInt

    @classmethod
    def from_domain(cls, line: ProposalLine) -> ProposalLineResponse:
        return cls(
            item_id=line.item_id,
            item_name=line.item_name,
            unit=line.unit,
            quantity=line.quantity,
            unit_price=line.unit_price,
            line_total=line.line_total,
        )


class ProposalResponse(BaseModel):
    """Serialized proposal preview and lifecycle state."""

    model_config = ConfigDict(extra="forbid")

    proposal_id: str
    type: str
    customer_id: StrictInt | None
    customer_name: str | None
    pending_customer_name: str | None = None
    pending_customer_phone: str | None = None
    lines: list[ProposalLineResponse]
    total_amount: StrictInt
    source_text: str
    status: Literal["pending", "confirmed", "cancelled", "expired"]
    created_at: str
    expires_at: str
    transaction_id: StrictInt | None = None

    @classmethod
    def from_domain(cls, proposal: Proposal) -> ProposalResponse:
        return cls(
            proposal_id=proposal.proposal_id,
            type=proposal.type,
            customer_id=proposal.customer_id,
            customer_name=proposal.customer_name,
            pending_customer_name=proposal.pending_customer_name,
            pending_customer_phone=proposal.pending_customer_phone,
            lines=[ProposalLineResponse.from_domain(line) for line in proposal.lines],
            total_amount=proposal.total_amount,
            source_text=proposal.source_text,
            status=proposal.status,  # type: ignore[arg-type]
            created_at=proposal.created_at,
            expires_at=proposal.expires_at,
            transaction_id=proposal.transaction_id,
        )


class TransactionLineResponse(BaseModel):
    """Committed transaction line."""

    id: StrictInt
    transaction_id: StrictInt
    item_id: StrictInt
    quantity: Decimal
    unit_price: StrictInt
    line_total: StrictInt

    @classmethod
    def from_domain(cls, line: TransactionLine) -> TransactionLineResponse:
        return cls(
            id=line.id,
            transaction_id=line.transaction_id,
            item_id=line.item_id,
            quantity=line.quantity,
            unit_price=line.unit_price,
            line_total=line.line_total,
        )


class TransactionResponse(BaseModel):
    """Committed ledger transaction."""

    id: StrictInt
    timestamp: str
    type: str
    customer_id: StrictInt | None
    total_amount: StrictInt
    reverses_id: StrictInt | None
    source_text: str
    confirmed_at: str
    lines: list[TransactionLineResponse]

    @classmethod
    def from_domain(cls, tx: Transaction) -> TransactionResponse:
        return cls(
            id=tx.id,
            timestamp=tx.timestamp,
            type=tx.type,
            customer_id=tx.customer_id,
            total_amount=tx.total_amount,
            reverses_id=tx.reverses_id,
            source_text=tx.source_text,
            confirmed_at=tx.confirmed_at,
            lines=[TransactionLineResponse.from_domain(line) for line in tx.lines],
        )


class StockWarningResponse(BaseModel):
    """Low-stock warning emitted after a sale commit."""

    item_id: StrictInt
    item_name: str
    stock: Decimal
    reorder_level: Decimal

    @classmethod
    def from_domain(cls, warning: StockWarning) -> StockWarningResponse:
        return cls(
            item_id=warning.item_id,
            item_name=warning.item_name,
            stock=warning.stock,
            reorder_level=warning.reorder_level,
        )


class CommitResponse(BaseModel):
    """Response for proposal confirmation."""

    proposal: ProposalResponse
    transaction: TransactionResponse
    low_stock_warnings: list[StockWarningResponse]

    @classmethod
    def from_domain(cls, result: ConfirmProposalResult) -> CommitResponse:
        return cls(
            proposal=ProposalResponse.from_domain(result.proposal),
            transaction=TransactionResponse.from_domain(
                result.transaction_result.transaction
            ),
            low_stock_warnings=[
                StockWarningResponse.from_domain(w)
                for w in result.transaction_result.low_stock_warnings
            ],
        )


class UndoResponse(BaseModel):
    """Response for POST /undo."""

    transaction: TransactionResponse

    @classmethod
    def from_domain(cls, result: TransactionResult) -> UndoResponse:
        return cls(transaction=TransactionResponse.from_domain(result.transaction))


class DailySummaryResponse(BaseModel):
    """Response for GET /summary/daily."""

    date: date
    total_sales: StrictInt
    cash_sales: StrictInt
    credit_given: StrictInt
    payments_received: StrictInt
    transaction_count: StrictInt

    @classmethod
    def from_domain(cls, summary: DailySummary) -> DailySummaryResponse:
        return cls(
            date=date.fromisoformat(summary.date),
            total_sales=summary.total_sales,
            cash_sales=summary.cash_sales,
            credit_given=summary.credit_given,
            payments_received=summary.payments_received,
            transaction_count=summary.transaction_count,
        )


class SnapshotResponse(BaseModel):
    """Read-only full state snapshot for split-architecture clients."""

    model_config = ConfigDict(extra="forbid")

    items: list[ItemResponse]
    customers: list[CustomerResponse]
    transactions: list[TransactionResponse]


class UndoPreviewRequest(BaseModel):
    """Request to stage an uncommitted undo proposal."""

    model_config = ConfigDict(extra="forbid")

    source_text: str = "undo"


class UndoPreviewResponse(BaseModel):
    """Serialized undo proposal preview and lifecycle state."""

    model_config = ConfigDict(extra="forbid")

    proposal_id: str
    status: Literal["pending", "confirmed", "cancelled", "expired"]
    source_text: str
    created_at: str
    expires_at: str
    transaction_id: StrictInt | None = None

    @classmethod
    def from_domain(cls, proposal: UndoProposal) -> UndoPreviewResponse:
        return cls(
            proposal_id=proposal.proposal_id,
            status=proposal.status,  # type: ignore[arg-type]
            source_text=proposal.source_text,
            created_at=proposal.created_at,
            expires_at=proposal.expires_at,
            transaction_id=proposal.transaction_id,
        )


class TranscribeResponse(BaseModel):
    """Response for POST /transcribe."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    transcript: str = ""
    error: str | None = None
