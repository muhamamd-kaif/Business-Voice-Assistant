"""Typed data structures for the BVA service layer."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Union

QuantityInput = Union[int, float, Decimal, str]


@dataclass(frozen=True, slots=True)
class LineItemInput:
    """Item and quantity requested for a sale transaction."""

    item_id: int
    quantity: QuantityInput


@dataclass(frozen=True, slots=True)
class PurchaseLineInput:
    """Item, quantity, and optional integer unit cost for a stock purchase."""

    item_id: int
    quantity: QuantityInput
    unit_cost: int = 0


@dataclass(frozen=True, slots=True)
class Item:
    """Catalogue item record."""

    id: int
    name: str
    aliases: list[str]
    unit: str
    price: int
    stock: Decimal
    reorder_level: Decimal
    is_active: bool = True


@dataclass(frozen=True, slots=True)
class Customer:
    """Customer record."""

    id: int
    name: str
    aliases: list[str]
    phone: str | None


@dataclass(frozen=True, slots=True)
class TransactionLine:
    """Line item belonging to a committed transaction."""

    id: int
    transaction_id: int
    item_id: int
    quantity: Decimal
    unit_price: int
    line_total: int


@dataclass(frozen=True, slots=True)
class Transaction:
    """Committed append-only ledger transaction."""

    id: int
    timestamp: str
    type: str
    customer_id: int | None
    total_amount: int
    reverses_id: int | None
    source_text: str
    confirmed_at: str
    lines: tuple[TransactionLine, ...]


@dataclass(frozen=True, slots=True)
class StockWarning:
    """Low-stock alert produced when item stock falls below reorder_level."""

    item_id: int
    item_name: str
    stock: Decimal
    reorder_level: Decimal


@dataclass(frozen=True, slots=True)
class TransactionResult:
    """Result returned by ledger write operations."""

    transaction: Transaction
    low_stock_warnings: tuple[StockWarning, ...] = ()


@dataclass(frozen=True, slots=True)
class DailySummary:
    """Daily financial summary computed in Pakistan Standard Time (UTC+5)."""

    date: str
    total_sales: int
    cash_sales: int
    credit_given: int
    payments_received: int
    transaction_count: int


@dataclass(frozen=True, slots=True)
class ProposalLine:
    """Preview line item inside a pending transaction proposal."""

    item_id: int
    item_name: str
    unit: str
    quantity: Decimal
    unit_price: int
    line_total: int


@dataclass(frozen=True, slots=True)
class Proposal:
    """Uncommitted transaction proposal awaiting explicit user confirmation."""

    proposal_id: str
    type: str
    customer_id: int | None
    customer_name: str | None
    lines: tuple[ProposalLine, ...]
    total_amount: int
    source_text: str
    status: str
    created_at: str
    expires_at: str
    transaction_id: int | None = None
    pending_customer_name: str | None = None
    pending_customer_phone: str | None = None


@dataclass(frozen=True, slots=True)
class ConfirmProposalResult:
    """Result returned after confirming a proposal and committing to the ledger."""

    proposal: Proposal
    transaction_result: TransactionResult
