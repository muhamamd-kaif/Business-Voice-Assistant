"""MCP tool implementations over the Phase 2 service layer (zero raw SQL)."""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from bva.nlp.resolver import resolve_customer, resolve_item
from bva.services import (
    LineItemInput,
    NotFoundError,
    Proposal,
    ProposalExpiredError,
    ProposalStateError,
    ProposalStore,
    PurchaseLineInput,
    TransactionResult,
    ValidationError,
    create_proposal,
    get_customer,
    get_customer_balance,
    get_daily_summary as service_get_daily_summary,
    get_item,
    get_item_stock,
    undo_last_transaction,
)

UTC = timezone.utc
DEFAULT_UNDO_TTL_SECONDS = 300


@dataclass(frozen=True, slots=True)
class UndoProposal:
    """Separate uncommitted proposal structure for undo_last."""

    proposal_id: str
    action: Literal["undo_last"]
    source_text: str
    status: Literal["pending", "confirmed", "cancelled", "expired"]
    created_at: str
    expires_at: str
    transaction_id: int | None = None


class UndoProposalStore:
    """In-memory store for pending undo proposals."""

    def __init__(self, ttl_seconds: int = DEFAULT_UNDO_TTL_SECONDS) -> None:
        self._ttl_seconds = ttl_seconds
        self._proposals: dict[str, UndoProposal] = {}

    def create(self, *, source_text: str = "undo") -> UndoProposal:
        now = datetime.now(UTC)
        proposal = UndoProposal(
            proposal_id=uuid.uuid4().hex[:12],
            action="undo_last",
            source_text=source_text,
            status="pending",
            created_at=now.isoformat(),
            expires_at=(now + timedelta(seconds=self._ttl_seconds)).isoformat(),
        )
        self._proposals[proposal.proposal_id] = proposal
        return proposal

    def get(self, proposal_id: str) -> UndoProposal:
        proposal = self._proposals.get(proposal_id)
        if proposal is None:
            raise NotFoundError(f"Undo proposal {proposal_id!r} not found.")
        return proposal

    def put(self, proposal: UndoProposal) -> None:
        self._proposals[proposal.proposal_id] = proposal


# Shared in-process stores (reused by MCP server, agent, and Streamlit UI).
SHARED_PROPOSAL_STORE = ProposalStore()
SHARED_UNDO_STORE = UndoProposalStore()


def _proposal_to_dict(proposal: Proposal) -> dict[str, Any]:
    return {
        "proposal_id": proposal.proposal_id,
        "status": proposal.status,
        "requires_confirmation": True,
        "type": proposal.type,
        "customer_id": proposal.customer_id,
        "customer_name": proposal.customer_name,
        "total_amount": proposal.total_amount,
        "lines": [
            {
                "item_id": line.item_id,
                "item_name": line.item_name,
                "unit": line.unit,
                "quantity": str(line.quantity),
                "unit_price": line.unit_price,
                "line_total": line.line_total,
            }
            for line in proposal.lines
        ],
        "source_text": proposal.source_text,
        "created_at": proposal.created_at,
        "expires_at": proposal.expires_at,
    }


def _undo_proposal_to_dict(proposal: UndoProposal) -> dict[str, Any]:
    return {
        "proposal_id": proposal.proposal_id,
        "action": proposal.action,
        "status": proposal.status,
        "requires_confirmation": True,
        "source_text": proposal.source_text,
        "created_at": proposal.created_at,
        "expires_at": proposal.expires_at,
        "transaction_id": proposal.transaction_id,
    }


def _parse_decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, bool):
        raise ValidationError(f"{field} cannot be a boolean.")
    try:
        dec = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValidationError(f"Invalid {field}: {value!r}") from exc
    if not dec.is_finite() or dec <= 0:
        raise ValidationError(f"{field} must be positive.")
    return dec


def _coerce_sale_lines(lines: list[dict[str, Any] | LineItemInput]) -> list[LineItemInput]:
    out: list[LineItemInput] = []
    for entry in lines:
        if isinstance(entry, LineItemInput):
            out.append(entry)
        else:
            out.append(
                LineItemInput(
                    item_id=int(entry["item_id"]),
                    quantity=_parse_decimal(entry["quantity"], "quantity"),
                )
            )
    return out


def _coerce_purchase_lines(
    lines: list[dict[str, Any] | PurchaseLineInput],
) -> list[PurchaseLineInput]:
    out: list[PurchaseLineInput] = []
    for entry in lines:
        if isinstance(entry, PurchaseLineInput):
            out.append(entry)
        else:
            unit_cost = entry.get("unit_cost", 0)
            if isinstance(unit_cost, bool) or isinstance(unit_cost, float) or not isinstance(unit_cost, int):
                raise ValidationError("unit_cost must be an integer.")
            out.append(
                PurchaseLineInput(
                    item_id=int(entry["item_id"]),
                    quantity=_parse_decimal(entry["quantity"], "quantity"),
                    unit_cost=unit_cost,
                )
            )
    return out


# ---------------------------------------------------------------------------
# Write tools (never commit; always create a pending proposal)
# ---------------------------------------------------------------------------


def record_credit_sale(
    conn: sqlite3.Connection,
    store: ProposalStore = SHARED_PROPOSAL_STORE,
    *,
    customer_id: int,
    lines: list[dict[str, Any] | LineItemInput],
    source_text: str = "",
) -> dict[str, Any]:
    """Create a pending credit_sale proposal without writing to the ledger."""
    proposal = create_proposal(
        conn,
        store,
        tx_type="credit_sale",
        customer_id=customer_id,
        sale_lines=_coerce_sale_lines(lines),
        source_text=source_text,
    )
    return _proposal_to_dict(proposal)


def record_cash_sale(
    conn: sqlite3.Connection,
    store: ProposalStore = SHARED_PROPOSAL_STORE,
    *,
    lines: list[dict[str, Any] | LineItemInput],
    customer_id: int | None = None,
    source_text: str = "",
) -> dict[str, Any]:
    """Create a pending cash_sale proposal without writing to the ledger."""
    proposal = create_proposal(
        conn,
        store,
        tx_type="cash_sale",
        customer_id=customer_id,
        sale_lines=_coerce_sale_lines(lines),
        source_text=source_text,
    )
    return _proposal_to_dict(proposal)


def record_payment(
    conn: sqlite3.Connection,
    store: ProposalStore = SHARED_PROPOSAL_STORE,
    *,
    customer_id: int,
    amount: int,
    source_text: str = "",
) -> dict[str, Any]:
    """Create a pending payment_received proposal without writing to the ledger."""
    if isinstance(amount, bool) or isinstance(amount, float) or not isinstance(amount, int):
        raise ValidationError("amount must be an integer.")
    proposal = create_proposal(
        conn,
        store,
        tx_type="payment_received",
        customer_id=customer_id,
        amount=amount,
        source_text=source_text,
    )
    return _proposal_to_dict(proposal)


def record_stock_purchase(
    conn: sqlite3.Connection,
    store: ProposalStore = SHARED_PROPOSAL_STORE,
    *,
    lines: list[dict[str, Any] | PurchaseLineInput],
    source_text: str = "",
) -> dict[str, Any]:
    """Create a pending stock_purchase proposal without writing to the ledger."""
    proposal = create_proposal(
        conn,
        store,
        tx_type="stock_purchase",
        purchase_lines=_coerce_purchase_lines(lines),
        source_text=source_text,
    )
    return _proposal_to_dict(proposal)


def undo_last(
    undo_store: UndoProposalStore = SHARED_UNDO_STORE,
    *,
    source_text: str = "undo",
) -> dict[str, Any]:
    """Create a pending UndoProposal without reversing any transaction."""
    proposal = undo_store.create(source_text=source_text)
    return _undo_proposal_to_dict(proposal)


def confirm_undo_proposal(
    conn: sqlite3.Connection,
    undo_store: UndoProposalStore,
    proposal_id: str,
) -> TransactionResult:
    """Explicitly confirm a pending UndoProposal and execute undo_last_transaction."""
    proposal = undo_store.get(proposal_id)
    if proposal.status != "pending":
        raise ProposalStateError(
            f"Undo proposal {proposal_id!r} is {proposal.status}, not pending."
        )
    if datetime.now(UTC) > datetime.fromisoformat(proposal.expires_at):
        undo_store.put(replace(proposal, status="expired"))
        raise ProposalExpiredError(f"Undo proposal {proposal_id!r} has expired.")

    result = undo_last_transaction(conn, source_text=proposal.source_text)
    undo_store.put(
        replace(
            proposal,
            status="confirmed",
            transaction_id=result.transaction.id,
        )
    )
    return result


def cancel_undo_proposal(
    undo_store: UndoProposalStore, proposal_id: str
) -> UndoProposal:
    """Cancel a pending UndoProposal without modifying the ledger."""
    proposal = undo_store.get(proposal_id)
    if proposal.status != "pending":
        raise ProposalStateError(
            f"Undo proposal {proposal_id!r} is {proposal.status}, not pending."
        )
    cancelled = replace(proposal, status="cancelled")
    undo_store.put(cancelled)
    return cancelled


# ---------------------------------------------------------------------------
# Read tools (return service results directly)
# ---------------------------------------------------------------------------


def get_balance(conn: sqlite3.Connection, *, customer_id: int) -> dict[str, Any]:
    """Return a customer's current udhaar balance."""
    customer = get_customer(conn, customer_id)
    balance = get_customer_balance(conn, customer_id)
    return {
        "customer_id": customer.id,
        "name": customer.name,
        "balance": balance,
    }


def get_stock(conn: sqlite3.Connection, *, item_id: int) -> dict[str, Any]:
    """Return an item's current stock, unit, and catalogue price."""
    item = get_item(conn, item_id)
    stock = get_item_stock(conn, item_id)
    return {
        "item_id": item.id,
        "name": item.name,
        "unit": item.unit,
        "price": item.price,
        "stock": str(stock),
        "reorder_level": str(item.reorder_level),
    }


def get_daily_summary(
    conn: sqlite3.Connection, *, target_date: str | None = None
) -> dict[str, Any]:
    """Return the daily financial summary in PKT (default today)."""
    summary = service_get_daily_summary(conn, target_date)
    return {
        "date": summary.date,
        "total_sales": summary.total_sales,
        "cash_sales": summary.cash_sales,
        "credit_given": summary.credit_given,
        "payments_received": summary.payments_received,
        "transaction_count": summary.transaction_count,
    }


def find_customer(conn: sqlite3.Connection, *, query: str) -> dict[str, Any]:
    """Resolve a customer name/alias via fuzzy matching."""
    res = resolve_customer(conn, query)
    return {
        "query": res.query,
        "status": res.status,
        "score": res.score,
        "match": (
            {"id": res.match.id, "name": res.match.name, "score": res.match.score}
            if res.match
            else None
        ),
        "candidates": [
            {"id": c.id, "name": c.name, "score": c.score} for c in res.candidates
        ],
    }


def find_item(conn: sqlite3.Connection, *, query: str) -> dict[str, Any]:
    """Resolve an item name/alias via fuzzy matching."""
    res = resolve_item(conn, query)
    return {
        "query": res.query,
        "status": res.status,
        "score": res.score,
        "match": (
            {"id": res.match.id, "name": res.match.name, "score": res.match.score}
            if res.match
            else None
        ),
        "candidates": [
            {"id": c.id, "name": c.name, "score": c.score} for c in res.candidates
        ],
    }


# ---------------------------------------------------------------------------
# OpenAI / Groq compatible JSON schemas for the 10 MCP tools
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "record_credit_sale",
            "description": "Propose a credit (udhaar) sale for a customer. Never commits directly.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "integer"},
                    "lines": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "item_id": {"type": "integer"},
                                "quantity": {"type": "number"},
                            },
                            "required": ["item_id", "quantity"],
                            "additionalProperties": False,
                        },
                    },
                    "source_text": {"type": "string"},
                },
                "required": ["customer_id", "lines"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_cash_sale",
            "description": "Propose a cash sale. Never commits directly.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lines": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "item_id": {"type": "integer"},
                                "quantity": {"type": "number"},
                            },
                            "required": ["item_id", "quantity"],
                            "additionalProperties": False,
                        },
                    },
                    "customer_id": {"type": ["integer", "null"]},
                    "source_text": {"type": "string"},
                },
                "required": ["lines"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_payment",
            "description": "Propose recording a customer payment in whole rupees. Never commits directly.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "integer"},
                    "amount": {"type": "integer"},
                    "source_text": {"type": "string"},
                },
                "required": ["customer_id", "amount"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_stock_purchase",
            "description": "Propose a stock purchase to add inventory. Never commits directly.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lines": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "item_id": {"type": "integer"},
                                "quantity": {"type": "number"},
                                "unit_cost": {"type": "integer"},
                            },
                            "required": ["item_id", "quantity"],
                            "additionalProperties": False,
                        },
                    },
                    "source_text": {"type": "string"},
                },
                "required": ["lines"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "undo_last",
            "description": "Propose undoing the last non-reversed transaction. Requires explicit confirmation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "source_text": {"type": "string"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_balance",
            "description": "Get a customer's current udhaar balance.",
            "parameters": {
                "type": "object",
                "properties": {"customer_id": {"type": "integer"}},
                "required": ["customer_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock",
            "description": "Get an item's current stock and catalogue price.",
            "parameters": {
                "type": "object",
                "properties": {"item_id": {"type": "integer"}},
                "required": ["item_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_daily_summary",
            "description": "Get daily sales, cash, credit, and payments summary.",
            "parameters": {
                "type": "object",
                "properties": {"target_date": {"type": ["string", "null"]}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_customer",
            "description": "Fuzzy-search for a customer by name or alias.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_item",
            "description": "Fuzzy-search for a catalogue item by name or alias.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]
