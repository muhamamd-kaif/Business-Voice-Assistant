"""Uncommitted transaction proposals with expiry and confirm-time revalidation."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from bva.services._helpers import (
    compute_line_total,
    parse_decimal,
    require_int_money,
)
from bva.services.customers import add_customer, get_customer
from bva.services.exceptions import (
    NotFoundError,
    ProposalExpiredError,
    ProposalStaleError,
    ProposalStateError,
    ValidationError,
)
from bva.services.inventory import get_item
from bva.services.ledger import (
    _check_stock_availability,
    record_cash_sale,
    record_credit_sale,
    record_payment,
    record_stock_purchase,
)
from bva.services.types import (
    ConfirmProposalResult,
    Item,
    LineItemInput,
    Proposal,
    ProposalLine,
    PurchaseLineInput,
)

PROPOSAL_TYPES = frozenset(
    {"credit_sale", "cash_sale", "payment_received", "stock_purchase"}
)


def _default_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class _StoredProposal:
    proposal: Proposal
    sale_lines: tuple[LineItemInput, ...]
    purchase_lines: tuple[PurchaseLineInput, ...]
    payment_amount: int | None
    expires_at_dt: datetime


class ProposalStore:
    """Thread-safe in-memory store for uncommitted transaction proposals."""

    def __init__(
        self,
        *,
        ttl_seconds: int = 300,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int) or ttl_seconds <= 0:
            raise ValidationError("ttl_seconds must be a positive integer.")
        self._ttl_seconds = ttl_seconds
        self._now_fn = now_fn or _default_now
        self._lock = threading.RLock()
        self._entries: dict[str, _StoredProposal] = {}

    @property
    def lock(self) -> threading.RLock:
        """Re-entrant lock protecting proposal state transitions."""
        return self._lock

    @property
    def ttl_seconds(self) -> int:
        """Configured proposal lifetime in seconds."""
        return self._ttl_seconds

    def now(self) -> datetime:
        """Return the current UTC datetime from the configured clock."""
        current = self._now_fn()
        if current.tzinfo is None:
            return current.replace(tzinfo=timezone.utc)
        return current.astimezone(timezone.utc)

    def put(self, entry: _StoredProposal) -> None:
        with self._lock:
            self._entries[entry.proposal.proposal_id] = entry

    def get(self, proposal_id: str) -> _StoredProposal:
        with self._lock:
            entry = self._entries.get(proposal_id)
            if entry is None:
                raise NotFoundError(f"Proposal {proposal_id!r} not found.")
            return entry


def _build_sale_preview(
    conn: sqlite3.Connection,
    lines: Sequence[LineItemInput],
) -> tuple[tuple[ProposalLine, ...], int]:
    if not lines:
        raise ValidationError("Sale proposal must contain at least one line item.")

    items_by_id: dict[int, Item] = {}
    requested_by_item: dict[int, Decimal] = defaultdict(Decimal)
    preview_lines: list[ProposalLine] = []

    for line in lines:
        qty = parse_decimal(line.quantity, "quantity", allow_zero=False)
        item = items_by_id.get(line.item_id)
        if item is None:
            item = get_item(conn, line.item_id)
            items_by_id[line.item_id] = item
        requested_by_item[line.item_id] += qty
        line_total = compute_line_total(qty, item.price)
        preview_lines.append(
            ProposalLine(
                item_id=item.id,
                item_name=item.name,
                unit=item.unit,
                quantity=qty,
                unit_price=item.price,
                line_total=line_total,
            )
        )

    for item_id, total_qty in requested_by_item.items():
        _check_stock_availability(items_by_id[item_id], total_qty)

    total_amount = sum(line.line_total for line in preview_lines)
    return tuple(preview_lines), total_amount


def _build_purchase_preview(
    conn: sqlite3.Connection,
    lines: Sequence[PurchaseLineInput],
) -> tuple[tuple[ProposalLine, ...], int]:
    if not lines:
        raise ValidationError(
            "Stock purchase proposal must contain at least one line item."
        )

    items_by_id: dict[int, Item] = {}
    preview_lines: list[ProposalLine] = []

    for line in lines:
        qty = parse_decimal(line.quantity, "quantity", allow_zero=False)
        unit_cost = require_int_money(line.unit_cost, "unit_cost", allow_zero=True)
        item = items_by_id.get(line.item_id)
        if item is None:
            item = get_item(conn, line.item_id)
            items_by_id[line.item_id] = item
        line_total = compute_line_total(qty, unit_cost)
        preview_lines.append(
            ProposalLine(
                item_id=item.id,
                item_name=item.name,
                unit=item.unit,
                quantity=qty,
                unit_price=unit_cost,
                line_total=line_total,
            )
        )

    total_amount = sum(line.line_total for line in preview_lines)
    return tuple(preview_lines), total_amount


def _compute_preview(
    conn: sqlite3.Connection,
    *,
    tx_type: str,
    customer_id: int | None,
    pending_customer_name: str | None = None,
    sale_lines: Sequence[LineItemInput],
    purchase_lines: Sequence[PurchaseLineInput],
    amount: int | None,
) -> tuple[str | None, tuple[ProposalLine, ...], int]:
    if tx_type not in PROPOSAL_TYPES:
        raise ValidationError(f"Unsupported proposal type: {tx_type!r}.")

    customer_name: str | None = None
    if tx_type == "credit_sale":
        if customer_id is not None:
            customer_name = get_customer(conn, customer_id).name
        elif pending_customer_name and pending_customer_name.strip():
            customer_name = pending_customer_name.strip()
        else:
            raise ValidationError("credit_sale proposal requires customer_id.")
        if purchase_lines or amount is not None:
            raise ValidationError("credit_sale accepts sale lines only.")
        preview_lines, total_amount = _build_sale_preview(conn, sale_lines)
        return customer_name, preview_lines, total_amount

    if tx_type == "cash_sale":
        if customer_id is not None:
            customer_name = get_customer(conn, customer_id).name
        if purchase_lines or amount is not None:
            raise ValidationError("cash_sale accepts sale lines only.")
        preview_lines, total_amount = _build_sale_preview(conn, sale_lines)
        return customer_name, preview_lines, total_amount

    if tx_type == "payment_received":
        if customer_id is None:
            raise ValidationError("payment_received proposal requires customer_id.")
        customer_name = get_customer(conn, customer_id).name
        if sale_lines or purchase_lines:
            raise ValidationError("payment_received proposal must not include item lines.")
        valid_amount = require_int_money(amount, "amount", allow_zero=False)
        return customer_name, (), valid_amount

    # stock_purchase
    if customer_id is not None:
        raise ValidationError("stock_purchase proposal must not specify customer_id.")
    if amount is not None or sale_lines:
        raise ValidationError("stock_purchase accepts purchase lines only.")
    preview_lines, total_amount = _build_purchase_preview(conn, purchase_lines)
    return None, preview_lines, total_amount


def create_proposal(
    conn: sqlite3.Connection,
    store: ProposalStore,
    *,
    tx_type: str,
    customer_id: int | None = None,
    pending_customer_name: str | None = None,
    pending_customer_phone: str | None = None,
    sale_lines: Sequence[LineItemInput] = (),
    purchase_lines: Sequence[PurchaseLineInput] = (),
    amount: int | None = None,
    source_text: str = "",
) -> Proposal:
    """Validate inputs, price items from the catalogue, and store a pending proposal."""
    sale_tuple = tuple(sale_lines)
    purchase_tuple = tuple(purchase_lines)
    clean_pending_name = (
        pending_customer_name.strip()
        if isinstance(pending_customer_name, str) and pending_customer_name.strip()
        else None
    )
    clean_pending_phone = (
        pending_customer_phone.strip()
        if isinstance(pending_customer_phone, str) and pending_customer_phone.strip()
        else None
    )
    if clean_pending_name is not None and customer_id is not None:
        raise ValidationError(
            "Cannot specify both customer_id and pending_customer_name."
        )
    customer_name, preview_lines, total_amount = _compute_preview(
        conn,
        tx_type=tx_type,
        customer_id=customer_id,
        pending_customer_name=clean_pending_name,
        sale_lines=sale_tuple,
        purchase_lines=purchase_tuple,
        amount=amount,
    )

    now = store.now()
    expires_at_dt = now + timedelta(seconds=store.ttl_seconds)
    proposal = Proposal(
        proposal_id=uuid.uuid4().hex,
        type=tx_type,
        customer_id=customer_id,
        customer_name=customer_name,
        lines=preview_lines,
        total_amount=total_amount,
        source_text=source_text,
        status="pending",
        created_at=now.isoformat(),
        expires_at=expires_at_dt.isoformat(),
        transaction_id=None,
        pending_customer_name=clean_pending_name,
        pending_customer_phone=clean_pending_phone,
    )
    store.put(
        _StoredProposal(
            proposal=proposal,
            sale_lines=sale_tuple,
            purchase_lines=purchase_tuple,
            payment_amount=amount,
            expires_at_dt=expires_at_dt,
        )
    )
    return proposal


def get_proposal(store: ProposalStore, proposal_id: str) -> Proposal:
    """Return a proposal by ID, updating status to 'expired' if past its TTL."""
    with store.lock:
        entry = store.get(proposal_id)
        proposal = entry.proposal
        if proposal.status == "pending" and store.now() >= entry.expires_at_dt:
            proposal = replace(proposal, status="expired")
            store.put(replace(entry, proposal=proposal))
        return proposal


def confirm_proposal(
    conn: sqlite3.Connection,
    store: ProposalStore,
    proposal_id: str,
) -> ConfirmProposalResult:
    """Revalidate catalogue prices/stock and commit a pending proposal once."""
    with store.lock:
        entry = store.get(proposal_id)
        proposal = entry.proposal

        if proposal.status != "pending":
            raise ProposalStateError(
                f"Proposal {proposal_id!r} cannot be confirmed (status: {proposal.status})."
            )

        now = store.now()
        if now >= entry.expires_at_dt:
            expired = replace(proposal, status="expired")
            store.put(replace(entry, proposal=expired))
            raise ProposalExpiredError(
                f"Proposal {proposal_id!r} expired at {proposal.expires_at}."
            )

        customer_name, fresh_lines, fresh_total = _compute_preview(
            conn,
            tx_type=proposal.type,
            customer_id=proposal.customer_id,
            pending_customer_name=proposal.pending_customer_name,
            sale_lines=entry.sale_lines,
            purchase_lines=entry.purchase_lines,
            amount=entry.payment_amount,
        )

        if fresh_total != proposal.total_amount or fresh_lines != proposal.lines:
            fresh_proposal = replace(
                proposal,
                customer_name=customer_name,
                lines=fresh_lines,
                total_amount=fresh_total,
            )
            store.put(replace(entry, proposal=fresh_proposal))
            raise ProposalStaleError(
                f"Catalogue prices changed since proposal {proposal_id!r} was created; "
                "review the updated preview before confirming.",
                fresh_proposal=fresh_proposal,
            )

        confirmed_at = now.isoformat()
        resolved_customer_id = proposal.customer_id
        if proposal.type == "credit_sale":
            if resolved_customer_id is None:
                if not proposal.pending_customer_name:
                    raise ValidationError("credit_sale proposal requires customer_id.")
                created_customer = add_customer(
                    conn,
                    name=proposal.pending_customer_name,
                    phone=proposal.pending_customer_phone,
                )
                resolved_customer_id = created_customer.id
            tx_result = record_credit_sale(
                conn,
                customer_id=resolved_customer_id,
                lines=entry.sale_lines,
                source_text=proposal.source_text,
                confirmed_at=confirmed_at,
            )
        elif proposal.type == "cash_sale":
            tx_result = record_cash_sale(
                conn,
                lines=entry.sale_lines,
                customer_id=resolved_customer_id,
                source_text=proposal.source_text,
                confirmed_at=confirmed_at,
            )
        elif proposal.type == "payment_received":
            assert resolved_customer_id is not None and entry.payment_amount is not None
            tx_result = record_payment(
                conn,
                customer_id=resolved_customer_id,
                amount=entry.payment_amount,
                source_text=proposal.source_text,
                confirmed_at=confirmed_at,
            )
        else:
            tx_result = record_stock_purchase(
                conn,
                lines=entry.purchase_lines,
                source_text=proposal.source_text,
                confirmed_at=confirmed_at,
            )

        confirmed_proposal = replace(
            proposal,
            customer_id=resolved_customer_id,
            status="confirmed",
            transaction_id=tx_result.transaction.id,
        )
        store.put(replace(entry, proposal=confirmed_proposal))
        return ConfirmProposalResult(
            proposal=confirmed_proposal,
            transaction_result=tx_result,
        )


def cancel_proposal(store: ProposalStore, proposal_id: str) -> Proposal:
    """Discard a pending proposal without writing anything to the ledger."""
    with store.lock:
        entry = store.get(proposal_id)
        proposal = entry.proposal

        if proposal.status != "pending":
            raise ProposalStateError(
                f"Proposal {proposal_id!r} cannot be cancelled (status: {proposal.status})."
            )

        if store.now() >= entry.expires_at_dt:
            expired = replace(proposal, status="expired")
            store.put(replace(entry, proposal=expired))
            raise ProposalExpiredError(
                f"Proposal {proposal_id!r} expired at {proposal.expires_at}."
            )

        cancelled = replace(proposal, status="cancelled")
        store.put(replace(entry, proposal=cancelled))
        return cancelled
