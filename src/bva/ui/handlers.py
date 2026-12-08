"""Pure-Python UI handlers (no Streamlit imports) for Phase 5."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from bva.agent import run_agent
from bva.asr import MAX_AUDIO_BYTES, Transcriber, build_shop_glossary
from bva.llm import LLMClient, parse_command_hybrid
from bva.mcp_server.tools import (
    UndoProposal,
    UndoProposalStore,
    cancel_undo_proposal,
    confirm_undo_proposal,
)
from bva.nlp.parser import WRITE_INTENTS, ParsedCommand, proposal_from_parsed
from bva.services import (
    ConfirmProposalResult,
    LedgerError,
    Proposal,
    ProposalStore,
    TransactionResult,
    cancel_proposal,
    confirm_proposal,
    get_customer_balance,
    get_daily_summary,
    get_item,
    list_customers,
    list_items,
    search_customers,
    search_items,
    undo_last_transaction,
)


@dataclass(frozen=True, slots=True)
class TranscribeUIResult:
    """Outcome of transcribing a shopkeeper voice recording."""

    ok: bool
    transcript: str = ""
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ProcessUIResult:
    """Outcome of processing one shopkeeper command in the UI."""

    parsed: ParsedCommand
    source: Literal["rules", "llm"]
    proposal: Proposal | None = None
    undo_proposal: UndoProposal | None = None
    answer: str | None = None
    error: str | None = None
    used_fallback: bool = False


@dataclass(frozen=True, slots=True)
class ConfirmUIResult:
    """Outcome of confirming a pending proposal."""

    ok: bool
    result: ConfirmProposalResult | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class CancelUIResult:
    """Outcome of cancelling a pending proposal."""

    ok: bool
    proposal: Proposal | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class UndoUIResult:
    """Outcome of executing undo_last_transaction."""

    ok: bool
    result: TransactionResult | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class CustomerBalanceRow:
    """Display row for the Balances tab."""

    customer_id: int
    name: str
    phone: str | None
    balance: int


@dataclass(frozen=True, slots=True)
class StockItemRow:
    """Display row for the Stock tab."""

    item_id: int
    name: str
    unit: str
    price: int
    stock: Decimal
    reorder_level: Decimal
    is_low_stock: bool


_UNIT_WORD_PATTERN = (
    r"(?:kilo|kilogram|kgs|kg|gram|gm|g|litre|liter|ltr|ml|dozen|darjan|packet|pack|pkt|pkts|piece|pcs|seer)"
)
_ANSWER_UNIT_RE = re.compile(
    rf"^\s*(?:(\d+(?:\.\d+)?)\s+)?({_UNIT_WORD_PATTERN})\b",
    re.IGNORECASE,
)
_ORIG_UNIT_RE = re.compile(
    rf"\b(?:(\d+(?:\.\d+)?)\s+)?({_UNIT_WORD_PATTERN})\b",
    re.IGNORECASE,
)


def build_followup_phrase(original_text: str, answer_text: str) -> str:
    """Combine the original phrase and follow-up answer for stateless re-submission."""
    orig = original_text.strip()
    ans = answer_text.strip()
    if not orig:
        return ans
    if not ans:
        return orig

    unit_match = _ANSWER_UNIT_RE.match(ans)
    if unit_match:
        ans_qty, ans_unit = unit_match.group(1), unit_match.group(2)

        def _replace_unit(match: re.Match[str]) -> str:
            qty = ans_qty or match.group(1)
            return f"{qty} {ans_unit}" if qty else ans_unit

        updated, count = _ORIG_UNIT_RE.subn(_replace_unit, orig, count=1)
        if count > 0:
            return updated

    return f"{orig} {ans}"


def _format_readonly_answer(
    conn: sqlite3.Connection, parsed: ParsedCommand
) -> str | None:
    if parsed.intent == "balance_query":
        if parsed.customer_resolution and parsed.customer_resolution.match:
            cust = parsed.customer_resolution.match
            bal = get_customer_balance(conn, cust.id)
            return f"{cust.name} ka udhaar balance: Rs {bal}"
        return None

    if parsed.intent == "stock_query":
        if parsed.items and parsed.items[0].resolution and parsed.items[0].resolution.match:
            item_match = parsed.items[0].resolution.match
            item = get_item(conn, item_match.id)
            return f"{item.name}: {item.stock} {item.unit} available (Rs {item.price}/{item.unit})"
        return None

    if parsed.intent == "daily_summary":
        summary = get_daily_summary(conn, parsed.target_date)
        return (
            f"Daily Summary ({summary.date}): "
            f"Total sales Rs {summary.total_sales} "
            f"(Cash Rs {summary.cash_sales}, Credit Rs {summary.credit_given}), "
            f"Payments received Rs {summary.payments_received}"
        )

    return None


def transcribe_audio(
    conn: sqlite3.Connection,
    audio_bytes: bytes,
    transcriber: Transcriber | None,
    *,
    filename: str = "audio.wav",
) -> TranscribeUIResult:
    """Validate audio bytes, build DB glossary, and transcribe without crashing."""
    if not audio_bytes:
        return TranscribeUIResult(ok=False, error="Audio recording is empty.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        return TranscribeUIResult(
            ok=False,
            error=f"Audio file exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MB limit.",
        )
    if transcriber is None:
        return TranscribeUIResult(
            ok=False,
            error="Speech transcriber is not configured (missing GROQ_API_KEY).",
        )

    glossary = build_shop_glossary(conn)
    try:
        text = transcriber.transcribe(
            audio_bytes,
            filename=filename,
            prompt=glossary or None,
        )
    except Exception as exc:
        return TranscribeUIResult(ok=False, error=str(exc))

    cleaned = text.strip()
    if not cleaned:
        return TranscribeUIResult(ok=False, error="No speech detected in audio.")
    return TranscribeUIResult(ok=True, transcript=cleaned)


def process_command(
    conn: sqlite3.Connection,
    store: ProposalStore,
    text: str,
    *,
    llm_client: LLMClient | None = None,
) -> ProcessUIResult:
    """Parse a command via parse_command_hybrid and build a preview or read-only answer."""
    parsed = parse_command_hybrid(conn, text, llm_client)
    source: Literal["rules", "llm"] = parsed.source

    if parsed.intent in WRITE_INTENTS and parsed.is_ready:
        try:
            proposal = proposal_from_parsed(conn, store, parsed)
        except LedgerError as exc:
            return ProcessUIResult(parsed=parsed, source=source, error=str(exc))
        return ProcessUIResult(parsed=parsed, source=source, proposal=proposal)

    if parsed.understood and parsed.is_ready:
        answer = _format_readonly_answer(conn, parsed)
        return ProcessUIResult(parsed=parsed, source=source, answer=answer)

    return ProcessUIResult(parsed=parsed, source=source)


def process_command_agent(
    conn: sqlite3.Connection,
    store: ProposalStore,
    undo_store: UndoProposalStore,
    text: str,
    *,
    llm_client: LLMClient | None = None,
) -> ProcessUIResult:
    """Run the tool-calling agent (with rules fallback) and map to ProcessUIResult."""
    res = run_agent(
        conn,
        text,
        llm_client=llm_client,
        store=store,
        undo_store=undo_store,
    )
    return ProcessUIResult(
        parsed=res.parsed,
        source=res.parsed.source,
        proposal=res.proposal,
        undo_proposal=res.undo_proposal,
        answer=res.answer,
        error=res.error,
        used_fallback=res.used_fallback,
    )


def confirm_ui_undo(
    conn: sqlite3.Connection, undo_store: UndoProposalStore, proposal_id: str
) -> UndoUIResult:
    """Confirm a pending UndoProposal and execute undo_last_transaction."""
    try:
        res = confirm_undo_proposal(conn, undo_store, proposal_id)
    except LedgerError as exc:
        return UndoUIResult(ok=False, error=str(exc))
    return UndoUIResult(ok=True, result=res)


def cancel_ui_undo(undo_store: UndoProposalStore, proposal_id: str) -> UndoUIResult:
    """Cancel a pending UndoProposal without modifying the ledger."""
    try:
        cancel_undo_proposal(undo_store, proposal_id)
    except LedgerError as exc:
        return UndoUIResult(ok=False, error=str(exc))
    return UndoUIResult(ok=True)


def confirm_ui_proposal(
    conn: sqlite3.Connection, store: ProposalStore, proposal_id: str
) -> ConfirmUIResult:
    """Confirm a pending proposal through the Phase 2 confirm_proposal service."""
    try:
        res = confirm_proposal(conn, store, proposal_id)
    except LedgerError as exc:
        return ConfirmUIResult(ok=False, error=str(exc))
    return ConfirmUIResult(ok=True, result=res)


def cancel_ui_proposal(store: ProposalStore, proposal_id: str) -> CancelUIResult:
    """Cancel a pending proposal through the Phase 2 cancel_proposal service."""
    try:
        prop = cancel_proposal(store, proposal_id)
    except LedgerError as exc:
        return CancelUIResult(ok=False, error=str(exc))
    return CancelUIResult(ok=True, proposal=prop)


def execute_undo(conn: sqlite3.Connection) -> UndoUIResult:
    """Undo the last non-reversed transaction, returning a clear error result if none exists."""
    try:
        res = undo_last_transaction(conn)
    except LedgerError as exc:
        return UndoUIResult(ok=False, error=str(exc))
    return UndoUIResult(ok=True, result=res)


def get_balances_view(
    conn: sqlite3.Connection, search: str | None = None
) -> list[CustomerBalanceRow]:
    """Return customer balances for the Balances tab."""
    query = (search or "").strip()
    customers = search_customers(conn, query) if query else list_customers(conn)
    return [
        CustomerBalanceRow(
            customer_id=c.id,
            name=c.name,
            phone=c.phone,
            balance=get_customer_balance(conn, c.id),
        )
        for c in customers
    ]


def get_stock_view(
    conn: sqlite3.Connection, search: str | None = None
) -> list[StockItemRow]:
    """Return catalogue items and stock levels for the Stock tab."""
    query = (search or "").strip()
    items = search_items(conn, query) if query else list_items(conn)
    return [
        StockItemRow(
            item_id=item.id,
            name=item.name,
            unit=item.unit,
            price=item.price,
            stock=item.stock,
            reorder_level=item.reorder_level,
            is_low_stock=item.stock <= item.reorder_level,
        )
        for item in items
    ]
