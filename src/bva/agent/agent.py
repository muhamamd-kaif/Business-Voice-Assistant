"""Phase 4b tool-calling agent with strict Pydantic validation and rules fallback."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from bva.llm import (
    LLMClient,
    LLMError,
    LLMItemSlot,
    ToolCall,
    build_user_prompt,
    parse_command_hybrid,
)
from bva.mcp_server.tools import (
    SHARED_PROPOSAL_STORE,
    SHARED_UNDO_STORE,
    UndoProposal,
    UndoProposalStore,
    undo_last,
)
from bva.nlp.normaliser import normalise
from bva.nlp.parser import (
    PAYMENT_TYPE_QUESTION,
    PKT,
    WRITE_INTENTS,
    IntentName,
    ParsedCommand,
    ParsedItemSlot,
    _known_entity_tokens,
    _resolve_customer_slot,
    _resolve_item_slots,
    _strip_edge_fillers,
    decide_payment_type,
    proposal_from_parsed,
)
from bva.nlp.resolver import resolve_item
from bva.services import (
    LedgerError,
    Proposal,
    ProposalStore,
    get_customer_balance,
    get_daily_summary,
    get_item,
)

AGENT_SYSTEM_PROMPT = (
    "You are a Pakistani kiryana shop ledger assistant. "
    "Pick the single best tool for the shopkeeper's command and fill its slots.\n"
    "Rules:\n"
    "- Copy item and customer names EXACTLY as spoken (e.g. 'chawal' not 'rice', "
    "'anday' not 'eggs', 'chini' not 'sugar'). Never translate names.\n"
    "- Never output prices, rates, totals, or line amounts. Prices come from the catalogue.\n"
    "- If a required slot is missing or unclear, leave it null/empty rather than guessing.\n"
    "- Use whole integers for rupee amounts."
)

AGENT_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "record_credit_sale",
            "description": "Propose a credit (udhaar) sale for a named customer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_name": {"type": ["string", "null"]},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "quantity": {"type": ["number", "null"]},
                                "unit": {"type": ["string", "null"]},
                            },
                            "required": ["name"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["items"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_cash_sale",
            "description": "Propose a cash sale.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_name": {"type": ["string", "null"]},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "quantity": {"type": ["number", "null"]},
                                "unit": {"type": ["string", "null"]},
                            },
                            "required": ["name"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["items"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_payment",
            "description": "Propose recording a payment received from a customer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_name": {"type": ["string", "null"]},
                    "amount": {"type": ["integer", "null"]},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_stock_purchase",
            "description": "Propose adding purchased stock to inventory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "quantity": {"type": ["number", "null"]},
                                "unit": {"type": ["string", "null"]},
                            },
                            "required": ["name"],
                            "additionalProperties": False,
                        },
                    },
                    "amount": {"type": ["integer", "null"]},
                },
                "required": ["items"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_balance",
            "description": "Check a customer's udhaar balance.",
            "parameters": {
                "type": "object",
                "properties": {"customer_name": {"type": ["string", "null"]}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock",
            "description": "Check an item's current stock level.",
            "parameters": {
                "type": "object",
                "properties": {"item_name": {"type": ["string", "null"]}},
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
            "name": "undo_last",
            "description": "Propose undoing the last non-reversed transaction.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
]


def _validate_whole_rupees(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Amount cannot be a boolean.")
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError("Amount must be a whole number of rupees.")
        value = int(value)
    if not isinstance(value, int) or value < 0:
        raise ValueError("Amount must be a non-negative integer.")
    return value


def _clean_opt_str(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


class _SaleArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_name: str | None = None
    items: list[LLMItemSlot] = Field(default_factory=list)

    @field_validator("customer_name")
    @classmethod
    def _clean_customer(cls, v: str | None) -> str | None:
        return _clean_opt_str(v)


class _PaymentArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_name: str | None = None
    amount: int | None = None

    @field_validator("customer_name")
    @classmethod
    def _clean_customer(cls, v: str | None) -> str | None:
        return _clean_opt_str(v)

    @field_validator("amount", mode="before")
    @classmethod
    def _check_amount(cls, v: Any) -> int | None:
        return _validate_whole_rupees(v)


class _PurchaseArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[LLMItemSlot] = Field(default_factory=list)
    amount: int | None = None

    @field_validator("amount", mode="before")
    @classmethod
    def _check_amount(cls, v: Any) -> int | None:
        return _validate_whole_rupees(v)


class _BalanceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_name: str | None = None

    @field_validator("customer_name")
    @classmethod
    def _clean_customer(cls, v: str | None) -> str | None:
        return _clean_opt_str(v)


class _StockArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_name: str | None = None

    @field_validator("item_name")
    @classmethod
    def _clean_item(cls, v: str | None) -> str | None:
        return _clean_opt_str(v)


class _SummaryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_date: str | None = None

    @field_validator("target_date")
    @classmethod
    def _check_date(cls, v: str | None) -> str | None:
        cleaned = _clean_opt_str(v)
        if cleaned is not None:
            datetime.strptime(cleaned, "%Y-%m-%d")
        return cleaned


class _UndoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True, slots=True)
class AgentResult:
    """Structured result returned by run_agent (never commits to ledger)."""

    parsed: ParsedCommand
    tool_name: str | None = None
    proposal: Proposal | None = None
    undo_proposal: UndoProposal | None = None
    answer: str | None = None
    error: str | None = None
    used_fallback: bool = False


def _normalise_unit(unit: str | None) -> str | None:
    if unit is None:
        return None
    cleaned = normalise(unit)
    return cleaned or None


def _to_parsed_slots(items: list[LLMItemSlot]) -> list[ParsedItemSlot]:
    # Keep raw_name as spoken (never translated); normalise only unit words.
    return [
        ParsedItemSlot(
            raw_name=slot.name.strip(),
            quantity=slot.quantity,
            unit=_normalise_unit(slot.unit),
        )
        for slot in items
    ]


def _tool_call_to_parsed(
    conn: sqlite3.Connection,
    raw_text: str,
    norm: str,
    call: ToolCall,
) -> ParsedCommand:
    if call.name in ("record_credit_sale", "record_cash_sale"):
        args = _SaleArgs.model_validate(call.arguments)
        customer_present = args.customer_name is not None
        decided = decide_payment_type(norm, customer_present=customer_present)

        intent: IntentName
        if decided is None:
            intent = "sale"
        elif decided == "credit":
            intent = "credit_sale" if call.name == "record_credit_sale" else "sale"
        else:  # decided == "cash"
            intent = "cash_sale" if call.name == "record_cash_sale" else "sale"

        resolved_slots, item_missing, item_questions = _resolve_item_slots(
            conn,
            _to_parsed_slots(args.items),
            "Konse items aur kitni miqdar likhni hai?",
        )
        missing = list(item_missing)
        questions = list(item_questions)
        customer_res = None

        if intent == "credit_sale":
            customer_res, cust_missing, cust_questions = _resolve_customer_slot(
                conn,
                args.customer_name,
                "Kis customer ke khate mein likhna hai?",
            )
            missing.extend(cust_missing)
            questions.extend(cust_questions)
        elif intent == "cash_sale" and args.customer_name is not None:
            resolved_cash_cust, _, _ = _resolve_customer_slot(conn, args.customer_name, "")
            if resolved_cash_cust.status in ("exact", "fuzzy") and resolved_cash_cust.match is not None:
                customer_res = resolved_cash_cust
        elif args.customer_name is not None:
            customer_res, _, cust_questions = _resolve_customer_slot(
                conn, args.customer_name, ""
            )
            questions.extend(cust_questions)

        if intent == "sale":
            missing.append("payment_type")
            questions.append(PAYMENT_TYPE_QUESTION)

        return ParsedCommand(
            raw_text=raw_text,
            normalised_text=norm,
            intent=intent,
            understood=True,
            customer_name=args.customer_name,
            customer_resolution=customer_res,
            items=resolved_slots,
            missing_slots=tuple(missing),
            questions=tuple(questions),
            source="llm",
        )

    if call.name == "record_payment":
        args = _PaymentArgs.model_validate(call.arguments)
        customer_res, missing, questions = _resolve_customer_slot(
            conn, args.customer_name, "Kis customer ne paise diye hain?"
        )
        amount = args.amount
        if amount is None or amount <= 0:
            missing.append("amount")
            questions.append("Kitne rupay wasool hue?")
            amount = None
        return ParsedCommand(
            raw_text=raw_text,
            normalised_text=norm,
            intent="payment_received",
            understood=True,
            customer_name=args.customer_name,
            customer_resolution=customer_res,
            amount=amount,
            missing_slots=tuple(missing),
            questions=tuple(questions),
            source="llm",
        )

    if call.name == "record_stock_purchase":
        args = _PurchaseArgs.model_validate(call.arguments)
        resolved_slots, missing, item_questions = _resolve_item_slots(
            conn,
            _to_parsed_slots(args.items),
            "Stock purchase ke liye konsa item aur kitni miqdar add karni hai?",
        )
        return ParsedCommand(
            raw_text=raw_text,
            normalised_text=norm,
            intent="stock_purchase",
            understood=True,
            items=resolved_slots,
            amount=args.amount,
            missing_slots=tuple(missing),
            questions=tuple(item_questions),
            source="llm",
        )

    if call.name == "get_balance":
        args = _BalanceArgs.model_validate(call.arguments)
        customer_res, missing, questions = _resolve_customer_slot(
            conn, args.customer_name, "Kis customer ka hisab check karna hai?"
        )
        return ParsedCommand(
            raw_text=raw_text,
            normalised_text=norm,
            intent="balance_query",
            understood=True,
            customer_name=args.customer_name,
            customer_resolution=customer_res,
            missing_slots=tuple(missing),
            questions=tuple(questions),
            source="llm",
        )

    if call.name == "get_stock":
        args = _StockArgs.model_validate(call.arguments)
        if not args.item_name:
            return ParsedCommand(
                raw_text=raw_text,
                normalised_text=norm,
                intent="stock_query",
                understood=True,
                missing_slots=("items",),
                questions=("Kis item ka stock check karna hai?",),
                source="llm",
            )
        res = resolve_item(conn, args.item_name)
        questions: list[str] = []
        if res.status == "not_found":
            questions.append(
                f"Item '{args.item_name}' catalogue mein nahi mila. Konsa item check karna hai?"
            )
        elif res.status == "ambiguous":
            options = ", ".join(c.name for c in res.candidates)
            questions.append(
                f"Item '{args.item_name}' se aik se zyada items milte hain: {options}. Konsa item?"
            )
        slot = ParsedItemSlot(
            raw_name=args.item_name, quantity=None, unit=None, resolution=res
        )
        return ParsedCommand(
            raw_text=raw_text,
            normalised_text=norm,
            intent="stock_query",
            understood=True,
            items=(slot,),
            questions=tuple(questions),
            source="llm",
        )

    if call.name == "get_daily_summary":
        args = _SummaryArgs.model_validate(call.arguments)
        target_date = args.target_date or datetime.now(PKT).date().isoformat()
        return ParsedCommand(
            raw_text=raw_text,
            normalised_text=norm,
            intent="daily_summary",
            understood=True,
            target_date=target_date,
            source="llm",
        )

    if call.name == "undo_last":
        _UndoArgs.model_validate(call.arguments)
        return ParsedCommand(
            raw_text=raw_text,
            normalised_text=norm,
            intent="undo_last",
            understood=True,
            source="llm",
        )

    raise ValueError(f"Unknown tool name: {call.name!r}")


def _build_agent_result(
    conn: sqlite3.Connection,
    store: ProposalStore,
    undo_store: UndoProposalStore,
    parsed: ParsedCommand,
    *,
    tool_name: str | None,
    used_fallback: bool,
) -> AgentResult:
    if parsed.intent == "undo_last" and parsed.is_ready:
        pending_undo = undo_last(undo_store, source_text=parsed.raw_text)
        return AgentResult(
            parsed=parsed,
            tool_name=tool_name,
            undo_proposal=undo_store.get(pending_undo["proposal_id"]),
            used_fallback=used_fallback,
        )

    if parsed.intent in WRITE_INTENTS and parsed.is_ready:
        try:
            proposal = proposal_from_parsed(conn, store, parsed)
        except LedgerError as exc:
            return AgentResult(
                parsed=parsed,
                tool_name=tool_name,
                error=str(exc),
                used_fallback=used_fallback,
            )
        return AgentResult(
            parsed=parsed,
            tool_name=tool_name,
            proposal=proposal,
            used_fallback=used_fallback,
        )

    answer: str | None = None
    if parsed.understood and parsed.is_ready:
        if parsed.intent == "balance_query" and parsed.customer_resolution and parsed.customer_resolution.match:
            cust = parsed.customer_resolution.match
            bal = get_customer_balance(conn, cust.id)
            answer = f"{cust.name} ka udhaar balance: Rs {bal}"
        elif parsed.intent == "stock_query" and parsed.items and parsed.items[0].resolution and parsed.items[0].resolution.match:
            item = get_item(conn, parsed.items[0].resolution.match.id)
            answer = f"{item.name}: {item.stock} {item.unit} available (Rs {item.price}/{item.unit})"
        elif parsed.intent == "daily_summary":
            summary = get_daily_summary(conn, parsed.target_date)
            answer = (
                f"Daily Summary ({summary.date}): "
                f"Total sales Rs {summary.total_sales} "
                f"(Cash Rs {summary.cash_sales}, Credit Rs {summary.credit_given}), "
                f"Payments received Rs {summary.payments_received}"
            )

    return AgentResult(
        parsed=parsed,
        tool_name=tool_name,
        answer=answer,
        used_fallback=used_fallback,
    )


def run_agent(
    conn: sqlite3.Connection,
    text: str,
    *,
    llm_client: LLMClient | None = None,
    store: ProposalStore = SHARED_PROPOSAL_STORE,
    undo_store: UndoProposalStore = SHARED_UNDO_STORE,
) -> AgentResult:
    """Run the tool-calling agent with Pydantic validation and parse_command_hybrid fallback."""
    raw_norm = normalise(text)
    norm = _strip_edge_fillers(raw_norm, _known_entity_tokens(conn))
    if not norm:
        parsed = ParsedCommand(
            raw_text=text,
            normalised_text="",
            intent="unknown",
            understood=False,
            questions=("Command khali hai. Dobara bolen ya likhen.",),
        )
        return AgentResult(parsed=parsed, used_fallback=True)

    if llm_client is not None and hasattr(llm_client, "complete_with_tools"):
        user_prompt = build_user_prompt(text, normalised_text=norm)
        try:
            completion = llm_client.complete_with_tools(
                AGENT_SYSTEM_PROMPT, user_prompt, AGENT_TOOL_SCHEMAS
            )
            if completion.tool_calls:
                first_call = completion.tool_calls[0]
                parsed = _tool_call_to_parsed(conn, text, norm, first_call)
                return _build_agent_result(
                    conn,
                    store,
                    undo_store,
                    parsed,
                    tool_name=first_call.name,
                    used_fallback=False,
                )
        except (LLMError, TimeoutError, ValidationError, ValueError):
            pass

    fallback_parsed = parse_command_hybrid(conn, text, llm_client)
    return _build_agent_result(
        conn,
        store,
        undo_store,
        fallback_parsed,
        tool_name=None,
        used_fallback=True,
    )
