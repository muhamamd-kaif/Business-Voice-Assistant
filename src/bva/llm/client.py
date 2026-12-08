"""Provider-agnostic LLM client interface, strict Pydantic validation, and parser bridge."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from bva.llm.prompts import build_user_prompt, load_system_prompt
from bva.nlp.normaliser import normalise
from bva.nlp.parser import (
    PAYMENT_TYPE_QUESTION,
    PKT,
    IntentName,
    ParsedCommand,
    ParsedItemSlot,
    _resolve_customer_slot,
    _resolve_item_slots,
    _strip_edge_fillers,
    _known_entity_tokens,
    decide_payment_type,
    parse_command,
)
from bva.nlp.resolver import resolve_item

LLMIntentName = Literal[
    "credit_sale",
    "cash_sale",
    "payment_received",
    "stock_purchase",
    "balance_query",
    "stock_query",
    "daily_summary",
    "undo_last",
    "unknown",
]


class LLMError(RuntimeError):
    """Raised when an LLM provider call fails or is misconfigured."""


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Normalized function/tool call returned by an LLM."""

    name: str
    arguments: dict[str, Any]
    id: str = ""


@dataclass(frozen=True, slots=True)
class ToolCompletion:
    """Result of a tool-calling LLM completion."""

    tool_calls: tuple[ToolCall, ...] = ()
    content: str | None = None


@runtime_checkable
class LLMClient(Protocol):
    """Provider-agnostic interface for JSON-oriented LLM completion."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Send prompts to the LLM and return the raw text response."""
        ...


class LLMItemSlot(BaseModel):
    """Strict schema for one item extracted by the LLM (no prices allowed)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    quantity: Decimal | None = None
    unit: str | None = None

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Item name must not be empty.")
        return cleaned

    @field_validator("quantity", mode="before")
    @classmethod
    def _validate_quantity(cls, value: Any) -> Decimal | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("Quantity cannot be a boolean.")
        try:
            dec = Decimal(str(value))
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"Invalid quantity: {value!r}") from exc
        if not dec.is_finite() or dec <= 0:
            raise ValueError("Quantity must be a positive finite number.")
        return dec

    @field_validator("unit")
    @classmethod
    def _validate_unit(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().casefold()
        return cleaned or None


class LLMParsedPayload(BaseModel):
    """Strict schema for the JSON object returned by the LLM parser."""

    model_config = ConfigDict(extra="forbid")

    intent: LLMIntentName
    customer: str | None = None
    items: list[LLMItemSlot] = Field(default_factory=list)
    payment_type: Literal["cash", "credit", "unknown"] = "unknown"
    amount: int | None = None
    date: str | None = None

    @field_validator("customer")
    @classmethod
    def _clean_customer(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("amount", mode="before")
    @classmethod
    def _validate_amount(cls, value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("Amount cannot be a boolean.")
        if isinstance(value, float):
            if not value.is_integer():
                raise ValueError("Amount must be a whole number of rupees.")
            value = int(value)
        if not isinstance(value, int):
            raise ValueError("Amount must be an integer.")
        if value < 0:
            raise ValueError("Amount cannot be negative.")
        return value

    @field_validator("date")
    @classmethod
    def _validate_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        datetime.strptime(cleaned, "%Y-%m-%d")
        return cleaned


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def parse_llm_json(raw_response: str) -> LLMParsedPayload:
    """Parse and strictly validate raw LLM JSON output into LLMParsedPayload."""
    cleaned = _strip_code_fences(raw_response)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("LLM response JSON must be an object.")
    return LLMParsedPayload.model_validate(data)


def _unknown_llm_command(
    raw_text: str,
    norm: str,
    question: str = (
        "Maaf kijiye, yeh baat samajh nahi aayi. Kya aap sale, payment, stock ya hisab puchna chahte hain?"
    ),
) -> ParsedCommand:
    return ParsedCommand(
        raw_text=raw_text,
        normalised_text=norm,
        intent="unknown",
        understood=False,
        questions=(question,),
        source="llm",
    )


def _reconcile_sale_intent(payload: LLMParsedPayload, norm: str) -> IntentName:
    if payload.intent == "credit_sale":
        if payload.payment_type == "cash":
            return "sale"
        return "credit_sale"

    # payload.intent == "cash_sale"
    if payload.payment_type == "credit":
        return "sale"
    if payload.payment_type == "unknown" and payload.customer is not None:
        decided = decide_payment_type(norm, customer_present=True)
        if decided is None:
            return "sale"
        return "credit_sale" if decided == "credit" else "cash_sale"
    return "cash_sale"


def _payload_to_parsed_command(
    conn: sqlite3.Connection,
    raw_text: str,
    norm: str,
    payload: LLMParsedPayload,
) -> ParsedCommand:
    if payload.intent == "unknown":
        return parse_command(conn, raw_text)

    if payload.intent == "undo_last":
        return ParsedCommand(
            raw_text=raw_text,
            normalised_text=norm,
            intent="undo_last",
            understood=True,
            source="llm",
        )

    if payload.intent == "daily_summary":
        target_date = payload.date or datetime.now(PKT).date().isoformat()
        return ParsedCommand(
            raw_text=raw_text,
            normalised_text=norm,
            intent="daily_summary",
            understood=True,
            target_date=target_date,
            source="llm",
        )

    if payload.intent == "balance_query":
        customer_res, missing, questions = _resolve_customer_slot(
            conn, payload.customer, "Kis customer ka hisab check karna hai?"
        )
        return ParsedCommand(
            raw_text=raw_text,
            normalised_text=norm,
            intent="balance_query",
            understood=True,
            customer_name=payload.customer,
            customer_resolution=customer_res,
            missing_slots=tuple(missing),
            questions=tuple(questions),
            source="llm",
        )

    if payload.intent == "stock_query":
        if not payload.items:
            return ParsedCommand(
                raw_text=raw_text,
                normalised_text=norm,
                intent="stock_query",
                understood=True,
                missing_slots=("items",),
                questions=("Kis item ka stock check karna hai?",),
                source="llm",
            )
        raw_item_name = normalise(payload.items[0].name) or payload.items[0].name
        res = resolve_item(conn, raw_item_name)
        questions: list[str] = []
        if res.status == "not_found":
            questions.append(
                f"Item '{raw_item_name}' catalogue mein nahi mila. Konsa item check karna hai?"
            )
        elif res.status == "ambiguous":
            options = ", ".join(c.name for c in res.candidates)
            questions.append(
                f"Item '{raw_item_name}' se aik se zyada items milte hain: {options}. Konsa item?"
            )
        slot = ParsedItemSlot(
            raw_name=raw_item_name,
            quantity=None,
            unit=None,
            resolution=res,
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

    if payload.intent == "payment_received":
        customer_res, missing, questions = _resolve_customer_slot(
            conn, payload.customer, "Kis customer ne paise diye hain?"
        )
        amount = payload.amount
        if amount is None or amount <= 0:
            missing.append("amount")
            questions.append("Kitne rupay wasool hue?")
            amount = None
        return ParsedCommand(
            raw_text=raw_text,
            normalised_text=norm,
            intent="payment_received",
            understood=True,
            customer_name=payload.customer,
            customer_resolution=customer_res,
            amount=amount,
            missing_slots=tuple(missing),
            questions=tuple(questions),
            source="llm",
        )

    raw_slots = [
        ParsedItemSlot(
            raw_name=normalise(item.name) or item.name,
            quantity=item.quantity,
            unit=normalise(item.unit) if item.unit else None,
        )
        for item in payload.items
    ]

    if payload.intent == "stock_purchase":
        resolved_slots, missing, item_questions = _resolve_item_slots(
            conn,
            raw_slots,
            "Stock purchase ke liye konsa item aur kitni miqdar add karni hai?",
        )
        return ParsedCommand(
            raw_text=raw_text,
            normalised_text=norm,
            intent="stock_purchase",
            understood=True,
            items=resolved_slots,
            amount=payload.amount,
            missing_slots=tuple(missing),
            questions=tuple(item_questions),
            source="llm",
        )

    # credit_sale or cash_sale
    intent = _reconcile_sale_intent(payload, norm)
    resolved_slots, item_missing, item_questions = _resolve_item_slots(
        conn,
        raw_slots,
        "Konse items aur kitni miqdar likhni hai?",
    )
    missing = list(item_missing)
    questions = list(item_questions)
    customer_res = None

    if intent == "credit_sale":
        customer_res, cust_missing, cust_questions = _resolve_customer_slot(
            conn,
            payload.customer,
            "Kis customer ke khate mein likhna hai?",
        )
        missing.extend(cust_missing)
        questions.extend(cust_questions)
    elif payload.customer is not None:
        customer_res, _, cust_questions = _resolve_customer_slot(
            conn,
            payload.customer,
            "",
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
        customer_name=payload.customer,
        customer_resolution=customer_res,
        items=resolved_slots,
        missing_slots=tuple(missing),
        questions=tuple(questions),
        source="llm",
    )


def parse_with_llm(
    conn: sqlite3.Connection,
    text: str,
    client: LLMClient,
    *,
    system_prompt: str | None = None,
) -> ParsedCommand:
    """Parse a command via an LLMClient, validate with Pydantic, and resolve against DB."""
    raw_norm = normalise(text)
    norm = _strip_edge_fillers(raw_norm, _known_entity_tokens(conn))
    if not norm:
        return ParsedCommand(
            raw_text=text,
            normalised_text="",
            intent="unknown",
            understood=False,
            questions=("Command khali hai. Dobara bolen ya likhen.",),
            source="llm",
        )

    prompt = system_prompt if system_prompt is not None else load_system_prompt()
    user_prompt = build_user_prompt(text, normalised_text=norm)

    try:
        raw_response = client.complete(prompt, user_prompt)
        payload = parse_llm_json(raw_response)
    except (LLMError, json.JSONDecodeError, ValidationError, ValueError):
        return parse_command(conn, text)

    return _payload_to_parsed_command(conn, text, norm, payload)


def parse_command_hybrid(
    conn: sqlite3.Connection,
    text: str,
    client: LLMClient | None = None,
    *,
    system_prompt: str | None = None,
) -> ParsedCommand:
    """Run rule-based parsing first; fall back to LLM only if rules don't understand."""
    rule_parsed = parse_command(conn, text)
    if rule_parsed.understood or client is None or not rule_parsed.normalised_text:
        return rule_parsed
    return parse_with_llm(conn, text, client, system_prompt=system_prompt)

