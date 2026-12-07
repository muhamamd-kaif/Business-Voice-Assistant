"""Shared validation, decimal conversion, and audit logging helpers."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

from bva.services.exceptions import ValidationError


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def require_int_money(
    value: object,
    field_name: str,
    *,
    allow_zero: bool = True,
) -> int:
    """Validate that a monetary value is a non-negative integer (never float or bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(
            f"{field_name} must be an integer amount in rupees, got {type(value).__name__}."
        )
    if allow_zero:
        if value < 0:
            raise ValidationError(f"{field_name} must be >= 0, got {value}.")
    elif value <= 0:
        raise ValidationError(f"{field_name} must be > 0, got {value}.")
    return value


def parse_decimal(
    value: object,
    field_name: str,
    *,
    allow_zero: bool = False,
) -> Decimal:
    """Convert a numeric quantity/stock input into a finite non-negative Decimal."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        raise ValidationError(
            f"{field_name} must be numeric, got {type(value).__name__}."
        )
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValidationError(f"{field_name} is not a valid number: {value!r}.") from exc

    if not dec.is_finite():
        raise ValidationError(f"{field_name} must be finite, got {value!r}.")
    if allow_zero:
        if dec < 0:
            raise ValidationError(f"{field_name} must be >= 0, got {dec}.")
    elif dec <= 0:
        raise ValidationError(f"{field_name} must be > 0, got {dec}.")
    return dec


def decimal_to_db(value: Decimal) -> int | str:
    """Convert a Decimal to an exact SQLite NUMERIC-friendly int or string."""
    if value == value.to_integral_value():
        return int(value)
    return format(value.normalize(), "f")


def decimal_from_db(value: object) -> Decimal:
    """Convert a SQLite NUMERIC column value back into a Decimal."""
    return Decimal(str(value))


def compute_line_total(quantity: Decimal, unit_price: int) -> int:
    """Compute integer rupee line total from Decimal quantity and int unit price."""
    require_int_money(unit_price, "unit_price", allow_zero=True)
    raw = quantity * Decimal(unit_price)
    return int(raw.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def encode_aliases(aliases: Sequence[str] | None) -> str:
    """Serialize an alias sequence to a JSON list string."""
    if aliases is None:
        return "[]"
    cleaned: list[str] = []
    for alias in aliases:
        if not isinstance(alias, str) or not alias.strip():
            raise ValidationError("Each alias must be a non-empty string.")
        cleaned.append(alias.strip())
    return json.dumps(cleaned, ensure_ascii=False)


def require_non_empty_text(value: object, field_name: str) -> str:
    """Validate and trim a required non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field_name} must be a non-empty string.")
    return value.strip()


def matches_substring(needle: str, name: str, aliases: Sequence[str]) -> bool:
    """Return True if needle is a case-insensitive substring of name or any alias."""
    folded = needle.strip().casefold()
    if not folded:
        return True
    if folded in name.casefold():
        return True
    return any(folded in alias.casefold() for alias in aliases)


def write_audit_log(
    conn: sqlite3.Connection,
    action: str,
    details: dict[str, Any],
    *,
    timestamp: str | None = None,
) -> int:
    """Append an entry to audit_log and return its row ID."""
    ts = timestamp or utc_now_iso()
    cursor = conn.execute(
        "INSERT INTO audit_log (timestamp, action, details) VALUES (?, ?, ?);",
        (ts, action, json.dumps(details, ensure_ascii=False)),
    )
    return int(cursor.lastrowid)
