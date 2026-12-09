"""Reporting services: daily summaries in Pakistan time and customer CSV statements."""

from __future__ import annotations

import csv
import io
import sqlite3
from datetime import date, datetime, time, timedelta, timezone

from bva.services.customers import get_customer
from bva.services.exceptions import ValidationError
from bva.services.ledger import get_transaction
from bva.services.types import DailySummary, Transaction

PKT = timezone(timedelta(hours=5), name="PKT")


def _parse_pkt_date(target_date: date | str | None) -> date:
    if target_date is None:
        return datetime.now(PKT).date()
    if isinstance(target_date, datetime):
        return (
            target_date.astimezone(PKT).date()
            if target_date.tzinfo is not None
            else target_date.date()
        )
    if isinstance(target_date, date):
        return target_date
    if isinstance(target_date, str):
        try:
            return date.fromisoformat(target_date.strip())
        except ValueError as exc:
            raise ValidationError(
                f"target_date must be an ISO YYYY-MM-DD date, got {target_date!r}."
            ) from exc
    raise ValidationError(
        f"target_date must be a date or ISO string, got {type(target_date).__name__}."
    )


def _parse_utc_timestamp(raw_ts: str) -> datetime:
    normalized = raw_ts[:-1] + "+00:00" if raw_ts.endswith("Z") else raw_ts
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_daily_summary(
    conn: sqlite3.Connection,
    target_date: date | str | None = None,
) -> DailySummary:
    """Compute daily sales, payments, and transaction count in Pakistan Standard Time (UTC+5).

    Rules:
    - Date boundaries are evaluated in fixed Pakistan Standard Time (UTC+5) and
      mapped to the corresponding UTC half-open window ``[start_utc, end_utc)``.
    - A reversal counts against the PKT day on which the reversal itself was
      created (its own ``timestamp``), not the original transaction's day.
    - ``total_sales``, ``cash_sales``, ``credit_given``, and ``payments_received``
      are net integer rupee sums across all entries created on that PKT day.
    - ``transaction_count`` counts every ledger transaction created on that PKT
      day (including any reversals created on that day).
    """
    resolved_date = _parse_pkt_date(target_date)
    start_utc = datetime.combine(resolved_date, time.min, tzinfo=PKT).astimezone(
        timezone.utc
    )
    end_utc = datetime.combine(
        resolved_date + timedelta(days=1), time.min, tzinfo=PKT
    ).astimezone(timezone.utc)

    rows = conn.execute(
        """
        SELECT
            t.timestamp,
            t.type,
            t.total_amount,
            orig.type AS orig_type
        FROM transactions t
        LEFT JOIN transactions orig ON t.reverses_id = orig.id
        ORDER BY t.id ASC;
        """
    ).fetchall()

    cash_sales = 0
    credit_given = 0
    payments_received = 0
    transaction_count = 0

    for row in rows:
        tx_dt = _parse_utc_timestamp(str(row["timestamp"]))
        if not (start_utc <= tx_dt < end_utc):
            continue

        transaction_count += 1
        tx_type = str(row["type"])
        orig_type = str(row["orig_type"]) if row["orig_type"] is not None else None
        amount = int(row["total_amount"])

        effective_type = orig_type if tx_type == "reversal" else tx_type
        if effective_type == "cash_sale":
            cash_sales += amount
        elif effective_type == "credit_sale":
            credit_given += amount
        elif effective_type == "payment_received":
            payments_received += amount

    return DailySummary(
        date=resolved_date.isoformat(),
        total_sales=cash_sales + credit_given,
        cash_sales=cash_sales,
        credit_given=credit_given,
        payments_received=payments_received,
        transaction_count=transaction_count,
    )


def get_customer_statement_csv(conn: sqlite3.Connection, customer_id: int) -> str:
    """Build a CSV statement of all ledger entries and running udhaar balance for a customer."""
    get_customer(conn, customer_id)
    rows = conn.execute(
        """
        SELECT
            t.id,
            t.timestamp,
            t.type,
            t.reverses_id,
            t.total_amount,
            t.source_text,
            t.confirmed_at,
            orig.type AS orig_type
        FROM transactions t
        LEFT JOIN transactions orig ON t.reverses_id = orig.id
        WHERE t.customer_id = ?
        ORDER BY t.id ASC;
        """,
        (customer_id,),
    ).fetchall()

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "transaction_id",
            "timestamp",
            "type",
            "reverses_id",
            "amount_rs",
            "balance_effect_rs",
            "running_balance_rs",
            "source_text",
            "confirmed_at",
        ]
    )

    running_balance = 0
    for row in rows:
        tx_type = str(row["type"])
        orig_type = str(row["orig_type"]) if row["orig_type"] is not None else None
        amount = int(row["total_amount"])
        effective_type = orig_type if tx_type == "reversal" else tx_type

        if effective_type == "credit_sale":
            balance_effect = amount
        elif effective_type == "payment_received":
            balance_effect = -amount
        else:
            balance_effect = 0

        running_balance += balance_effect
        writer.writerow(
            [
                int(row["id"]),
                str(row["timestamp"]),
                tx_type,
                "" if row["reverses_id"] is None else int(row["reverses_id"]),
                amount,
                balance_effect,
                running_balance,
                str(row["source_text"]),
                str(row["confirmed_at"]),
            ]
        )

    return buffer.getvalue()


def _normalize_utc_datetime(dt: datetime, label: str) -> datetime:
    if not isinstance(dt, datetime):
        raise ValidationError(
            f"{label} must be a datetime, got {type(dt).__name__}."
        )
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def list_transactions_between(
    conn: sqlite3.Connection,
    start_utc: datetime,
    end_utc: datetime,
) -> list[Transaction]:
    """SELECT-only: return transactions with timestamp in [start_utc, end_utc) ordered by id ASC."""
    start_dt = _normalize_utc_datetime(start_utc, "start_utc")
    end_dt = _normalize_utc_datetime(end_utc, "end_utc")

    rows = conn.execute(
        "SELECT id, timestamp FROM transactions ORDER BY id ASC;"
    ).fetchall()

    results: list[Transaction] = []
    for row in rows:
        tx_dt = _parse_utc_timestamp(str(row["timestamp"]))
        if start_dt <= tx_dt < end_dt:
            results.append(get_transaction(conn, int(row["id"])))
    return results
