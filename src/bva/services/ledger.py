"""Append-only ledger write operations and reversal-based undo."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from collections.abc import Sequence
from decimal import Decimal

from bva.db.connection import transaction
from bva.services._helpers import (
    compute_line_total,
    decimal_from_db,
    decimal_to_db,
    parse_decimal,
    require_int_money,
    utc_now_iso,
    write_audit_log,
)
from bva.services.customers import get_customer
from bva.services.exceptions import (
    InsufficientStockError,
    NotFoundError,
    UndoError,
    ValidationError,
)
from bva.services.inventory import get_item
from bva.services.types import (
    Item,
    LineItemInput,
    PurchaseLineInput,
    StockWarning,
    Transaction,
    TransactionLine,
    TransactionResult,
)


def _check_stock_availability(item: Item, requested_qty: Decimal) -> None:
    """Validate sufficient stock for a sale; isolated so it can become a warning later."""
    if item.stock < requested_qty:
        raise InsufficientStockError(
            f"Insufficient stock for {item.name!r}: "
            f"available {item.stock}, requested {requested_qty}."
        )


def _row_to_line(row: sqlite3.Row) -> TransactionLine:
    return TransactionLine(
        id=int(row["id"]),
        transaction_id=int(row["transaction_id"]),
        item_id=int(row["item_id"]),
        quantity=decimal_from_db(row["quantity"]),
        unit_price=int(row["unit_price"]),
        line_total=int(row["line_total"]),
    )


def get_transaction(conn: sqlite3.Connection, transaction_id: int) -> Transaction:
    """Fetch a committed transaction and its lines by ID."""
    tx_row = conn.execute(
        "SELECT * FROM transactions WHERE id = ?;", (transaction_id,)
    ).fetchone()
    if tx_row is None:
        raise NotFoundError(f"Transaction {transaction_id} not found.")

    line_rows = conn.execute(
        "SELECT * FROM transaction_lines WHERE transaction_id = ? ORDER BY id ASC;",
        (transaction_id,),
    ).fetchall()
    return Transaction(
        id=int(tx_row["id"]),
        timestamp=str(tx_row["timestamp"]),
        type=str(tx_row["type"]),
        customer_id=int(tx_row["customer_id"])
        if tx_row["customer_id"] is not None
        else None,
        total_amount=int(tx_row["total_amount"]),
        reverses_id=int(tx_row["reverses_id"])
        if tx_row["reverses_id"] is not None
        else None,
        source_text=str(tx_row["source_text"]),
        confirmed_at=str(tx_row["confirmed_at"]),
        lines=tuple(_row_to_line(row) for row in line_rows),
    )


def _insert_transaction_header(
    conn: sqlite3.Connection,
    *,
    tx_type: str,
    customer_id: int | None,
    total_amount: int,
    reverses_id: int | None,
    source_text: str,
    confirmed_at: str | None,
) -> tuple[int, str]:
    now = utc_now_iso()
    confirmed = confirmed_at if confirmed_at is not None else now
    cursor = conn.execute(
        """
        INSERT INTO transactions (
            timestamp, type, customer_id, total_amount,
            reverses_id, source_text, confirmed_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?);
        """,
        (now, tx_type, customer_id, total_amount, reverses_id, source_text, confirmed),
    )
    return int(cursor.lastrowid), now


def _record_sale(
    conn: sqlite3.Connection,
    *,
    tx_type: str,
    customer_id: int | None,
    lines: Sequence[LineItemInput],
    source_text: str,
    confirmed_at: str | None,
) -> TransactionResult:
    if not lines:
        raise ValidationError("Sale must contain at least one line item.")

    with transaction(conn):
        if customer_id is not None:
            get_customer(conn, customer_id)

        parsed_lines: list[tuple[Item, Decimal, int]] = []
        requested_by_item: dict[int, Decimal] = defaultdict(Decimal)
        items_by_id: dict[int, Item] = {}

        for line in lines:
            qty = parse_decimal(line.quantity, "quantity", allow_zero=False)
            item = items_by_id.get(line.item_id)
            if item is None:
                item = get_item(conn, line.item_id)
                items_by_id[line.item_id] = item
            requested_by_item[line.item_id] += qty
            line_total = compute_line_total(qty, item.price)
            parsed_lines.append((item, qty, line_total))

        for item_id, total_qty in requested_by_item.items():
            _check_stock_availability(items_by_id[item_id], total_qty)

        total_amount = sum(line_total for _, _, line_total in parsed_lines)
        tx_id, now = _insert_transaction_header(
            conn,
            tx_type=tx_type,
            customer_id=customer_id,
            total_amount=total_amount,
            reverses_id=None,
            source_text=source_text,
            confirmed_at=confirmed_at,
        )

        for item, qty, line_total in parsed_lines:
            conn.execute(
                """
                INSERT INTO transaction_lines (
                    transaction_id, item_id, quantity, unit_price, line_total
                )
                VALUES (?, ?, ?, ?, ?);
                """,
                (tx_id, item.id, decimal_to_db(qty), item.price, line_total),
            )

        warnings: list[StockWarning] = []
        for item_id, total_qty in requested_by_item.items():
            item = items_by_id[item_id]
            new_stock = item.stock - total_qty
            conn.execute(
                "UPDATE items SET stock = ? WHERE id = ?;",
                (decimal_to_db(new_stock), item_id),
            )
            if new_stock < item.reorder_level:
                warnings.append(
                    StockWarning(
                        item_id=item.id,
                        item_name=item.name,
                        stock=new_stock,
                        reorder_level=item.reorder_level,
                    )
                )

        write_audit_log(
            conn,
            "COMMIT",
            {
                "transaction_id": tx_id,
                "type": tx_type,
                "customer_id": customer_id,
                "total_amount": total_amount,
                "line_count": len(parsed_lines),
            },
            timestamp=now,
        )
        return TransactionResult(
            transaction=get_transaction(conn, tx_id),
            low_stock_warnings=tuple(warnings),
        )


def record_credit_sale(
    conn: sqlite3.Connection,
    *,
    customer_id: int,
    lines: Sequence[LineItemInput],
    source_text: str = "",
    confirmed_at: str | None = None,
) -> TransactionResult:
    """Record a confirmed credit (udhaar) sale using catalogue prices."""
    if customer_id is None:
        raise ValidationError("credit_sale requires a customer_id.")
    return _record_sale(
        conn,
        tx_type="credit_sale",
        customer_id=customer_id,
        lines=lines,
        source_text=source_text,
        confirmed_at=confirmed_at,
    )


def record_cash_sale(
    conn: sqlite3.Connection,
    *,
    lines: Sequence[LineItemInput],
    customer_id: int | None = None,
    source_text: str = "",
    confirmed_at: str | None = None,
) -> TransactionResult:
    """Record a confirmed cash sale using catalogue prices."""
    return _record_sale(
        conn,
        tx_type="cash_sale",
        customer_id=customer_id,
        lines=lines,
        source_text=source_text,
        confirmed_at=confirmed_at,
    )


def record_payment(
    conn: sqlite3.Connection,
    *,
    customer_id: int,
    amount: int,
    source_text: str = "",
    confirmed_at: str | None = None,
) -> TransactionResult:
    """Record a confirmed customer udhaar payment in integer rupees."""
    valid_amount = require_int_money(amount, "amount", allow_zero=False)

    with transaction(conn):
        get_customer(conn, customer_id)
        tx_id, now = _insert_transaction_header(
            conn,
            tx_type="payment_received",
            customer_id=customer_id,
            total_amount=valid_amount,
            reverses_id=None,
            source_text=source_text,
            confirmed_at=confirmed_at,
        )
        write_audit_log(
            conn,
            "COMMIT",
            {
                "transaction_id": tx_id,
                "type": "payment_received",
                "customer_id": customer_id,
                "total_amount": valid_amount,
            },
            timestamp=now,
        )
        return TransactionResult(transaction=get_transaction(conn, tx_id))


def record_stock_purchase(
    conn: sqlite3.Connection,
    *,
    lines: Sequence[PurchaseLineInput],
    source_text: str = "",
    confirmed_at: str | None = None,
) -> TransactionResult:
    """Record a confirmed stock purchase and increment item stock."""
    if not lines:
        raise ValidationError("Stock purchase must contain at least one line item.")

    with transaction(conn):
        parsed_lines: list[tuple[Item, Decimal, int, int]] = []
        added_by_item: dict[int, Decimal] = defaultdict(Decimal)
        items_by_id: dict[int, Item] = {}

        for line in lines:
            qty = parse_decimal(line.quantity, "quantity", allow_zero=False)
            unit_cost = require_int_money(
                line.unit_cost, "unit_cost", allow_zero=True
            )
            item = items_by_id.get(line.item_id)
            if item is None:
                item = get_item(conn, line.item_id)
                items_by_id[line.item_id] = item
            added_by_item[line.item_id] += qty
            line_total = compute_line_total(qty, unit_cost)
            parsed_lines.append((item, qty, unit_cost, line_total))

        total_amount = sum(line_total for _, _, _, line_total in parsed_lines)
        tx_id, now = _insert_transaction_header(
            conn,
            tx_type="stock_purchase",
            customer_id=None,
            total_amount=total_amount,
            reverses_id=None,
            source_text=source_text,
            confirmed_at=confirmed_at,
        )

        for item, qty, unit_cost, line_total in parsed_lines:
            conn.execute(
                """
                INSERT INTO transaction_lines (
                    transaction_id, item_id, quantity, unit_price, line_total
                )
                VALUES (?, ?, ?, ?, ?);
                """,
                (tx_id, item.id, decimal_to_db(qty), unit_cost, line_total),
            )

        for item_id, added_qty in added_by_item.items():
            new_stock = items_by_id[item_id].stock + added_qty
            conn.execute(
                "UPDATE items SET stock = ? WHERE id = ?;",
                (decimal_to_db(new_stock), item_id),
            )

        write_audit_log(
            conn,
            "COMMIT",
            {
                "transaction_id": tx_id,
                "type": "stock_purchase",
                "total_amount": total_amount,
                "line_count": len(parsed_lines),
            },
            timestamp=now,
        )
        return TransactionResult(transaction=get_transaction(conn, tx_id))


def undo_transaction(
    conn: sqlite3.Connection,
    transaction_id: int,
    *,
    source_text: str = "",
    confirmed_at: str | None = None,
) -> TransactionResult:
    """Reverse a specific non-reversed transaction via an append-only reversal entry."""
    with transaction(conn):
        original = get_transaction(conn, transaction_id)
        if original.type == "reversal":
            raise UndoError(
                f"Transaction {transaction_id} is already a reversal and cannot be undone."
            )

        existing_reversal = conn.execute(
            "SELECT id FROM transactions WHERE reverses_id = ?;",
            (transaction_id,),
        ).fetchone()
        if existing_reversal is not None:
            raise UndoError(
                f"Transaction {transaction_id} has already been reversed "
                f"(reversal transaction {int(existing_reversal['id'])})."
            )

        stock_deltas: dict[int, Decimal] = defaultdict(Decimal)
        if original.type in ("credit_sale", "cash_sale"):
            for line in original.lines:
                stock_deltas[line.item_id] += line.quantity
        elif original.type == "stock_purchase":
            for line in original.lines:
                stock_deltas[line.item_id] -= line.quantity

        items_to_update: dict[int, tuple[Item, Decimal]] = {}
        for item_id, delta in stock_deltas.items():
            item = get_item(conn, item_id)
            new_stock = item.stock + delta
            if new_stock < 0:
                raise UndoError(
                    f"Cannot undo stock_purchase {original.id}: item {item.name!r} "
                    f"only has {item.stock} in stock, so reversing {-delta} would "
                    "make stock negative (some stock has already been sold)."
                )
            items_to_update[item_id] = (item, new_stock)

        rev_id, now = _insert_transaction_header(
            conn,
            tx_type="reversal",
            customer_id=original.customer_id,
            total_amount=-original.total_amount,
            reverses_id=original.id,
            source_text=source_text,
            confirmed_at=confirmed_at,
        )

        for line in original.lines:
            conn.execute(
                """
                INSERT INTO transaction_lines (
                    transaction_id, item_id, quantity, unit_price, line_total
                )
                VALUES (?, ?, ?, ?, ?);
                """,
                (
                    rev_id,
                    line.item_id,
                    decimal_to_db(-line.quantity),
                    line.unit_price,
                    -line.line_total,
                ),
            )

        for item_id, (_, new_stock) in items_to_update.items():
            conn.execute(
                "UPDATE items SET stock = ? WHERE id = ?;",
                (decimal_to_db(new_stock), item_id),
            )

        write_audit_log(
            conn,
            "UNDO",
            {
                "reversal_transaction_id": rev_id,
                "reverses_id": original.id,
                "reversed_type": original.type,
                "reversed_total_amount": original.total_amount,
            },
            timestamp=now,
        )
        return TransactionResult(transaction=get_transaction(conn, rev_id))


def undo_last_transaction(
    conn: sqlite3.Connection,
    *,
    source_text: str = "",
    confirmed_at: str | None = None,
) -> TransactionResult:
    """Insert a reversal for the most recent non-reversed transaction."""
    with transaction(conn):
        row = conn.execute(
            """
            SELECT id
            FROM transactions
            WHERE type != 'reversal'
              AND id NOT IN (
                  SELECT reverses_id
                  FROM transactions
                  WHERE reverses_id IS NOT NULL
              )
            ORDER BY id DESC
            LIMIT 1;
            """
        ).fetchone()
        if row is None:
            raise UndoError("No non-reversed transaction available to undo.")
        return undo_transaction(
            conn,
            int(row["id"]),
            source_text=source_text,
            confirmed_at=confirmed_at,
        )
