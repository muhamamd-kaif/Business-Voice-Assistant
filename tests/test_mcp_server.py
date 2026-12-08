"""Offline unit tests for Phase 4a MCP tools (service-layer only, no raw SQL, no commits without confirm)."""

from __future__ import annotations

import ast
import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest

from bva.mcp_server.server import create_mcp_server
from bva.mcp_server.tools import (
    SHARED_PROPOSAL_STORE,
    SHARED_UNDO_STORE,
    TOOL_SCHEMAS,
    UndoProposal,
    UndoProposalStore,
    cancel_undo_proposal,
    confirm_undo_proposal,
    find_customer,
    find_item,
    get_balance,
    get_daily_summary,
    get_stock,
    record_cash_sale,
    record_credit_sale,
    record_payment,
    record_stock_purchase,
    undo_last,
)
from bva.services import (
    ProposalStore,
    ValidationError,
    add_customer,
    add_item,
    confirm_proposal,
    get_customer_balance,
    get_item_stock,
)


@pytest.fixture
def mcp_conn(db_conn: sqlite3.Connection) -> sqlite3.Connection:
    """Populate a temporary DB with representative items and customers."""
    add_item(
        db_conn,
        name="chawal",
        aliases=["rice", "basmati"],
        unit="kg",
        price=280,
        stock=50,
        reorder_level=10,
    )
    add_item(
        db_conn,
        name="anday",
        aliases=["eggs"],
        unit="dozen",
        price=360,
        stock=20,
        reorder_level=5,
    )
    add_customer(db_conn, name="Ali Raza", aliases=["Ali"])
    add_customer(db_conn, name="Bilal Ahmed", aliases=["Bilal"])
    return db_conn


def test_tools_module_has_no_raw_sql() -> None:
    src = Path(__file__).resolve().parent.parent / "src" / "bva" / "mcp_server" / "tools.py"
    text = src.read_text(encoding="utf-8")
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr != "execute", "tools.py must call services, never raw SQL"
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            upper = node.value.upper()
            assert "SELECT " not in upper
            assert "INSERT " not in upper
            assert "UPDATE " not in upper
            assert "DELETE " not in upper


def test_all_10_tool_schemas_are_defined() -> None:
    names = {t["function"]["name"] for t in TOOL_SCHEMAS}
    assert names == {
        "record_credit_sale",
        "record_cash_sale",
        "record_payment",
        "record_stock_purchase",
        "get_balance",
        "get_stock",
        "get_daily_summary",
        "undo_last",
        "find_customer",
        "find_item",
    }


def test_write_tools_create_proposals_and_never_commit_without_confirm(
    mcp_conn: sqlite3.Connection,
) -> None:
    store = ProposalStore()
    tx_before = mcp_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]

    # 1. Credit sale proposal
    credit_prop = record_credit_sale(
        mcp_conn,
        store,
        customer_id=1,
        lines=[{"item_id": 1, "quantity": 2}],
        source_text="Ali ko 2 kg chawal udhaar",
    )
    assert credit_prop["status"] == "pending"
    assert credit_prop["requires_confirmation"] is True
    assert credit_prop["total_amount"] == 560
    assert mcp_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == tx_before

    # 2. Cash sale proposal
    cash_prop = record_cash_sale(
        mcp_conn,
        store,
        lines=[{"item_id": 2, "quantity": 1}],
        source_text="1 dozen anday cash",
    )
    assert cash_prop["status"] == "pending"
    assert cash_prop["total_amount"] == 360
    assert mcp_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == tx_before

    # 3. Payment proposal
    pay_prop = record_payment(
        mcp_conn,
        store,
        customer_id=1,
        amount=300,
        source_text="Ali ne 300 diye",
    )
    assert pay_prop["status"] == "pending"
    assert pay_prop["total_amount"] == 300
    assert mcp_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == tx_before

    # 4. Stock purchase proposal
    purch_prop = record_stock_purchase(
        mcp_conn,
        store,
        lines=[{"item_id": 1, "quantity": 10, "unit_cost": 240}],
        source_text="10 kg chawal khareeda",
    )
    assert purch_prop["status"] == "pending"
    assert purch_prop["total_amount"] == 2400
    assert mcp_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == tx_before

    # Confirming credit_sale commits via Phase 2 confirm_proposal
    confirm_proposal(mcp_conn, store, credit_prop["proposal_id"])
    assert mcp_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == 1
    assert get_customer_balance(mcp_conn, 1) == 560
    assert get_item_stock(mcp_conn, 1) == Decimal("48")


def test_undo_last_uses_separate_pending_undo_proposal_and_commits_only_on_confirm(
    mcp_conn: sqlite3.Connection,
) -> None:
    store = ProposalStore()
    undo_store = UndoProposalStore()

    # Commit one credit sale first
    prop = record_credit_sale(
        mcp_conn, store, customer_id=1, lines=[{"item_id": 1, "quantity": 2}]
    )
    confirm_proposal(mcp_conn, store, prop["proposal_id"])
    assert get_customer_balance(mcp_conn, 1) == 560

    # undo_last creates a pending UndoProposal; ledger is untouched
    pending = undo_last(undo_store, source_text="undo")
    assert pending["status"] == "pending"
    assert pending["requires_confirmation"] is True
    assert isinstance(undo_store.get(pending["proposal_id"]), UndoProposal)
    assert get_customer_balance(mcp_conn, 1) == 560
    assert mcp_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == 1

    # Cancel does not touch ledger
    cancelled = cancel_undo_proposal(undo_store, pending["proposal_id"])
    assert cancelled.status == "cancelled"
    assert get_customer_balance(mcp_conn, 1) == 560

    # New undo proposal + explicit confirm reverses the transaction
    pending2 = undo_last(undo_store, source_text="undo")
    tx_res = confirm_undo_proposal(mcp_conn, undo_store, pending2["proposal_id"])
    assert tx_res.transaction.type == "reversal"
    assert get_customer_balance(mcp_conn, 1) == 0
    assert get_item_stock(mcp_conn, 1) == Decimal("50")


def test_read_tools_and_shared_store_identity(mcp_conn: sqlite3.Connection) -> None:
    assert isinstance(SHARED_PROPOSAL_STORE, ProposalStore)
    assert isinstance(SHARED_UNDO_STORE, UndoProposalStore)

    cust = find_customer(mcp_conn, query="Ali")
    assert cust["status"] == "exact"
    assert cust["match"]["name"] == "Ali Raza"

    item = find_item(mcp_conn, query="basmati")
    assert item["status"] == "exact"
    assert item["match"]["name"] == "chawal"

    bal = get_balance(mcp_conn, customer_id=1)
    assert bal == {"customer_id": 1, "name": "Ali Raza", "balance": 0}

    stk = get_stock(mcp_conn, item_id=1)
    assert stk["name"] == "chawal"
    assert stk["price"] == 280
    assert stk["stock"] == "50"

    summary = get_daily_summary(mcp_conn)
    assert summary["total_sales"] == 0
    assert summary["transaction_count"] == 0

    with pytest.raises(ValidationError):
        record_payment(mcp_conn, SHARED_PROPOSAL_STORE, customer_id=1, amount=10.5)  # type: ignore[arg-type]


def test_fastmcp_server_registers_all_10_tools(tmp_path: Path) -> None:
    mcp = create_mcp_server(db_path=tmp_path / "mcp_test.db")
    registered = set(mcp._tool_manager._tools.keys())
    assert registered == {
        "record_credit_sale",
        "record_cash_sale",
        "record_payment",
        "record_stock_purchase",
        "get_balance",
        "get_stock",
        "get_daily_summary",
        "undo_last",
        "find_customer",
        "find_item",
    }
