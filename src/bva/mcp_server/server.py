"""FastMCP server exposing the 10 BVA service tools over stdio/MCP."""

from __future__ import annotations

import os
from contextlib import closing
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from bva.db import connect, init_db
from bva.mcp_server.tools import (
    SHARED_PROPOSAL_STORE,
    SHARED_UNDO_STORE,
    UndoProposalStore,
    find_customer as tool_find_customer,
    find_item as tool_find_item,
    get_balance as tool_get_balance,
    get_daily_summary as tool_get_daily_summary,
    get_stock as tool_get_stock,
    record_cash_sale as tool_record_cash_sale,
    record_credit_sale as tool_record_credit_sale,
    record_payment as tool_record_payment,
    record_stock_purchase as tool_record_stock_purchase,
    undo_last as tool_undo_last,
)
from bva.services import ProposalStore


def create_mcp_server(
    *,
    db_path: Path | None = None,
    store: ProposalStore = SHARED_PROPOSAL_STORE,
    undo_store: UndoProposalStore = SHARED_UNDO_STORE,
) -> MCPServer:
    """Create and configure the MCPServer with all 10 BVA tools."""
    resolved_db = db_path or Path(os.environ.get("BVA_DB_PATH", "bva.db"))
    mcp = MCPServer("bva-ledger")

    def _open_conn():
        conn = connect(resolved_db)
        init_db(conn)
        return closing(conn)

    @mcp.tool()
    def record_credit_sale(
        customer_id: int,
        lines: list[dict[str, Any]],
        source_text: str = "",
    ) -> dict[str, Any]:
        """Propose a credit (udhaar) sale for a customer without committing."""
        with _open_conn() as conn:
            return tool_record_credit_sale(
                conn, store, customer_id=customer_id, lines=lines, source_text=source_text
            )

    @mcp.tool()
    def record_cash_sale(
        lines: list[dict[str, Any]],
        customer_id: int | None = None,
        source_text: str = "",
    ) -> dict[str, Any]:
        """Propose a cash sale without committing."""
        with _open_conn() as conn:
            return tool_record_cash_sale(
                conn, store, lines=lines, customer_id=customer_id, source_text=source_text
            )

    @mcp.tool()
    def record_payment(
        customer_id: int,
        amount: int,
        source_text: str = "",
    ) -> dict[str, Any]:
        """Propose recording a customer payment in whole rupees without committing."""
        with _open_conn() as conn:
            return tool_record_payment(
                conn, store, customer_id=customer_id, amount=amount, source_text=source_text
            )

    @mcp.tool()
    def record_stock_purchase(
        lines: list[dict[str, Any]],
        source_text: str = "",
    ) -> dict[str, Any]:
        """Propose a stock purchase without committing."""
        with _open_conn() as conn:
            return tool_record_stock_purchase(
                conn, store, lines=lines, source_text=source_text
            )

    @mcp.tool()
    def get_balance(customer_id: int) -> dict[str, Any]:
        """Get a customer's current udhaar balance."""
        with _open_conn() as conn:
            return tool_get_balance(conn, customer_id=customer_id)

    @mcp.tool()
    def get_stock(item_id: int) -> dict[str, Any]:
        """Get an item's current stock and catalogue price."""
        with _open_conn() as conn:
            return tool_get_stock(conn, item_id=item_id)

    @mcp.tool()
    def get_daily_summary(target_date: str | None = None) -> dict[str, Any]:
        """Get daily sales, cash, credit, and payments summary."""
        with _open_conn() as conn:
            return tool_get_daily_summary(conn, target_date=target_date)

    @mcp.tool()
    def undo_last(source_text: str = "undo") -> dict[str, Any]:
        """Create a pending UndoProposal without reversing any transaction."""
        return tool_undo_last(undo_store, source_text=source_text)

    @mcp.tool()
    def find_customer(query: str) -> dict[str, Any]:
        """Fuzzy-search for a customer by name or alias."""
        with _open_conn() as conn:
            return tool_find_customer(conn, query=query)

    @mcp.tool()
    def find_item(query: str) -> dict[str, Any]:
        """Fuzzy-search for a catalogue item by name or alias."""
        with _open_conn() as conn:
            return tool_find_item(conn, query=query)

    return mcp


def main() -> None:
    """Run the BVA FastMCP server."""
    create_mcp_server().run()


if __name__ == "__main__":
    main()
