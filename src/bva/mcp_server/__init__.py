"""Phase 4a MCP server tools over the existing service layer."""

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

__all__ = [
    "SHARED_PROPOSAL_STORE",
    "SHARED_UNDO_STORE",
    "TOOL_SCHEMAS",
    "UndoProposal",
    "UndoProposalStore",
    "cancel_undo_proposal",
    "confirm_undo_proposal",
    "create_mcp_server",
    "find_customer",
    "find_item",
    "get_balance",
    "get_daily_summary",
    "get_stock",
    "record_cash_sale",
    "record_credit_sale",
    "record_payment",
    "record_stock_purchase",
    "undo_last",
]
