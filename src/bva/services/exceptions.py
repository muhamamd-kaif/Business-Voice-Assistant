"""Domain exceptions for the BVA ledger and service layer."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bva.services.types import Proposal


class LedgerError(Exception):
    """Base error for ledger and service operations."""


class ValidationError(LedgerError):
    """Raised when input values violate domain or money/quantity rules."""


class NotFoundError(LedgerError):
    """Raised when an item, customer, transaction, or proposal cannot be found."""


class InsufficientStockError(LedgerError):
    """Raised when a sale requests more stock than currently available."""


class UndoError(LedgerError):
    """Raised when an undo/reversal cannot be performed safely."""


class ProposalError(LedgerError):
    """Base error for proposal lifecycle operations."""


class ProposalExpiredError(ProposalError):
    """Raised when attempting to act on an expired proposal."""


class ProposalStateError(ProposalError):
    """Raised when a proposal has already been confirmed or cancelled."""


class ProposalStaleError(ProposalError):
    """Raised when catalogue prices changed between proposal creation and confirmation."""

    def __init__(self, message: str, fresh_proposal: Proposal) -> None:
        super().__init__(message)
        self.fresh_proposal = fresh_proposal
