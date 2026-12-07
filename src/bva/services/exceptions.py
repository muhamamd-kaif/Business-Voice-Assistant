"""Domain exceptions for the BVA ledger and service layer."""


class LedgerError(Exception):
    """Base error for ledger and service operations."""


class ValidationError(LedgerError):
    """Raised when input values violate domain or money/quantity rules."""


class NotFoundError(LedgerError):
    """Raised when an item, customer, or transaction cannot be found."""


class InsufficientStockError(LedgerError):
    """Raised when a sale requests more stock than currently available."""


class UndoError(LedgerError):
    """Raised when an undo/reversal cannot be performed safely."""
