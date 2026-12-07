"""Natural language normalisation, fuzzy entity resolution, and rule-based parsing."""

from bva.nlp.normaliser import normalise
from bva.nlp.parser import (
    ParsedCommand,
    ParsedItemSlot,
    parse_command,
    proposal_from_parsed,
)
from bva.nlp.resolver import (
    EntityCandidate,
    ResolutionResult,
    resolve_customer,
    resolve_item,
)

__all__ = [
    "EntityCandidate",
    "ParsedCommand",
    "ParsedItemSlot",
    "ResolutionResult",
    "normalise",
    "parse_command",
    "proposal_from_parsed",
    "resolve_customer",
    "resolve_item",
]
