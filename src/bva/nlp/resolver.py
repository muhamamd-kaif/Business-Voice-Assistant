"""Fuzzy entity resolution for customers and items using RapidFuzz."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from rapidfuzz import fuzz

from bva.services import list_customers, list_items

EntityMatchStatus = Literal["exact", "fuzzy", "ambiguous", "not_found"]

DEFAULT_FUZZY_THRESHOLD = 72.0
DEFAULT_AMBIGUITY_MARGIN = 10.0


@dataclass(frozen=True, slots=True)
class EntityCandidate:
    """Single candidate customer or item scored against a query."""

    id: int
    name: str
    score: float
    matched_term: str


@dataclass(frozen=True, slots=True)
class ResolutionResult:
    """Outcome of resolving a customer or item name against the catalogue."""

    query: str
    status: EntityMatchStatus
    match: EntityCandidate | None
    candidates: tuple[EntityCandidate, ...]
    score: float


def _score_term(query_cf: str, term: str) -> tuple[float, bool]:
    term_cf = " ".join(term.strip().casefold().split())
    if not term_cf:
        return 0.0, False
    if query_cf == term_cf:
        return 100.0, True

    if len(query_cf) >= 2 and query_cf in term_cf.split():
        return 92.0, False

    ratio_score = float(fuzz.ratio(query_cf, term_cf))
    token_sort_score = float(fuzz.token_sort_ratio(query_cf, term_cf)) * 0.95
    return round(max(ratio_score, token_sort_score), 2), False


def _resolve_entities(
    query: str,
    entities: Sequence[tuple[int, str, Sequence[str]]],
    *,
    fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD,
    ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
) -> ResolutionResult:
    query_cf = " ".join(query.strip().casefold().split())
    if not query_cf or not entities:
        return ResolutionResult(
            query=query,
            status="not_found",
            match=None,
            candidates=(),
            score=0.0,
        )

    exact_matches: list[EntityCandidate] = []
    scored_candidates: list[EntityCandidate] = []

    for entity_id, canonical_name, aliases in entities:
        terms = [canonical_name, *aliases]
        best_score = -1.0
        best_term = canonical_name
        is_exact = False

        for term in terms:
            score, term_exact = _score_term(query_cf, term)
            if term_exact:
                is_exact = True
            if score > best_score:
                best_score = score
                best_term = term

        candidate = EntityCandidate(
            id=entity_id,
            name=canonical_name,
            score=best_score,
            matched_term=best_term,
        )
        scored_candidates.append(candidate)
        if is_exact:
            exact_matches.append(candidate)

    if len(exact_matches) == 1:
        winner = exact_matches[0]
        return ResolutionResult(
            query=query,
            status="exact",
            match=winner,
            candidates=(winner,),
            score=winner.score,
        )

    if len(exact_matches) > 1:
        return ResolutionResult(
            query=query,
            status="ambiguous",
            match=None,
            candidates=tuple(exact_matches),
            score=100.0,
        )

    scored_candidates.sort(key=lambda c: (-c.score, c.id))
    above_threshold = [c for c in scored_candidates if c.score >= fuzzy_threshold]
    if not above_threshold:
        best_seen = scored_candidates[0].score if scored_candidates else 0.0
        return ResolutionResult(
            query=query,
            status="not_found",
            match=None,
            candidates=(),
            score=best_seen,
        )

    top_score = above_threshold[0].score
    if len(above_threshold) >= 2 and (top_score - above_threshold[1].score) <= ambiguity_margin:
        ambiguous = tuple(
            c for c in above_threshold if (top_score - c.score) <= ambiguity_margin
        )
        return ResolutionResult(
            query=query,
            status="ambiguous",
            match=None,
            candidates=ambiguous,
            score=top_score,
        )

    winner = above_threshold[0]
    return ResolutionResult(
        query=query,
        status="fuzzy",
        match=winner,
        candidates=(winner,),
        score=winner.score,
    )


def resolve_customer(
    conn: sqlite3.Connection,
    name: str,
    *,
    fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD,
    ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
) -> ResolutionResult:
    """Resolve a customer name against database customers and aliases using RapidFuzz."""
    customers = list_customers(conn)
    entities = [(c.id, c.name, c.aliases) for c in customers]
    return _resolve_entities(
        name,
        entities,
        fuzzy_threshold=fuzzy_threshold,
        ambiguity_margin=ambiguity_margin,
    )


def resolve_item(
    conn: sqlite3.Connection,
    name: str,
    *,
    fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD,
    ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN,
) -> ResolutionResult:
    """Resolve an item name against database items and aliases using RapidFuzz."""
    items = list_items(conn)
    entities = [(item.id, item.name, item.aliases) for item in items]
    return _resolve_entities(
        name,
        entities,
        fuzzy_threshold=fuzzy_threshold,
        ambiguity_margin=ambiguity_margin,
    )
