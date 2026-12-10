"""Pure-Python UI handlers (no Streamlit imports) for Phase 5."""

from __future__ import annotations

import base64
import json
import math
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from difflib import SequenceMatcher
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError as PydanticValidationError

from bva.agent import run_agent
from bva.asr import MAX_AUDIO_BYTES, Transcriber, build_shop_glossary
from bva.llm import LLMClient, parse_command_hybrid
from bva.mcp_server.tools import (
    UndoProposal,
    UndoProposalStore,
    cancel_undo_proposal,
    confirm_undo_proposal,
)
from bva.nlp.parser import WRITE_INTENTS, ParsedCommand, proposal_from_parsed
from bva.nlp.resolver import resolve_customer, resolve_item
from bva.services import (
    ConfirmProposalResult,
    Customer,
    Item,
    LedgerError,
    NotFoundError,
    Proposal,
    ProposalLine,
    ProposalStore,
    StockWarning,
    Transaction,
    TransactionLine,
    TransactionResult,
    add_item,
    cancel_proposal,
    confirm_proposal,
    delete_or_archive_item,
    find_exact_or_alias_customers,
    get_customer,
    get_customer_balance,
    get_daily_summary,
    get_item,
    get_transaction,
    list_customers,
    list_items,
    list_transactions_between,
    search_customers,
    search_items,
    undo_last_transaction,
    update_item_stock,
)
from bva.ui.remote import RemoteAPIClient, RemoteAPIError


@dataclass(frozen=True, slots=True)
class TranscribeUIResult:
    """Outcome of transcribing a shopkeeper voice recording."""

    ok: bool
    transcript: str = ""
    error: str | None = None


@dataclass(frozen=True, slots=True)
class DecodedAudioPayload:
    """Validated audio bytes and filename decoded from the browser mic recorder component."""

    ok: bool
    audio_bytes: bytes = b""
    filename: str = ""
    mime_type: str = ""
    duration: float = 0.0
    error: str | None = None


@dataclass(frozen=True, slots=True)
class CustomerDisambiguationCandidate:
    """Existing customer option shown when disambiguating duplicate/existing names."""

    customer_id: int
    name: str
    phone: str | None
    balance: int


@dataclass(frozen=True, slots=True)
class CustomerDisambiguation:
    """Pending choice between existing matching customers or creating a new customer."""

    spoken_name: str
    candidates: tuple[CustomerDisambiguationCandidate, ...]
    tx_type: Literal["credit_sale"] = "credit_sale"


@dataclass(frozen=True, slots=True)
class StockActionUIResult:
    """Outcome of adding, updating, or deleting/archiving a stock item in the Stock tab."""

    ok: bool
    message: str = ""
    error: str | None = None
    action: Literal["added", "updated", "deleted", "archived"] | None = None


@dataclass(frozen=True, slots=True)
class ProcessUIResult:
    """Outcome of processing one shopkeeper command in the UI."""

    parsed: ParsedCommand
    source: Literal["rules", "llm"]
    proposal: Proposal | None = None
    undo_proposal: UndoProposal | None = None
    answer: str | None = None
    error: str | None = None
    used_fallback: bool = False
    customer_disambiguation: CustomerDisambiguation | None = None


@dataclass(frozen=True, slots=True)
class ConfirmUIResult:
    """Outcome of confirming a pending proposal."""

    ok: bool
    result: ConfirmProposalResult | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class CancelUIResult:
    """Outcome of cancelling a pending proposal."""

    ok: bool
    proposal: Proposal | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class UndoUIResult:
    """Outcome of executing undo_last_transaction."""

    ok: bool
    result: TransactionResult | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class CustomerBalanceRow:
    """Display row for the Balances tab."""

    customer_id: int
    name: str
    phone: str | None
    balance: int


@dataclass(frozen=True, slots=True)
class StockItemRow:
    """Display row for the Stock tab."""

    item_id: int
    name: str
    unit: str
    price: int
    stock: Decimal
    reorder_level: Decimal
    is_low_stock: bool


@dataclass(frozen=True, slots=True)
class CustomerLedgerEntryRow:
    """Display row for a customer's ledger history in the Balances tab."""

    transaction_id: int
    date_str: str
    description: str
    amount: int
    running_balance: int
    tx_type: str


@dataclass(frozen=True, slots=True)
class CollectionEntryRow:
    """Display row for a cash entry in the Today's Collection tab."""

    transaction_id: int
    time_str: str
    customer_name: str
    description: str
    amount: int
    tx_type: str


@dataclass(frozen=True, slots=True)
class TodaysCollectionView:
    """Summary and itemized entries for the Today's Collection tab."""

    date: str
    total_collection: int
    cash_sales: int
    payments_received: int
    has_reversal_today: bool
    entries: tuple[CollectionEntryRow, ...]


@dataclass(frozen=True, slots=True)
class FuzzySuggestion:
    """Confirmed-only fuzzy correction suggestion for a token in a command."""

    token: str
    entity_kind: Literal["customer", "item"]
    candidates: tuple[str, ...]
    score: float


@dataclass(frozen=True, slots=True)
class CorrectionResult:
    """Outcome of LLM-proposed spelling corrections (suggestions only, never auto-applied)."""

    corrections: tuple[tuple[str, str, str], ...] = ()
    error: str | None = None


@dataclass(frozen=True, slots=True)
class RewriteChange:
    """Single visible word/unit change performed by rewrite_command."""

    from_word: str
    to_word: str
    reason: str


@dataclass(frozen=True, slots=True)
class RewriteResult:
    """Outcome of one-call LLM command rewrite with visible changes and unknown words."""

    original_text: str
    corrected_text: str
    changes: tuple[RewriteChange, ...] = ()
    unknown_words: tuple[str, ...] = ()
    error: str | None = None


class _LLMCorrectionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    from_word: str
    to_word: str
    reason: str = ""


class _LLMCorrectionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    corrections: list[_LLMCorrectionItem] = []


class _LLMRewritePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    corrected_text: str
    changes: list[Any] = []
    unknown_words: list[str] = []


_REWRITE_SYSTEM_PROMPT = (
    "You are a Roman-Urdu voice-transcript correction assistant for a Pakistani kiryana shop.\n"
    "Rules:\n"
    "1. Rewrite the command into a corrected form in one call, fixing obvious transcription errors "
    "for customer and item names using ONLY the provided catalogue names.\n"
    "2. Never change any numbers or quantities.\n"
    "3. Do not insert a unit where none was spoken. Only change a spoken unit if the matched catalogue "
    "item has a single different catalogue unit.\n"
    "4. Every word in corrected_text must be from the provided catalogue names/units or a common Roman-Urdu word kept as spoken.\n"
    "5. Leave any unknown customer or item word unchanged in corrected_text and include it in unknown_words.\n"
    "6. Never output prices, rates, totals, or stock.\n"
    "7. Return JSON only matching: "
    '{"corrected_text": "...", "unknown_words": ["..."]}.'
)

_UNIT_CANONICAL: dict[str, str] = {
    "kilo": "kg",
    "kilogram": "kg",
    "kg": "kg",
    "kgs": "kg",
    "gram": "gram",
    "gm": "gram",
    "g": "gram",
    "litre": "litre",
    "liter": "litre",
    "ltr": "litre",
    "ml": "ml",
    "dozen": "dozen",
    "darjan": "dozen",
    "packet": "packet",
    "pack": "packet",
    "pkt": "packet",
    "pkts": "packet",
    "piece": "piece",
    "pcs": "piece",
    "seer": "seer",
}


_CORRECTION_SYSTEM_PROMPT = (
    "You are a spelling-correction assistant for Pakistani kiryana shop voice transcripts.\n"
    "Rules:\n"
    "1. Only correct obvious transcription errors of Roman-Urdu words.\n"
    "2. Never change numbers, units, or quantities.\n"
    "3. Never add or remove words.\n"
    "4. Only propose a to_word that appears verbatim in the provided catalogue_names list.\n"
    "5. Never output prices, totals, or stock values.\n"
    "6. Return JSON only matching: "
    '{"corrections": [{"from_word": "...", "to_word": "...", "reason": "..."}]}. '
    'If no correction is needed, return {"corrections": []}.'
)

_UNIT_WORDS: frozenset[str] = frozenset(
    {
        "kilo",
        "kilogram",
        "kg",
        "kgs",
        "gram",
        "gm",
        "g",
        "litre",
        "liter",
        "ltr",
        "ml",
        "dozen",
        "darjan",
        "packet",
        "pack",
        "pkt",
        "pkts",
        "piece",
        "pcs",
        "seer",
    }
)

_NUMBER_WORDS: frozenset[str] = frozenset(
    {
        "adha",
        "paav",
        "pao",
        "sawa",
        "dedh",
        "dhai",
        "sadhe",
        "paune",
        "ek",
        "do",
        "teen",
        "char",
        "paanch",
        "che",
        "saat",
        "aath",
        "nau",
        "das",
        "bees",
        "sau",
        "hazar",
    }
)

_NUMERIC_RE = re.compile(r"^\d+(?:\.\d+)?$")


_PKT = timezone(timedelta(hours=5), name="PKT")

_FUZZY_STOPWORDS: frozenset[str] = frozenset(
    {
        # Postpositions / conjunctions / pronouns
        "ko",
        "ka",
        "ke",
        "ki",
        "k",
        "ky",
        "mein",
        "may",
        "me",
        "main",
        "mai",
        "aur",
        "or",
        "and",
        "se",
        "ne",
        "par",
        "pe",
        "per",
        "ye",
        "yeh",
        "wo",
        "woh",
        "mera",
        "meri",
        "apna",
        # Payment / intent cues
        "cash",
        "naqad",
        "nakad",
        "udhaar",
        "udhar",
        "credit",
        "khate",
        "khatay",
        "khaatay",
        "khata",
        "naam",
        "paid",
        "payment",
        "wasool",
        "wusool",
        "jama",
        "stock",
        "balance",
        "hisab",
        "summary",
        "daily",
        "total",
        "sale",
        "sales",
        "purchase",
        "undo",
        "wapis",
        "cancel",
        # Units
        "kilo",
        "kilogram",
        "kg",
        "kgs",
        "gram",
        "gm",
        "g",
        "litre",
        "liter",
        "ltr",
        "ml",
        "dozen",
        "darjan",
        "packet",
        "pack",
        "pkt",
        "pkts",
        "piece",
        "pcs",
        "seer",
        # Verbs / auxiliaries
        "do",
        "de",
        "dena",
        "dein",
        "diya",
        "diye",
        "likh",
        "likho",
        "lo",
        "le",
        "lena",
        "liya",
        "liye",
        "kar",
        "karo",
        "kardo",
        "hai",
        "hain",
        "tha",
        "the",
        "thi",
        "ho",
        "hua",
        "huwa",
        "hogya",
        "gaya",
        "gya",
        "bana",
        "banaya",
        "becha",
        "beche",
        "bech",
        "khareeda",
        "khareede",
        "khareed",
        "kharida",
        "kharide",
        "mile",
        "mila",
        "aaya",
        "daal",
        "add",
        # Questions / time / fillers / currency / numbers
        "kitna",
        "kitni",
        "kitne",
        "kya",
        "aaj",
        "kal",
        "haan",
        "nahi",
        "yr",
        "yaar",
        "bhai",
        "sahab",
        "zara",
        "acha",
        "rupay",
        "rupees",
        "rs",
        "pkr",
        "maal",
        "adha",
        "paav",
        "pao",
        "sawa",
        "dedh",
        "dhai",
        "sadhe",
        "paune",
        "ek",
        "teen",
        "char",
        "paanch",
        "che",
        "saat",
        "aath",
        "nau",
        "das",
        "bees",
        "sau",
        "hazar",
    }
)


_UNIT_WORD_PATTERN = (
    r"(?:kilo|kilogram|kgs|kg|gram|gm|g|litre|liter|ltr|ml|dozen|darjan|packet|pack|pkt|pkts|piece|pcs|seer)"
)
_ANSWER_UNIT_RE = re.compile(
    rf"^\s*(?:(\d+(?:\.\d+)?)\s+)?({_UNIT_WORD_PATTERN})\b",
    re.IGNORECASE,
)
_ORIG_UNIT_RE = re.compile(
    rf"\b(?:(\d+(?:\.\d+)?)\s+)?({_UNIT_WORD_PATTERN})\b",
    re.IGNORECASE,
)


def build_followup_phrase(original_text: str, answer_text: str) -> str:
    """Combine the original phrase and follow-up answer for stateless re-submission."""
    orig = original_text.strip()
    ans = answer_text.strip()
    if not orig:
        return ans
    if not ans:
        return orig

    unit_match = _ANSWER_UNIT_RE.match(ans)
    if unit_match:
        ans_qty, ans_unit = unit_match.group(1), unit_match.group(2)

        def _replace_unit(match: re.Match[str]) -> str:
            qty = ans_qty or match.group(1)
            return f"{qty} {ans_unit}" if qty else ans_unit

        updated, count = _ORIG_UNIT_RE.subn(_replace_unit, orig, count=1)
        if count > 0:
            return updated

    return f"{orig} {ans}"


def apply_word_replacement(command_text: str, target: str, replacement: str) -> str:
    """Replace target word/phrase in command_text (case-insensitive) without mutating inputs."""
    cleaned_target = target.strip()
    cleaned_replacement = replacement.strip()
    if not cleaned_target or not cleaned_replacement:
        return command_text
    pattern = re.compile(
        rf"(?<!\w){re.escape(cleaned_target)}(?!\w)",
        re.IGNORECASE,
    )
    updated, count = pattern.subn(cleaned_replacement, command_text, count=1)
    if count > 0:
        return updated
    return command_text


def build_resubmit_phrase(
    current_command_text: str,
    answer_text: str,
    *,
    item_name: str | None = None,
) -> str:
    """Build re-submit phrase from the current command box text.

    When ``item_name`` is provided and ``answer_text`` is a unit answer (e.g.
    ``"2 litre"``), only the unit immediately associated with that item is
    replaced; otherwise delegates to ``build_followup_phrase``.
    """
    current = current_command_text.strip()
    ans = answer_text.strip()
    if not current:
        return ans
    if not ans:
        return current

    if item_name:
        unit_match = _ANSWER_UNIT_RE.match(ans)
        cleaned_item = item_name.strip()
        if unit_match and cleaned_item:
            ans_qty, ans_unit = unit_match.group(1), unit_match.group(2)
            # Match "<qty?> <unit> <item_name>"
            before_item_re = re.compile(
                rf"\b(?:(\d+(?:\.\d+)?)\s+)?({_UNIT_WORD_PATTERN})\b(\s+{re.escape(cleaned_item)}\b)",
                re.IGNORECASE,
            )

            def _replace_before(match: re.Match[str]) -> str:
                qty = ans_qty or match.group(1)
                unit_part = f"{qty} {ans_unit}" if qty else ans_unit
                return f"{unit_part}{match.group(3)}"

            updated, count = before_item_re.subn(_replace_before, current, count=1)
            if count > 0:
                return updated

            # Match "<item_name> <qty?> <unit>"
            after_item_re = re.compile(
                rf"(\b{re.escape(cleaned_item)}\s+)(?:(\d+(?:\.\d+)?)\s+)?({_UNIT_WORD_PATTERN})\b",
                re.IGNORECASE,
            )

            def _replace_after(match: re.Match[str]) -> str:
                qty = ans_qty or match.group(2)
                unit_part = f"{qty} {ans_unit}" if qty else ans_unit
                return f"{match.group(1)}{unit_part}"

            updated, count = after_item_re.subn(_replace_after, current, count=1)
            if count > 0:
                return updated

    return build_followup_phrase(current, ans)


def find_fuzzy_suggestions(
    conn: sqlite3.Connection,
    command_text: str,
    *,
    threshold: float = 80.0,
) -> list[FuzzySuggestion]:
    """Return confirmed-only fuzzy correction suggestions for unknown words in command_text.

    Skips stopwords, numeric tokens, and tokens already exact-matched against
    known customer or item names/aliases (including 2-word exact entity names).
    Candidates are deduplicated; if both customers and items match the same
    token, two separate ``FuzzySuggestion`` entries (one per ``entity_kind``)
    are returned rather than a mixed list.
    """
    tokens = re.findall(r"[A-Za-z0-9]+", command_text)
    if not tokens:
        return []

    # Mark token indices already part of an exact 2-word customer or item name/alias
    exact_indices: set[int] = set()
    for i in range(len(tokens) - 1):
        bigram = f"{tokens[i]} {tokens[i + 1]}"
        if (
            resolve_customer(conn, bigram, fuzzy_threshold=threshold).status == "exact"
            or resolve_item(conn, bigram, fuzzy_threshold=threshold).status == "exact"
        ):
            exact_indices.add(i)
            exact_indices.add(i + 1)

    suggestions: list[FuzzySuggestion] = []
    seen_tokens: set[str] = set()

    for idx, token in enumerate(tokens):
        if idx in exact_indices:
            continue
        token_cf = token.casefold()
        if (
            len(token_cf) < 2
            or token_cf.isdigit()
            or token_cf in _FUZZY_STOPWORDS
            or token_cf in seen_tokens
        ):
            continue
        seen_tokens.add(token_cf)

        cust_res = resolve_customer(conn, token, fuzzy_threshold=threshold)
        item_res = resolve_item(conn, token, fuzzy_threshold=threshold)

        # Skip if the token already matches a known customer or item exactly
        if cust_res.status == "exact" or item_res.status == "exact":
            continue

        for kind, res in (("customer", cust_res), ("item", item_res)):
            if res.status == "fuzzy" and res.match is not None and res.score >= threshold:
                deduped = tuple(dict.fromkeys([res.match.name]))
                suggestions.append(
                    FuzzySuggestion(
                        token=token,
                        entity_kind=kind,
                        candidates=deduped,
                        score=res.score,
                    )
                )
            elif res.status == "ambiguous" and res.candidates and res.score >= threshold:
                deduped = tuple(dict.fromkeys(c.name for c in res.candidates))
                suggestions.append(
                    FuzzySuggestion(
                        token=token,
                        entity_kind=kind,
                        candidates=deduped,
                        score=res.score,
                    )
                )

    return suggestions


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _is_number_or_unit(word: str) -> bool:
    tokens = re.findall(r"[A-Za-z0-9.]+", word.strip().casefold())
    if not tokens:
        return True
    for tok in tokens:
        if _NUMERIC_RE.match(tok) or tok in _NUMBER_WORDS or tok in _UNIT_WORDS:
            return True
    return False


def get_catalogue_names(conn: sqlite3.Connection) -> tuple[str, ...]:
    """Return deduplicated customer and item names/aliases via read-only services."""
    names: list[str] = []
    for cust in list_customers(conn):
        names.append(cust.name)
        names.extend(cust.aliases)
    for item in list_items(conn):
        names.append(item.name)
        names.extend(item.aliases)
    return tuple(dict.fromkeys(n.strip() for n in names if n and n.strip()))


def suggest_corrections(
    llm_client: LLMClient | None,
    command_text: str,
    catalogue_names: Sequence[str],
) -> CorrectionResult:
    """Ask the LLM for confirmed-only transcription corrections against catalogue_names.

    Validates LLM JSON strictly with Pydantic (extra='forbid'), enforces whole-word
    case-insensitive matching for ``from_word``, requires ``to_word`` to appear in
    ``catalogue_names``, rejects number/unit changes, and treats ``reason`` as
    display-only. Never raises: any failure returns empty corrections with ``error``.
    """
    if llm_client is None:
        return CorrectionResult(corrections=(), error="LLM client is not configured.")

    cleaned_cmd = command_text.strip()
    if not cleaned_cmd:
        return CorrectionResult(corrections=(), error=None)

    catalogue_by_cf: dict[str, str] = {}
    for name in catalogue_names:
        cleaned = name.strip()
        if cleaned and cleaned.casefold() not in catalogue_by_cf:
            catalogue_by_cf[cleaned.casefold()] = cleaned

    if not catalogue_by_cf:
        return CorrectionResult(corrections=(), error=None)

    user_prompt = json.dumps(
        {
            "command_text": cleaned_cmd,
            "catalogue_names": list(catalogue_by_cf.values()),
        },
        ensure_ascii=False,
    )

    try:
        complete_fn = getattr(llm_client, "complete_json", None) or llm_client.complete
        raw_response = complete_fn(_CORRECTION_SYSTEM_PROMPT, user_prompt)
    except Exception as exc:
        return CorrectionResult(corrections=(), error=str(exc))

    try:
        parsed_json = json.loads(_strip_json_fences(raw_response))
    except Exception as exc:
        return CorrectionResult(corrections=(), error=f"Invalid JSON from LLM: {exc}")

    try:
        payload = _LLMCorrectionPayload.model_validate(parsed_json)
    except PydanticValidationError as exc:
        return CorrectionResult(corrections=(), error=f"Invalid correction schema: {exc}")

    accepted: list[tuple[str, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for entry in payload.corrections:
        from_word = entry.from_word.strip()
        to_word_raw = entry.to_word.strip()
        reason = entry.reason.strip()

        if not from_word or not to_word_raw:
            continue
        if from_word.casefold() == to_word_raw.casefold():
            continue
        if _is_number_or_unit(from_word) or _is_number_or_unit(to_word_raw):
            continue

        canonical_to = catalogue_by_cf.get(to_word_raw.casefold())
        if canonical_to is None:
            continue

        # Whole-word, case-insensitive match required in command_text
        if not re.search(
            rf"(?<!\w){re.escape(from_word)}(?!\w)",
            cleaned_cmd,
            re.IGNORECASE,
        ):
            continue

        pair_key = (from_word.casefold(), canonical_to.casefold())
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)
        accepted.append((from_word, canonical_to, reason))

    return CorrectionResult(corrections=tuple(accepted), error=None)


def _extract_quantity_sequence(text: str) -> list[str]:
    """Extract ordered numeric tokens and Roman-Urdu number words from text."""
    seq: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9]+(?:\.[0-9]+)?", text.casefold()):
        if _NUMERIC_RE.match(tok):
            seq.append(format(Decimal(tok).normalize(), "f"))
        elif tok in _NUMBER_WORDS:
            seq.append(tok)
    return seq


def _canonical_unit(word: str) -> str | None:
    return _UNIT_CANONICAL.get(word.strip().casefold())


def _build_item_term_units(
    items: Sequence[Item],
) -> tuple[dict[str, set[str]], dict[str, str]]:
    """Map normalized catalogue item term -> (set of canonical units, canonical item name)."""
    term_units: dict[str, set[str]] = {}
    term_names: dict[str, str] = {}
    for item in items:
        canon_item_unit = _canonical_unit(item.unit) or item.unit.strip().casefold()
        for term in (item.name, *item.aliases):
            t_cf = " ".join(term.strip().casefold().split())
            if t_cf:
                term_units.setdefault(t_cf, set()).add(canon_item_unit)
                term_names.setdefault(t_cf, item.name)
    return term_units, term_names


def _matched_item_for_unit_span(
    text: str,
    start: int,
    end: int,
    items: Sequence[Item],
) -> str | None:
    """Return canonical item name if unit at text[start:end] pairs with an item whose sole unit matches."""
    unit_canon = _canonical_unit(text[start:end])
    if unit_canon is None:
        return None

    term_units, term_names = _build_item_term_units(items)
    sorted_terms = sorted(term_units, key=len, reverse=True)

    after = text[end:]
    for term_cf in sorted_terms:
        if re.search(rf"^\s+{re.escape(term_cf)}(?!\w)", after, re.IGNORECASE):
            return term_names[term_cf] if term_units[term_cf] == {unit_canon} else None

    before = text[:start]
    num_words_alt = "|".join(re.escape(w) for w in _NUMBER_WORDS)
    for term_cf in sorted_terms:
        if re.search(
            rf"(?<!\w){re.escape(term_cf)}\s+(?:(?:\d+(?:\.\d+)?|{num_words_alt})\s+)?$",
            before,
            re.IGNORECASE,
        ):
            return term_names[term_cf] if term_units[term_cf] == {unit_canon} else None

    return None


def _is_unit_valid_for_adjacent_item(
    corrected_text: str,
    unit_word: str,
    items: Sequence[Item],
) -> bool:
    """Return True if unit_word appears in corrected_text paired with a matching single-unit catalogue item."""
    if _canonical_unit(unit_word) is None:
        return False
    matches = list(
        re.finditer(rf"(?<!\w){re.escape(unit_word)}(?!\w)", corrected_text, re.IGNORECASE)
    )
    return bool(matches) and any(
        _matched_item_for_unit_span(corrected_text, m.start(), m.end(), items) is not None
        for m in matches
    )


def _is_valid_catalogue_unit_change(
    corrected_text: str,
    from_word: str,
    to_word: str,
    items: Sequence[Item],
) -> bool:
    """Allow a unit change (including synonym normalization like kilo -> kg) when paired item's sole unit matches."""
    from_canon = _canonical_unit(from_word)
    to_canon = _canonical_unit(to_word)
    if from_canon is None or to_canon is None:
        return False
    if re.search(rf"(?<!\w){re.escape(to_word)}(?!\w)", corrected_text, re.IGNORECASE):
        return _is_unit_valid_for_adjacent_item(corrected_text, to_word, items)
    if from_canon == to_canon:
        return _is_unit_valid_for_adjacent_item(corrected_text, from_word, items)
    return False


def _normalise_same_unit_synonyms(
    text: str,
    items: Sequence[Item],
) -> tuple[str, list[RewriteChange]]:
    """Normalise spoken unit synonyms to canonical unit only when adjacent to a number and matching item's sole unit."""
    num_words_alt = "|".join(re.escape(w) for w in _NUMBER_WORDS)
    num_before_re = re.compile(
        rf"(?:^|\s)(?:\d+(?:\.\d+)?|{num_words_alt})\s+$",
        re.IGNORECASE,
    )
    num_after_re = re.compile(
        rf"^\s+(?:\d+(?:\.\d+)?|{num_words_alt})(?!\w)",
        re.IGNORECASE,
    )
    replacements: list[tuple[int, int, str]] = []
    changes: list[RewriteChange] = []

    for m in re.finditer(r"[A-Za-z]+", text):
        unit_word = m.group(0)
        canon_unit = _canonical_unit(unit_word)
        if canon_unit is None or unit_word.casefold() == canon_unit.casefold():
            continue
        has_adjacent_number = bool(
            num_before_re.search(text[: m.start()]) or num_after_re.search(text[m.end() :])
        )
        if not has_adjacent_number:
            continue
        if _matched_item_for_unit_span(text, m.start(), m.end(), items) is None:
            continue
        replacements.append((m.start(), m.end(), canon_unit))
        changes.append(
            RewriteChange(
                from_word=unit_word,
                to_word=canon_unit,
                reason="same-unit normalisation",
            )
        )

    if not replacements:
        return text, []

    updated = text
    for start, end, canon_unit in reversed(replacements):
        updated = updated[:start] + canon_unit + updated[end:]
    return updated, changes


def _align_bucket_units(
    orig_bucket: Sequence[re.Match[str]],
    corr_bucket: Sequence[re.Match[str]],
) -> list[tuple[re.Match[str] | None, re.Match[str]]]:
    """Align orig_bucket (len m) to corr_bucket (len n, m <= n) without deleting any original unit."""
    m = len(orig_bucket)
    n = len(corr_bucket)
    inf = float("inf")
    dp = [[inf] * (n + 1) for _ in range(m + 1)]
    back: list[list[str]] = [[""] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = 0.0
    for j in range(1, n + 1):
        dp[0][j] = j * 1.0
        back[0][j] = "I"

    for i in range(1, m + 1):
        o_word = orig_bucket[i - 1].group(0)
        o_cf = o_word.casefold()
        o_canon = _canonical_unit(o_word)
        for j in range(i, n + 1):
            c_word = corr_bucket[j - 1].group(0)
            c_cf = c_word.casefold()
            if o_cf == c_cf:
                sub_cost = 0.0
            elif o_canon == _canonical_unit(c_word):
                sub_cost = 0.5
            else:
                sub_cost = 1.0

            match_total = dp[i - 1][j - 1] + sub_cost
            ins_total = dp[i][j - 1] + 1.0
            if match_total <= ins_total:
                dp[i][j] = match_total
                back[i][j] = "M"
            else:
                dp[i][j] = ins_total
                back[i][j] = "I"

    pairs: list[tuple[re.Match[str] | None, re.Match[str]]] = []
    i, j = m, n
    while j > 0:
        if i > 0 and back[i][j] == "M":
            pairs.append((orig_bucket[i - 1], corr_bucket[j - 1]))
            i -= 1
            j -= 1
        else:
            pairs.append((None, corr_bucket[j - 1]))
            j -= 1
    pairs.reverse()
    return pairs


def rewrite_command(
    conn: sqlite3.Connection,
    llm_client: LLMClient | None,
    command_text: str,
) -> RewriteResult:
    """Rewrite a shopkeeper command in one LLM call with strict Pydantic & catalogue guardrails.

    Uses only ``list_customers`` and ``list_items`` (names, aliases, and units; never
    prices, totals, or stock). Enforces unchanged quantities, allows unit changes only
    when the paired catalogue item's sole unit equals the proposed unit, keeps words
    outside the catalogue and fixed Roman-Urdu stopword list in ``unknown_words``,
    and returns ``original_text`` unchanged with ``error`` on any failure.
    """
    if llm_client is None:
        return RewriteResult(
            original_text=command_text,
            corrected_text=command_text,
            error="LLM client is not configured.",
        )

    cleaned_cmd = command_text.strip()
    if not cleaned_cmd:
        return RewriteResult(
            original_text=command_text,
            corrected_text=command_text,
            error=None,
        )

    customers = list_customers(conn)
    items = list_items(conn)

    catalogue_names: set[str] = set()
    catalogue_word_tokens: set[str] = set()
    for cust in customers:
        for term in (cust.name, *cust.aliases):
            t_cf = " ".join(term.strip().casefold().split())
            if t_cf:
                catalogue_names.add(t_cf)
                catalogue_word_tokens.update(re.findall(r"[a-z0-9]+", t_cf))
    for item in items:
        for term in (item.name, *item.aliases):
            t_cf = " ".join(term.strip().casefold().split())
            if t_cf:
                catalogue_names.add(t_cf)
                catalogue_word_tokens.update(re.findall(r"[a-z0-9]+", t_cf))

    pre_normalised_cmd, pre_changes = _normalise_same_unit_synonyms(cleaned_cmd, items)

    user_prompt = json.dumps(
        {
            "command_text": pre_normalised_cmd,
            "customers": [
                {"name": c.name, "aliases": list(c.aliases)} for c in customers
            ],
            "items": [
                {"name": it.name, "aliases": list(it.aliases), "unit": it.unit}
                for it in items
            ],
        },
        ensure_ascii=False,
    )

    try:
        complete_fn = getattr(llm_client, "complete_json", None) or llm_client.complete
        raw_response = complete_fn(_REWRITE_SYSTEM_PROMPT, user_prompt)
    except Exception as exc:
        return RewriteResult(
            original_text=command_text,
            corrected_text=command_text,
            error=str(exc),
        )

    try:
        parsed_json = json.loads(_strip_json_fences(raw_response))
    except Exception as exc:
        return RewriteResult(
            original_text=command_text,
            corrected_text=command_text,
            error=f"Invalid JSON from LLM: {exc}",
        )

    try:
        payload = _LLMRewritePayload.model_validate(parsed_json)
    except PydanticValidationError as exc:
        return RewriteResult(
            original_text=command_text,
            corrected_text=command_text,
            error=f"Invalid rewrite schema: {exc}",
        )

    corrected = payload.corrected_text.strip()
    if not corrected:
        return RewriteResult(
            original_text=command_text,
            corrected_text=command_text,
            error="LLM returned empty corrected_text.",
        )

    # Deterministic word-level diff & per-token validation/revert against pre_normalised_cmd
    def _is_qty_token(tok: str) -> bool:
        t_cf = tok.strip().casefold()
        return bool(_NUMERIC_RE.match(t_cf) or t_cf in _NUMBER_WORDS)

    orig_tokens = list(re.finditer(r"[A-Za-z0-9]+(?:\.[0-9]+)?", pre_normalised_cmd))
    corr_tokens = list(re.finditer(r"[A-Za-z0-9]+(?:\.[0-9]+)?", corrected))
    matcher = SequenceMatcher(
        a=[m.group(0).casefold() for m in orig_tokens],
        b=[m.group(0).casefold() for m in corr_tokens],
        autojunk=False,
    )

    validated_changes: list[RewriteChange] = list(pre_changes)
    # List of (start, end, replacement_text) edits to apply to `corrected`
    text_edits: list[tuple[int, int, str]] = []
    extra_unknowns: list[str] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        orig_slice = orig_tokens[i1:i2]
        corr_slice = corr_tokens[j1:j2]

        if tag == "delete":
            restored = " ".join(m.group(0) for m in orig_slice)
            insert_pos = corr_tokens[j1 - 1].end() if j1 > 0 else 0
            prefix = " " if j1 > 0 else ""
            suffix = " " if j1 == 0 and corr_tokens else ""
            text_edits.append((insert_pos, insert_pos, f"{prefix}{restored}{suffix}"))
            reason = (
                "quantity cannot change"
                if any(_is_qty_token(m.group(0)) for m in orig_slice)
                else "spoken word restored"
            )
            validated_changes.append(
                RewriteChange(from_word="(deleted)", to_word=restored, reason=reason)
            )
            continue

        if tag == "insert":
            for corr_m in corr_slice:
                tok = corr_m.group(0)
                tok_cf = tok.casefold()
                if _is_qty_token(tok):
                    text_edits.append((corr_m.start(), corr_m.end(), ""))
                    validated_changes.append(
                        RewriteChange(from_word=tok, to_word="(none)", reason="quantity cannot change")
                    )
                elif _canonical_unit(tok) is not None:
                    matched_item = _matched_item_for_unit_span(
                        corrected, corr_m.start(), corr_m.end(), items
                    )
                    if matched_item is not None:
                        validated_changes.append(
                            RewriteChange(
                                from_word="(none)",
                                to_word=tok,
                                reason=f"catalogue unit for {matched_item}",
                            )
                        )
                    else:
                        text_edits.append((corr_m.start(), corr_m.end(), ""))
                        validated_changes.append(
                            RewriteChange(
                                from_word=tok,
                                to_word="(none)",
                                reason="catalogue se match nahi",
                            )
                        )
                else:
                    # Prefer completing a multi-word catalogue name/alias with adjacent tokens
                    left_tok = corr_tokens[j1 - 1].group(0) if j1 > 0 else ""
                    right_tok = corr_tokens[j2].group(0) if j2 < len(corr_tokens) else ""
                    if left_tok and f"{left_tok.casefold()} {tok_cf}" in catalogue_names:
                        validated_changes.append(
                            RewriteChange(
                                from_word=left_tok,
                                to_word=f"{left_tok} {tok}",
                                reason="catalogue match",
                            )
                        )
                    elif right_tok and f"{tok_cf} {right_tok.casefold()}" in catalogue_names:
                        validated_changes.append(
                            RewriteChange(
                                from_word=right_tok,
                                to_word=f"{tok} {right_tok}",
                                reason="catalogue match",
                            )
                        )
                    elif tok_cf in catalogue_names or tok_cf in _FUZZY_STOPWORDS:
                        validated_changes.append(
                            RewriteChange(from_word="(none)", to_word=tok, reason="catalogue match")
                        )
                    else:
                        text_edits.append((corr_m.start(), corr_m.end(), ""))
                        validated_changes.append(
                            RewriteChange(
                                from_word=tok, to_word="(none)", reason="catalogue mein nahi"
                            )
                        )
            continue

        # tag == "replace"
        orig_phrase = " ".join(m.group(0) for m in orig_slice)
        corr_phrase = " ".join(m.group(0) for m in corr_slice)
        corr_phrase_cf = corr_phrase.casefold()
        has_qty = any(_is_qty_token(m.group(0)) for m in orig_slice) or any(
            _is_qty_token(m.group(0)) for m in corr_slice
        )
        has_unit = any(_canonical_unit(m.group(0)) is not None for m in orig_slice) or any(
            _canonical_unit(m.group(0)) is not None for m in corr_slice
        )

        # Multi-token (or single-token) catalogue item/customer replacement treated as one change
        if (
            not has_qty
            and not has_unit
            and (corr_phrase_cf in catalogue_names or corr_phrase_cf in _FUZZY_STOPWORDS)
        ):
            validated_changes.append(
                RewriteChange(from_word=orig_phrase, to_word=corr_phrase, reason="catalogue match")
            )
            continue

        if len(orig_slice) == len(corr_slice):
            for orig_m, corr_m in zip(orig_slice, corr_slice):
                orig_w = orig_m.group(0)
                corr_w = corr_m.group(0)
                if orig_w.casefold() == corr_w.casefold():
                    continue
                if _is_qty_token(orig_w) or _is_qty_token(corr_w):
                    text_edits.append((corr_m.start(), corr_m.end(), orig_w))
                    validated_changes.append(
                        RewriteChange(
                            from_word=corr_w, to_word=orig_w, reason="quantity cannot change"
                        )
                    )
                elif _canonical_unit(orig_w) is not None or _canonical_unit(corr_w) is not None:
                    matched_item = _matched_item_for_unit_span(
                        corrected, corr_m.start(), corr_m.end(), items
                    )
                    if matched_item is not None:
                        if (
                            _canonical_unit(orig_w) == _canonical_unit(corr_w)
                            and orig_w.casefold() == (_canonical_unit(orig_w) or "").casefold()
                        ):
                            text_edits.append((corr_m.start(), corr_m.end(), orig_w))
                        else:
                            validated_changes.append(
                                RewriteChange(
                                    from_word=orig_w,
                                    to_word=corr_w,
                                    reason=f"catalogue unit for {matched_item}",
                                )
                            )
                    else:
                        text_edits.append((corr_m.start(), corr_m.end(), orig_w))
                        validated_changes.append(
                            RewriteChange(
                                from_word=corr_w,
                                to_word=orig_w,
                                reason="catalogue se match nahi",
                            )
                        )
                elif corr_w.casefold() in catalogue_names or corr_w.casefold() in _FUZZY_STOPWORDS:
                    validated_changes.append(
                        RewriteChange(
                            from_word=orig_w, to_word=corr_w, reason="catalogue match"
                        )
                    )
                else:
                    text_edits.append((corr_m.start(), corr_m.end(), orig_w))
                    validated_changes.append(
                        RewriteChange(
                            from_word=corr_w, to_word=orig_w, reason="catalogue mein nahi"
                        )
                    )
                    if (
                        len(orig_w) >= 2
                        and not orig_w.isdigit()
                        and orig_w.casefold() not in _FUZZY_STOPWORDS
                        and orig_w.casefold() not in catalogue_word_tokens
                    ):
                        extra_unknowns.append(orig_w)
        else:
            span_start = corr_slice[0].start()
            span_end = corr_slice[-1].end()
            text_edits.append((span_start, span_end, orig_phrase))
            reason = "quantity cannot change" if has_qty else "catalogue mein nahi"
            validated_changes.append(
                RewriteChange(from_word=corr_phrase, to_word=orig_phrase, reason=reason)
            )
            if not has_qty:
                for orig_m in orig_slice:
                    ow = orig_m.group(0)
                    if (
                        len(ow) >= 2
                        and not ow.isdigit()
                        and ow.casefold() not in _FUZZY_STOPWORDS
                        and ow.casefold() not in catalogue_word_tokens
                    ):
                        extra_unknowns.append(ow)

    if text_edits:
        for start, end, repl in sorted(text_edits, key=lambda e: (e[0], e[1]), reverse=True):
            corrected = corrected[:start] + repl + corrected[end:]
        corrected = re.sub(r"\s{2,}", " ", corrected).strip()

    # Collect unknown words (not in catalogue, not in fixed stopwords, not numeric)
    unknowns: list[str] = []
    seen_unknown_cf: set[str] = set()
    for w in (*payload.unknown_words, *extra_unknowns):
        cleaned_w = w.strip()
        w_cf = cleaned_w.casefold()
        if (
            not cleaned_w
            or len(w_cf) < 2
            or w_cf.isdigit()
            or w_cf in _FUZZY_STOPWORDS
            or w_cf in catalogue_word_tokens
        ):
            continue
        if w_cf not in seen_unknown_cf:
            seen_unknown_cf.add(w_cf)
            unknowns.append(cleaned_w)

    for tok in re.findall(r"[A-Za-z0-9]+", corrected):
        tok_cf = tok.casefold()
        if (
            len(tok_cf) < 2
            or tok_cf.isdigit()
            or tok_cf in _FUZZY_STOPWORDS
            or tok_cf in catalogue_word_tokens
        ):
            continue
        if tok_cf not in seen_unknown_cf:
            seen_unknown_cf.add(tok_cf)
            unknowns.append(tok)

    return RewriteResult(
        original_text=command_text,
        corrected_text=corrected,
        changes=tuple(validated_changes),
        unknown_words=tuple(unknowns),
        error=None,
    )


def _format_readonly_answer(
    conn: sqlite3.Connection, parsed: ParsedCommand
) -> str | None:
    if parsed.intent == "balance_query":
        if parsed.customer_resolution and parsed.customer_resolution.match:
            cust = parsed.customer_resolution.match
            bal = get_customer_balance(conn, cust.id)
            return f"{cust.name} ka udhaar balance: Rs {bal}"
        return None

    if parsed.intent == "stock_query":
        if parsed.items and parsed.items[0].resolution and parsed.items[0].resolution.match:
            item_match = parsed.items[0].resolution.match
            item = get_item(conn, item_match.id)
            return f"{item.name}: {item.stock} {item.unit} available (Rs {item.price}/{item.unit})"
        return None

    if parsed.intent == "daily_summary":
        summary = get_daily_summary(conn, parsed.target_date)
        return (
            f"Daily Summary ({summary.date}): "
            f"Total sales Rs {summary.total_sales} "
            f"(Cash Rs {summary.cash_sales}, Credit Rs {summary.credit_given}), "
            f"Payments received Rs {summary.payments_received}"
        )

    return None


_AUDIO_MIME_TO_EXT: dict[str, str] = {
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/wav": ".wav",
    "audio/wave": ".wav",
    "audio/x-wav": ".wav",
}


def decode_recorded_audio_payload(payload: Any) -> DecodedAudioPayload:
    """Decode a browser mic-recorder dict (base64 audio, mime type, duration) without raising."""
    if not isinstance(payload, Mapping):
        return DecodedAudioPayload(
            ok=False, error="Invalid audio payload: expected a mapping."
        )

    raw_b64: Any = None
    for key in ("audio_b64", "audio", "base64"):
        if key in payload:
            raw_b64 = payload.get(key)
            break

    if not isinstance(raw_b64, str) or not raw_b64.strip():
        return DecodedAudioPayload(ok=False, error="Recorded audio data is empty.")

    b64_str = raw_b64.strip()
    if b64_str.startswith("data:"):
        comma_idx = b64_str.find(",")
        if comma_idx < 0:
            return DecodedAudioPayload(ok=False, error="Invalid data URL in audio payload.")
        b64_str = b64_str[comma_idx + 1 :].strip()
        if not b64_str:
            return DecodedAudioPayload(ok=False, error="Recorded audio data is empty.")

    raw_mime = payload.get("mime_type") if "mime_type" in payload else payload.get("mime")
    if not isinstance(raw_mime, str) or not raw_mime.strip():
        return DecodedAudioPayload(ok=False, error="Missing audio mime type.")

    base_mime = raw_mime.split(";", 1)[0].strip().casefold()
    ext = _AUDIO_MIME_TO_EXT.get(base_mime)
    if ext is None:
        return DecodedAudioPayload(
            ok=False, error=f"Unsupported audio mime type: {raw_mime!r}."
        )

    try:
        audio_bytes = base64.b64decode(b64_str, validate=True)
    except Exception:
        return DecodedAudioPayload(ok=False, error="Invalid base64 audio data.")

    if not audio_bytes:
        return DecodedAudioPayload(ok=False, error="Recorded audio data is empty.")

    if len(audio_bytes) > MAX_AUDIO_BYTES:
        return DecodedAudioPayload(
            ok=False,
            error=f"Audio file exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MB limit.",
        )

    raw_duration = payload.get("duration", 0.0)
    if raw_duration is None:
        duration = 0.0
    elif isinstance(raw_duration, bool):
        return DecodedAudioPayload(ok=False, error="Invalid audio duration.")
    else:
        try:
            duration = float(raw_duration)
        except (TypeError, ValueError):
            return DecodedAudioPayload(ok=False, error="Invalid audio duration.")
        if not math.isfinite(duration) or duration < 0.0:
            return DecodedAudioPayload(ok=False, error="Invalid audio duration.")

    return DecodedAudioPayload(
        ok=True,
        audio_bytes=audio_bytes,
        filename=f"recording{ext}",
        mime_type=base_mime,
        duration=duration,
        error=None,
    )


def transcribe_audio(
    conn: sqlite3.Connection,
    audio_bytes: bytes,
    transcriber: Transcriber | None,
    *,
    filename: str = "audio.wav",
    remote_client: RemoteAPIClient | None = None,
) -> TranscribeUIResult:
    """Validate audio bytes, build DB glossary, and transcribe without crashing."""
    if not audio_bytes:
        return TranscribeUIResult(ok=False, error="Audio recording is empty.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        return TranscribeUIResult(
            ok=False,
            error=f"Audio file exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MB limit.",
        )
    if remote_client is not None:
        try:
            resp = remote_client.transcribe(audio_bytes, filename=filename)
        except RemoteAPIError as exc:
            return TranscribeUIResult(ok=False, error=str(exc))
        if not resp.get("ok"):
            return TranscribeUIResult(
                ok=False,
                error=str(resp.get("error") or "Transcription failed."),
            )
        cleaned_remote = str(resp.get("transcript", "")).strip()
        if not cleaned_remote:
            return TranscribeUIResult(ok=False, error="No speech detected in audio.")
        return TranscribeUIResult(ok=True, transcript=cleaned_remote)

    if transcriber is None:
        return TranscribeUIResult(
            ok=False,
            error="Speech transcriber is not configured (missing GROQ_API_KEY).",
        )

    glossary = build_shop_glossary(conn)
    try:
        text = transcriber.transcribe(
            audio_bytes,
            filename=filename,
            prompt=glossary or None,
        )
    except Exception as exc:
        return TranscribeUIResult(ok=False, error=str(exc))

    cleaned = text.strip()
    if not cleaned:
        return TranscribeUIResult(ok=False, error="No speech detected in audio.")
    return TranscribeUIResult(ok=True, transcript=cleaned)


from bva.services.inventory import (
    DEFAULT_CATALOGUE_ITEMS as DEFAULT_CATALOGUE_ITEMS,
    ensure_default_items_seeded as ensure_default_items_seeded,
)


def _collect_disambiguation_candidates(
    conn: sqlite3.Connection, parsed: ParsedCommand
) -> list[CustomerDisambiguationCandidate]:
    """Return matching existing customers (with ID, phone/note, and balance) for credit_sale."""
    seen_ids: set[int] = set()
    matched: list[Customer] = []

    if parsed.customer_name:
        for cust in find_exact_or_alias_customers(conn, parsed.customer_name):
            if cust.id not in seen_ids:
                seen_ids.add(cust.id)
                matched.append(cust)

    if parsed.customer_resolution is not None:
        if parsed.customer_resolution.match is not None:
            m = parsed.customer_resolution.match
            if m.id not in seen_ids:
                seen_ids.add(m.id)
                matched.append(m)
        for cand in parsed.customer_resolution.candidates:
            if cand.id not in seen_ids:
                seen_ids.add(cand.id)
                matched.append(cand)

    return [
        CustomerDisambiguationCandidate(
            customer_id=c.id,
            name=c.name,
            phone=c.phone,
            balance=get_customer_balance(conn, c.id),
        )
        for c in matched
    ]


def _build_credit_sale_result(
    conn: sqlite3.Connection,
    store: ProposalStore,
    parsed: ParsedCommand,
    source: Literal["rules", "llm"],
    *,
    used_fallback: bool = False,
    allow_new_customer: bool = False,
    disambiguate_existing_customer: bool = False,
    selected_customer_id: int | None = None,
    create_new_customer_name: str | None = None,
    new_customer_phone: str | None = None,
) -> ProcessUIResult:
    non_customer_missing = [m for m in parsed.missing_slots if m != "customer"]
    if non_customer_missing:
        return ProcessUIResult(parsed=parsed, source=source, used_fallback=used_fallback)

    if selected_customer_id is not None:
        try:
            proposal = proposal_from_parsed(
                conn,
                store,
                parsed,
                selected_customer_id=selected_customer_id,
            )
        except LedgerError as exc:
            return ProcessUIResult(
                parsed=parsed, source=source, error=str(exc), used_fallback=used_fallback
            )
        return ProcessUIResult(
            parsed=parsed, source=source, proposal=proposal, used_fallback=used_fallback
        )

    if create_new_customer_name is not None:
        try:
            proposal = proposal_from_parsed(
                conn,
                store,
                parsed,
                allow_new_customer=True,
                force_new_customer=True,
                pending_customer_name=create_new_customer_name,
                pending_customer_phone=new_customer_phone,
            )
        except LedgerError as exc:
            return ProcessUIResult(
                parsed=parsed, source=source, error=str(exc), used_fallback=used_fallback
            )
        return ProcessUIResult(
            parsed=parsed, source=source, proposal=proposal, used_fallback=used_fallback
        )

    if disambiguate_existing_customer:
        candidates = _collect_disambiguation_candidates(conn, parsed)
        if candidates:
            spoken = (parsed.customer_name or candidates[0].name).strip()
            return ProcessUIResult(
                parsed=parsed,
                source=source,
                proposal=None,
                used_fallback=used_fallback,
                customer_disambiguation=CustomerDisambiguation(
                    spoken_name=spoken,
                    candidates=tuple(candidates),
                    tx_type="credit_sale",
                ),
            )

    pending_name_display: str | None = None
    if allow_new_customer and parsed.customer_name:
        m_raw = re.search(
            rf"(?<!\w){re.escape(parsed.customer_name.strip())}(?!\w)",
            parsed.raw_text,
            re.IGNORECASE,
        )
        pending_name_display = (
            m_raw.group(0)
            if m_raw is not None
            else parsed.customer_name.strip().title()
        )

    try:
        proposal = proposal_from_parsed(
            conn,
            store,
            parsed,
            allow_new_customer=allow_new_customer,
            pending_customer_name=pending_name_display,
        )
    except LedgerError as exc:
        return ProcessUIResult(
            parsed=parsed, source=source, error=str(exc), used_fallback=used_fallback
        )
    return ProcessUIResult(
        parsed=parsed, source=source, proposal=proposal, used_fallback=used_fallback
    )


def _proposal_to_remote_payload(proposal: Proposal) -> dict[str, Any]:
    """Convert a mirror-resolved Proposal into a structured POST /proposals payload."""
    payload: dict[str, Any] = {
        "type": proposal.type,
        "source_text": proposal.source_text,
    }
    if proposal.customer_id is not None:
        payload["customer_id"] = proposal.customer_id
    elif proposal.pending_customer_name:
        payload["new_customer_name"] = proposal.pending_customer_name
        if proposal.pending_customer_phone:
            payload["new_customer_phone"] = proposal.pending_customer_phone

    if proposal.type == "payment_received":
        payload["amount"] = proposal.total_amount
    else:
        payload["lines"] = [
            {
                "item_id": line.item_id,
                "quantity": str(line.quantity),
                "unit": line.unit,
            }
            for line in proposal.lines
        ]
    return payload


def _proposal_from_remote(data: dict[str, Any]) -> Proposal:
    """Build a UI Proposal dataclass from a backend ProposalResponse JSON dict."""
    lines = tuple(
        ProposalLine(
            item_id=int(line["item_id"]),
            item_name=str(line["item_name"]),
            unit=str(line["unit"]),
            quantity=Decimal(str(line["quantity"])),
            unit_price=int(line["unit_price"]),
            line_total=int(line["line_total"]),
        )
        for line in data.get("lines", [])
    )
    return Proposal(
        proposal_id=str(data["proposal_id"]),
        type=str(data["type"]),
        customer_id=int(data["customer_id"]) if data.get("customer_id") is not None else None,
        customer_name=data.get("customer_name"),
        lines=lines,
        total_amount=int(data["total_amount"]),
        source_text=str(data.get("source_text", "")),
        status=str(data["status"]),
        created_at=str(data["created_at"]),
        expires_at=str(data["expires_at"]),
        transaction_id=(
            int(data["transaction_id"]) if data.get("transaction_id") is not None else None
        ),
        pending_customer_name=data.get("pending_customer_name"),
        pending_customer_phone=data.get("pending_customer_phone"),
    )


def _undo_proposal_from_remote(data: dict[str, Any]) -> UndoProposal:
    """Build an UndoProposal dataclass from a backend UndoPreviewResponse JSON dict."""
    return UndoProposal(
        proposal_id=str(data["proposal_id"]),
        action="undo_last",
        source_text=str(data.get("source_text", "undo")),
        status=str(data["status"]),
        created_at=str(data["created_at"]),
        expires_at=str(data["expires_at"]),
        transaction_id=(
            int(data["transaction_id"]) if data.get("transaction_id") is not None else None
        ),
    )


def _transaction_from_remote(data: dict[str, Any]) -> Transaction:
    """Build a Transaction dataclass from a backend TransactionResponse JSON dict."""
    lines = tuple(
        TransactionLine(
            id=int(line["id"]),
            transaction_id=int(line["transaction_id"]),
            item_id=int(line["item_id"]),
            quantity=Decimal(str(line["quantity"])),
            unit_price=int(line["unit_price"]),
            line_total=int(line["line_total"]),
        )
        for line in data.get("lines", [])
    )
    return Transaction(
        id=int(data["id"]),
        timestamp=str(data["timestamp"]),
        type=str(data["type"]),
        customer_id=int(data["customer_id"]) if data.get("customer_id") is not None else None,
        total_amount=int(data["total_amount"]),
        reverses_id=int(data["reverses_id"]) if data.get("reverses_id") is not None else None,
        source_text=str(data.get("source_text", "")),
        confirmed_at=str(data["confirmed_at"]),
        lines=lines,
    )


def _transaction_result_from_remote(data: dict[str, Any]) -> TransactionResult:
    """Build a TransactionResult from a backend UndoResponse JSON dict."""
    warnings = tuple(
        StockWarning(
            item_id=int(w["item_id"]),
            item_name=str(w["item_name"]),
            stock=Decimal(str(w["stock"])),
            reorder_level=Decimal(str(w["reorder_level"])),
        )
        for w in data.get("low_stock_warnings", [])
    )
    return TransactionResult(
        transaction=_transaction_from_remote(data["transaction"]),
        low_stock_warnings=warnings,
    )


def _confirm_result_from_remote(data: dict[str, Any]) -> ConfirmProposalResult:
    """Build a ConfirmProposalResult from a backend CommitResponse JSON dict."""
    return ConfirmProposalResult(
        proposal=_proposal_from_remote(data["proposal"]),
        transaction_result=_transaction_result_from_remote(data),
    )


def _stage_proposal_remotely(
    store: ProposalStore,
    local_proposal: Proposal,
    remote_client: RemoteAPIClient,
) -> Proposal:
    """Discard ephemeral local proposal and stage it on the backend via POST /proposals."""
    try:
        cancel_proposal(store, local_proposal.proposal_id)
    except LedgerError:
        pass
    payload = _proposal_to_remote_payload(local_proposal)
    remote_data = remote_client.create_proposal(payload)
    return _proposal_from_remote(remote_data)


def process_command(
    conn: sqlite3.Connection,
    store: ProposalStore,
    text: str,
    *,
    llm_client: LLMClient | None = None,
    allow_new_customer: bool = False,
    disambiguate_existing_customer: bool = False,
    selected_customer_id: int | None = None,
    create_new_customer_name: str | None = None,
    new_customer_phone: str | None = None,
    remote_client: RemoteAPIClient | None = None,
) -> ProcessUIResult:
    """Parse a command via parse_command_hybrid and build a preview or read-only answer."""
    parsed = parse_command_hybrid(conn, text, llm_client)
    source: Literal["rules", "llm"] = parsed.source

    if parsed.intent == "undo" and parsed.is_ready and remote_client is not None:
        try:
            undo_data = remote_client.undo_preview(source_text=text)
        except RemoteAPIError as exc:
            return ProcessUIResult(parsed=parsed, source=source, error=str(exc))
        return ProcessUIResult(
            parsed=parsed,
            source=source,
            undo_proposal=_undo_proposal_from_remote(undo_data),
        )

    if parsed.intent == "credit_sale":
        res = _build_credit_sale_result(
            conn,
            store,
            parsed,
            source,
            allow_new_customer=allow_new_customer,
            disambiguate_existing_customer=disambiguate_existing_customer,
            selected_customer_id=selected_customer_id,
            create_new_customer_name=create_new_customer_name,
            new_customer_phone=new_customer_phone,
        )
        if res.proposal is not None and remote_client is not None:
            try:
                remote_prop = _stage_proposal_remotely(
                    store, res.proposal, remote_client
                )
            except RemoteAPIError as exc:
                return ProcessUIResult(parsed=parsed, source=source, error=str(exc))
            return ProcessUIResult(parsed=parsed, source=source, proposal=remote_prop)
        return res

    if parsed.intent in WRITE_INTENTS and parsed.is_ready:
        try:
            proposal = proposal_from_parsed(conn, store, parsed)
        except LedgerError as exc:
            return ProcessUIResult(parsed=parsed, source=source, error=str(exc))
        if remote_client is not None:
            try:
                proposal = _stage_proposal_remotely(store, proposal, remote_client)
            except RemoteAPIError as exc:
                return ProcessUIResult(parsed=parsed, source=source, error=str(exc))
        return ProcessUIResult(parsed=parsed, source=source, proposal=proposal)

    if parsed.understood and parsed.is_ready:
        answer = _format_readonly_answer(conn, parsed)
        return ProcessUIResult(parsed=parsed, source=source, answer=answer)

    return ProcessUIResult(parsed=parsed, source=source)


def process_command_agent(
    conn: sqlite3.Connection,
    store: ProposalStore,
    undo_store: UndoProposalStore,
    text: str,
    *,
    llm_client: LLMClient | None = None,
    allow_new_customer: bool = False,
    disambiguate_existing_customer: bool = False,
    selected_customer_id: int | None = None,
    create_new_customer_name: str | None = None,
    new_customer_phone: str | None = None,
    remote_client: RemoteAPIClient | None = None,
) -> ProcessUIResult:
    """Run the tool-calling agent (with rules fallback) and map to ProcessUIResult."""
    res = run_agent(
        conn,
        text,
        llm_client=llm_client,
        store=store,
        undo_store=undo_store,
    )
    if res.parsed.intent == "credit_sale" and (
        disambiguate_existing_customer
        or selected_customer_id is not None
        or create_new_customer_name is not None
        or (allow_new_customer and res.proposal is None)
    ):
        if res.proposal is not None:
            try:
                cancel_proposal(store, res.proposal.proposal_id)
            except LedgerError:
                pass
        credit_res = _build_credit_sale_result(
            conn,
            store,
            res.parsed,
            res.parsed.source,
            used_fallback=res.used_fallback,
            allow_new_customer=allow_new_customer,
            disambiguate_existing_customer=disambiguate_existing_customer,
            selected_customer_id=selected_customer_id,
            create_new_customer_name=create_new_customer_name,
            new_customer_phone=new_customer_phone,
        )
        if credit_res.proposal is not None and remote_client is not None:
            try:
                remote_prop = _stage_proposal_remotely(
                    store, credit_res.proposal, remote_client
                )
            except RemoteAPIError as exc:
                return ProcessUIResult(
                    parsed=res.parsed,
                    source=res.parsed.source,
                    error=str(exc),
                    used_fallback=res.used_fallback,
                )
            return ProcessUIResult(
                parsed=res.parsed,
                source=res.parsed.source,
                proposal=remote_prop,
                used_fallback=res.used_fallback,
            )
        return credit_res

    final_proposal = res.proposal
    final_undo = res.undo_proposal
    if remote_client is not None:
        if final_proposal is not None:
            try:
                final_proposal = _stage_proposal_remotely(
                    store, final_proposal, remote_client
                )
            except RemoteAPIError as exc:
                return ProcessUIResult(
                    parsed=res.parsed,
                    source=res.parsed.source,
                    error=str(exc),
                    used_fallback=res.used_fallback,
                )
        if final_undo is not None:
            try:
                cancel_undo_proposal(undo_store, final_undo.proposal_id)
            except LedgerError:
                pass
            try:
                undo_data = remote_client.undo_preview(source_text=final_undo.source_text)
                final_undo = _undo_proposal_from_remote(undo_data)
            except RemoteAPIError as exc:
                return ProcessUIResult(
                    parsed=res.parsed,
                    source=res.parsed.source,
                    error=str(exc),
                    used_fallback=res.used_fallback,
                )

    return ProcessUIResult(
        parsed=res.parsed,
        source=res.parsed.source,
        proposal=final_proposal,
        undo_proposal=final_undo,
        answer=res.answer,
        error=res.error,
        used_fallback=res.used_fallback,
    )


def confirm_ui_undo(
    conn: sqlite3.Connection,
    undo_store: UndoProposalStore,
    proposal_id: str,
    *,
    remote_client: RemoteAPIClient | None = None,
) -> UndoUIResult:
    """Confirm a pending UndoProposal and execute undo_last_transaction."""
    if remote_client is not None:
        try:
            data = remote_client.confirm_undo(proposal_id)
        except RemoteAPIError as exc:
            return UndoUIResult(ok=False, error=str(exc))
        return UndoUIResult(ok=True, result=_transaction_result_from_remote(data))

    try:
        res = confirm_undo_proposal(conn, undo_store, proposal_id)
    except LedgerError as exc:
        return UndoUIResult(ok=False, error=str(exc))
    return UndoUIResult(ok=True, result=res)


def cancel_ui_undo(
    undo_store: UndoProposalStore,
    proposal_id: str,
    *,
    remote_client: RemoteAPIClient | None = None,
) -> UndoUIResult:
    """Cancel a pending UndoProposal without modifying the ledger."""
    if remote_client is not None:
        try:
            remote_client.cancel_undo(proposal_id)
        except RemoteAPIError as exc:
            return UndoUIResult(ok=False, error=str(exc))
        return UndoUIResult(ok=True)

    try:
        cancel_undo_proposal(undo_store, proposal_id)
    except LedgerError as exc:
        return UndoUIResult(ok=False, error=str(exc))
    return UndoUIResult(ok=True)


def confirm_ui_proposal(
    conn: sqlite3.Connection,
    store: ProposalStore,
    proposal_id: str,
    *,
    remote_client: RemoteAPIClient | None = None,
) -> ConfirmUIResult:
    """Confirm a pending proposal through the Phase 2 confirm_proposal service."""
    if remote_client is not None:
        try:
            data = remote_client.confirm_proposal(proposal_id)
        except RemoteAPIError as exc:
            return ConfirmUIResult(ok=False, error=str(exc))
        return ConfirmUIResult(ok=True, result=_confirm_result_from_remote(data))

    try:
        res = confirm_proposal(conn, store, proposal_id)
    except LedgerError as exc:
        return ConfirmUIResult(ok=False, error=str(exc))
    return ConfirmUIResult(ok=True, result=res)


def cancel_ui_proposal(
    store: ProposalStore,
    proposal_id: str,
    *,
    remote_client: RemoteAPIClient | None = None,
) -> CancelUIResult:
    """Cancel a pending proposal through the Phase 2 cancel_proposal service."""
    if remote_client is not None:
        try:
            data = remote_client.cancel_proposal(proposal_id)
        except RemoteAPIError as exc:
            return CancelUIResult(ok=False, error=str(exc))
        return CancelUIResult(ok=True, proposal=_proposal_from_remote(data))

    try:
        prop = cancel_proposal(store, proposal_id)
    except LedgerError as exc:
        return CancelUIResult(ok=False, error=str(exc))
    return CancelUIResult(ok=True, proposal=prop)


def execute_undo(
    conn: sqlite3.Connection,
    *,
    remote_client: RemoteAPIClient | None = None,
) -> UndoUIResult:
    """Undo the last non-reversed transaction, returning a clear error result if none exists."""
    if remote_client is not None:
        try:
            preview = remote_client.undo_preview(source_text="undo")
            data = remote_client.confirm_undo(str(preview["proposal_id"]))
        except RemoteAPIError as exc:
            return UndoUIResult(ok=False, error=str(exc))
        return UndoUIResult(ok=True, result=_transaction_result_from_remote(data))

    try:
        res = undo_last_transaction(conn)
    except LedgerError as exc:
        return UndoUIResult(ok=False, error=str(exc))
    return UndoUIResult(ok=True, result=res)


def get_balances_view(
    conn: sqlite3.Connection, search: str | None = None
) -> list[CustomerBalanceRow]:
    """Return customer balances for the Balances tab."""
    query = (search or "").strip()
    customers = search_customers(conn, query) if query else list_customers(conn)
    return [
        CustomerBalanceRow(
            customer_id=c.id,
            name=c.name,
            phone=c.phone,
            balance=get_customer_balance(conn, c.id),
        )
        for c in customers
    ]


def get_stock_view(
    conn: sqlite3.Connection, search: str | None = None
) -> list[StockItemRow]:
    """Return catalogue items and stock levels for the Stock tab."""
    query = (search or "").strip()
    items = search_items(conn, query) if query else list_items(conn)
    return [
        StockItemRow(
            item_id=item.id,
            name=item.name,
            unit=item.unit,
            price=item.price,
            stock=item.stock,
            reorder_level=item.reorder_level,
            is_low_stock=item.stock <= item.reorder_level,
        )
        for item in items
    ]


def add_stock_item_ui(
    conn: sqlite3.Connection,
    *,
    name: str,
    unit: str,
    price: int,
    stock: Decimal | int | float | str,
    reorder_level: Decimal | int | float | str = 0,
    remote_client: RemoteAPIClient | None = None,
) -> StockActionUIResult:
    """Add a new catalogue item from the Stock tab without raising."""
    if remote_client is not None:
        try:
            data = remote_client.create_item(
                {
                    "name": name,
                    "unit": unit,
                    "price": int(price),
                    "stock": str(stock),
                    "reorder_level": str(reorder_level),
                }
            )
        except RemoteAPIError as exc:
            return StockActionUIResult(ok=False, error=str(exc))
        return StockActionUIResult(
            ok=True,
            action="added",
            message=(
                f"Added item '{data['name']}' ({data['stock']} {data['unit']} "
                f"@ Rs {data['price']}/{data['unit']})."
            ),
        )

    try:
        item = add_item(
            conn,
            name=name,
            unit=unit,
            price=price,
            stock=stock,
            reorder_level=reorder_level,
        )
    except LedgerError as exc:
        return StockActionUIResult(ok=False, error=str(exc))
    return StockActionUIResult(
        ok=True,
        action="added",
        message=f"Added item '{item.name}' ({item.stock} {item.unit} @ Rs {item.price}/{item.unit}).",
    )


def update_stock_quantity_ui(
    conn: sqlite3.Connection,
    *,
    item_id: int,
    new_stock: Decimal | int | float | str,
    remote_client: RemoteAPIClient | None = None,
) -> StockActionUIResult:
    """Update stock quantity for an existing catalogue item without raising."""
    if remote_client is not None:
        try:
            data = remote_client.update_stock(item_id, str(new_stock))
        except RemoteAPIError as exc:
            return StockActionUIResult(ok=False, error=str(exc))
        return StockActionUIResult(
            ok=True,
            action="updated",
            message=f"Updated '{data['name']}' stock to {data['stock']} {data['unit']}.",
        )

    try:
        item = update_item_stock(conn, item_id, new_stock)
    except LedgerError as exc:
        return StockActionUIResult(ok=False, error=str(exc))
    return StockActionUIResult(
        ok=True,
        action="updated",
        message=f"Updated '{item.name}' stock to {item.stock} {item.unit}.",
    )


def delete_stock_item_ui(
    conn: sqlite3.Connection,
    *,
    item_id: int,
    remote_client: RemoteAPIClient | None = None,
) -> StockActionUIResult:
    """Delete an unused item or archive it (is_active=0) if referenced by transaction_lines."""
    if remote_client is not None:
        try:
            data = remote_client.archive_item(item_id)
        except RemoteAPIError as exc:
            return StockActionUIResult(ok=False, error=str(exc))
        action = str(data.get("action", "deleted"))
        item_name = str(data["item"]["name"])
        if action == "archived":
            return StockActionUIResult(
                ok=True,
                action="archived",
                message=(
                    f"Archived '{item_name}' (has historical transactions; "
                    "ledger history preserved)."
                ),
            )
        return StockActionUIResult(
            ok=True,
            action="deleted",
            message=f"Deleted unused item '{item_name}'.",
        )

    try:
        res = delete_or_archive_item(conn, item_id)
    except LedgerError as exc:
        return StockActionUIResult(ok=False, error=str(exc))
    if res.action == "archived":
        return StockActionUIResult(
            ok=True,
            action="archived",
            message=(
                f"Archived '{res.item.name}' (has historical transactions; "
                "ledger history preserved)."
            ),
        )
    return StockActionUIResult(
        ok=True,
        action="deleted",
        message=f"Deleted unused item '{res.item.name}'.",
    )


def _parse_utc_ts(raw_ts: str) -> datetime:
    normalized = raw_ts[:-1] + "+00:00" if raw_ts.endswith("Z") else raw_ts
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_qty(qty: Decimal) -> str:
    text = format(abs(qty).normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _describe_transaction(
    conn: sqlite3.Connection,
    tx: Transaction,
    *,
    orig: Transaction | None = None,
    item_cache: dict[int, Item] | None = None,
) -> str:
    cache = item_cache if item_cache is not None else {}

    def _item_name_unit(item_id: int) -> tuple[str, str]:
        if item_id not in cache:
            cache[item_id] = get_item(conn, item_id)
        item = cache[item_id]
        return item.name, item.unit

    if tx.type == "payment_received":
        return "payment received"

    if tx.type in ("credit_sale", "cash_sale", "stock_purchase"):
        if not tx.lines:
            return tx.type.replace("_", " ")
        parts = []
        for line in tx.lines:
            name, unit = _item_name_unit(line.item_id)
            parts.append(f"{_format_qty(line.quantity)} {unit} {name}")
        return ", ".join(parts)

    if tx.type == "reversal":
        if orig is not None:
            orig_desc = _describe_transaction(conn, orig, item_cache=cache)
            return f"Reversal of #{orig.id} ({orig_desc})"
        return "Reversal"

    return tx.type


def get_customer_ledger_entries(
    conn: sqlite3.Connection, customer_id: int
) -> list[CustomerLedgerEntryRow]:
    """Return a customer's Udhaar Khata entries with running balance in ID ASC order.

    Includes only ``credit_sale``, ``payment_received``, and reversals whose original
    transaction is ``credit_sale`` or ``payment_received`` (excluding ``cash_sale``
    and reversals of ``cash_sale``). Uses ``get_customer``, ``get_transaction``
    (iterating monotonic IDs ``1..N`` until ``NotFoundError``), and ``get_item``.
    Raises ``ValueError`` if a duplicate transaction ID is ever encountered.
    """
    get_customer(conn, customer_id)

    ordered_txs: list[Transaction] = []
    tx_by_id: dict[int, Transaction] = {}
    tx_id = 1
    while True:
        try:
            tx = get_transaction(conn, tx_id)
        except NotFoundError:
            break
        if tx.id in tx_by_id:
            raise ValueError(f"Duplicate transaction ID encountered: {tx.id}")
        tx_by_id[tx.id] = tx
        ordered_txs.append(tx)
        tx_id += 1

    item_cache: dict[int, Item] = {}
    rows: list[CustomerLedgerEntryRow] = []
    seen_ids: set[int] = set()
    running_balance = 0

    for tx in ordered_txs:
        if tx.id in seen_ids:
            raise ValueError(f"Duplicate transaction ID encountered: {tx.id}")
        seen_ids.add(tx.id)

        if tx.customer_id != customer_id:
            continue

        orig: Transaction | None = None
        if tx.type == "reversal":
            if tx.reverses_id is None:
                continue
            orig = tx_by_id.get(tx.reverses_id)
            if orig is None:
                orig = get_transaction(conn, tx.reverses_id)
            effective_type = orig.type
        else:
            effective_type = tx.type

        if effective_type == "credit_sale":
            balance_effect = tx.total_amount
        elif effective_type == "payment_received":
            balance_effect = -tx.total_amount
        else:
            continue

        running_balance += balance_effect
        pkt_dt = _parse_utc_ts(tx.timestamp).astimezone(_PKT)
        rows.append(
            CustomerLedgerEntryRow(
                transaction_id=tx.id,
                date_str=pkt_dt.strftime("%Y-%m-%d"),
                description=_describe_transaction(
                    conn, tx, orig=orig, item_cache=item_cache
                ),
                amount=tx.total_amount,
                running_balance=running_balance,
                tx_type=tx.type,
            )
        )

    return rows


def get_todays_collection_view(
    conn: sqlite3.Connection, target_date: date | str | None = None
) -> TodaysCollectionView:
    """Compute today's PKT cash collection and itemized cash entries.

    Uses ``get_daily_summary``, ``list_transactions_between``, ``get_transaction``,
    ``get_customer``, and ``get_item``.

    Reversal netting inspects the original transaction's type and timestamp via
    ``reverses_id``: a cash sale or payment from today reversed today is
    subtracted from today's collection and sets ``has_reversal_today=True``; a
    transaction from an earlier day reversed today does not reduce today's
    collection.
    """
    summary = get_daily_summary(conn, target_date)
    resolved_date = date.fromisoformat(summary.date)
    start_utc = datetime.combine(resolved_date, time.min, tzinfo=_PKT).astimezone(
        timezone.utc
    )
    end_utc = datetime.combine(
        resolved_date + timedelta(days=1), time.min, tzinfo=_PKT
    ).astimezone(timezone.utc)

    txs = list_transactions_between(conn, start_utc, end_utc)
    tx_by_id = {tx.id: tx for tx in txs}
    item_cache: dict[int, Item] = {}
    customer_cache: dict[int, str] = {}

    def _customer_label(cust_id: int | None) -> str:
        if cust_id is None:
            return "walk-in"
        if cust_id not in customer_cache:
            customer_cache[cust_id] = get_customer(conn, cust_id).name
        return customer_cache[cust_id]

    cash_sales = 0
    payments_received = 0
    has_reversal_today = False
    entries: list[CollectionEntryRow] = []

    for tx in txs:
        pkt_dt = _parse_utc_ts(tx.timestamp).astimezone(_PKT)
        time_str = pkt_dt.strftime("%H:%M")

        if tx.type == "cash_sale":
            cash_sales += tx.total_amount
            entries.append(
                CollectionEntryRow(
                    transaction_id=tx.id,
                    time_str=time_str,
                    customer_name=_customer_label(tx.customer_id),
                    description=_describe_transaction(conn, tx, item_cache=item_cache),
                    amount=tx.total_amount,
                    tx_type=tx.type,
                )
            )
        elif tx.type == "payment_received":
            payments_received += tx.total_amount
            entries.append(
                CollectionEntryRow(
                    transaction_id=tx.id,
                    time_str=time_str,
                    customer_name=_customer_label(tx.customer_id),
                    description=_describe_transaction(conn, tx, item_cache=item_cache),
                    amount=tx.total_amount,
                    tx_type=tx.type,
                )
            )
        elif tx.type == "reversal" and tx.reverses_id is not None:
            orig = tx_by_id.get(tx.reverses_id)
            if orig is None:
                orig = get_transaction(conn, tx.reverses_id)
            orig_dt = _parse_utc_ts(orig.timestamp)
            if not (start_utc <= orig_dt < end_utc):
                continue
            if orig.type == "cash_sale":
                cash_sales += tx.total_amount
                has_reversal_today = True
            elif orig.type == "payment_received":
                payments_received += tx.total_amount
                has_reversal_today = True
            else:
                continue

            entries.append(
                CollectionEntryRow(
                    transaction_id=tx.id,
                    time_str=time_str,
                    customer_name=_customer_label(tx.customer_id),
                    description=_describe_transaction(
                        conn, tx, orig=orig, item_cache=item_cache
                    ),
                    amount=tx.total_amount,
                    tx_type=tx.type,
                )
            )

    return TodaysCollectionView(
        date=resolved_date.isoformat(),
        total_collection=cash_sales + payments_received,
        cash_sales=cash_sales,
        payments_received=payments_received,
        has_reversal_today=has_reversal_today,
        entries=tuple(entries),
    )
