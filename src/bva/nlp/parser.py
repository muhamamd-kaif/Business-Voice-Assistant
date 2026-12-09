"""Rule-based Roman-Urdu/English command parser and Phase 2 proposal builder."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Literal

from bva.nlp.normaliser import normalise
from bva.nlp.resolver import ResolutionResult, resolve_customer, resolve_item
from bva.services import (
    LineItemInput,
    Proposal,
    ProposalStore,
    PurchaseLineInput,
    ValidationError,
    create_proposal,
    get_item,
    list_customers,
    list_items,
)

PKT = timezone(timedelta(hours=5), name="PKT")

IntentName = Literal[
    "credit_sale",
    "cash_sale",
    "payment_received",
    "stock_purchase",
    "balance_query",
    "stock_query",
    "daily_summary",
    "undo_last",
    "sale",  # internal pending state: becomes credit_sale/cash_sale once payment_type is known
    "unknown",
]

# "sale" is deliberately NOT a write intent: it can never create a proposal.
WRITE_INTENTS = frozenset(
    {"credit_sale", "cash_sale", "payment_received", "stock_purchase"}
)

_UNITS = frozenset(
    {"kg", "dozen", "packet", "seer", "litre", "piece", "gram", "ml"}
)

# Only these spoken->catalogue unit pairs are converted automatically, as exact
# (numerator, denominator) ratios applied with Decimal. Everything else (e.g. seer)
# must be clarified with the user, never silently changed.
_SAFE_UNIT_CONVERSIONS: dict[tuple[str, str], tuple[int, int]] = {
    ("gram", "kg"): (1, 1000),
    ("kg", "gram"): (1000, 1),
    ("ml", "litre"): (1, 1000),
    ("litre", "ml"): (1000, 1),
}

PAYMENT_TYPE_QUESTION = "Cash hai ya udhaar?"

_KE_VARIANTS = ("ke", "k", "ky", "ki", "ka")
_MEIN_VARIANTS = ("mein", "may", "me", "main", "mai")
_KHATE_VARIANTS = ("khate", "khatay", "khaatay", "khata", "khaa tay", "kha tay")
_LIKH_VERBS = (
    "likh do",
    "likh lo",
    "likh dena",
    "likh dein",
    "likh de",
    "likho",
    "ke naam",
    "k naam",
    "ky naam",
)
_FILLER_WORDS = frozenset({"yr", "yaar", "bhai", "sahab", "zara", "acha"})
_TRAILING_VERBS = frozenset(
    {"hua", "huwa", "hogya", "ho", "gaya", "gya", "hai", "hain", "bana", "banaya"}
)

_CREDIT_CUES = (*_KHATE_VARIANTS, "udhaar", "udhar", "credit")
_CREDIT_VERBS = _LIKH_VERBS
_CASH_CUES = (
    "cash",
    "naqad",
    "nakad",
    "cash sale",
    "becha",
    "beche",
    "bech do",
    "bech dena",
    "de do",
    "de dein",
    "de de",
    "dena",
)
_CASH_EXPLICIT_WORDS = ("cash", "naqad", "nakad", "cash sale", "becha", "beche", "bech do", "bech dena")
_PURCHASE_CUES = (
    "khareeda",
    "khareede",
    "khareed",
    "kharida",
    "kharide",
    "purchase",
    "stock mein daal",
    "stock add",
    "maal aaya",
    "stock aaya",
)
_PAYMENT_CUES = (
    "diye",
    "diya",
    "de diye",
    "wasool",
    "wusool",
    "jama",
    "paid",
    "payment",
    "mile",
    "mila",
    "wapas kiye",
    "wapas kiya",
)
_UNDO_CUES = (
    "undo",
    "galti ho gayi",
    "pichla wapas",
    "pichli wapas",
    "reverse kar",
    "cancel last",
)
_SUMMARY_CUES = (
    "daily summary",
    "aaj ka hisab",
    "aaj ka hisaab",
    "aaj ki sale",
    "aaj ka summary",
    "aaj ki bikri",
    "kal ka hisab",
    "kal ka hisaab",
    "kal ki sale",
    "kal ka summary",
    "total sale",
    "kitni bikri",
    "kitni sale",
    "summary",
)
_BALANCE_WORDS = (
    "hisaab",
    "hisab",
    "udhaar",
    "udhar",
    "baqaya",
    "bakaya",
    "balance",
    "kitna dena",
    "kitne paise",
    "kitny paise",
)
_QUERY_WORDS = (
    "kitna",
    "kitne",
    "kitny",
    "kitni",
    "batao",
    "bata",
    "check",
    "kya hai",
    "hai",
    "hain",
    "hua",
    "hogya",
)
_STOCK_CUES = ("stock", "bacha", "bache", "bachi", "available", "baqi", "baaqi")
_STOCK_QTY_WORDS = ("kitna", "kitne", "kitny", "kitni")

_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_NUMBER_RE = re.compile(r"\b(\d+(?:\.\d+)?)\b")


@dataclass(frozen=True, slots=True)
class ParsedItemSlot:
    """Extracted item slot with optional quantity, unit, and catalogue resolution."""

    raw_name: str
    quantity: Decimal | None
    unit: str | None
    resolution: ResolutionResult | None = None


@dataclass(frozen=True, slots=True)
class ParsedCommand:
    """Structured output of command parsing (rule-based or LLM)."""

    raw_text: str
    normalised_text: str
    intent: IntentName
    understood: bool
    customer_name: str | None = None
    customer_resolution: ResolutionResult | None = None
    items: tuple[ParsedItemSlot, ...] = ()
    amount: int | None = None
    target_date: str | None = None
    missing_slots: tuple[str, ...] = ()
    questions: tuple[str, ...] = ()
    source: Literal["rules", "llm"] = "rules"

    @property
    def is_ready(self) -> bool:
        """Return True when the command is understood and has no missing/ambiguous slots."""
        return self.understood and not self.missing_slots and not self.questions


def _contains_phrase(text: str, phrases: tuple[str, ...]) -> bool:
    for phrase in phrases:
        if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text):
            return True
    return False


def _known_entity_tokens(conn: sqlite3.Connection) -> set[str]:
    """Return lowercased tokens appearing in any DB customer/item name or alias."""
    tokens: set[str] = set()
    for customer in list_customers(conn):
        for term in (customer.name, *customer.aliases):
            tokens.update(term.strip().casefold().split())
    for item in list_items(conn):
        for term in (item.name, *item.aliases):
            tokens.update(term.strip().casefold().split())
    return tokens


def _strip_edge_fillers(norm: str, protected_tokens: set[str]) -> str:
    """Strip filler words only at phrase start/end unless present in protected DB names."""
    tokens = norm.split()
    while tokens and tokens[0] in _FILLER_WORDS and tokens[0] not in protected_tokens:
        tokens.pop(0)
    while tokens and tokens[-1] in _FILLER_WORDS and tokens[-1] not in protected_tokens:
        tokens.pop()
    return " ".join(tokens)


def _strip_unprotected_trailing_verbs(
    fragment: str, protected_tokens: set[str]
) -> str:
    tokens = fragment.split()
    while (
        tokens
        and tokens[-1] in _TRAILING_VERBS
        and tokens[-1] not in protected_tokens
    ):
        tokens.pop()
    return " ".join(tokens).strip()


def _clean_entity_fragment(
    fragment: str,
    stop_words: set[str],
    protected_tokens: set[str] | None = None,
) -> str:
    protected = protected_tokens or set()
    tokens = [
        tok
        for tok in fragment.split()
        if tok not in stop_words or (tok in _TRAILING_VERBS and tok in protected)
    ]
    return " ".join(tokens).strip()


def _resolve_customer_slot(
    conn: sqlite3.Connection,
    customer_name: str | None,
    missing_question: str,
) -> tuple[ResolutionResult | None, list[str], list[str]]:
    if not customer_name:
        return None, ["customer"], [missing_question]

    res = resolve_customer(conn, customer_name)
    if res.status == "not_found":
        return res, [], [f"Customer '{customer_name}' record mein nahi mila. Sahi naam batayein?"]
    if res.status == "ambiguous":
        options = ", ".join(c.name for c in res.candidates)
        return res, [], [f"Customer '{customer_name}' se aik se zyada naam milte hain: {options}. Konsa customer hai?"]
    return res, [], []


def _format_quantity(quantity: Decimal) -> str:
    if quantity == quantity.to_integral_value():
        return str(int(quantity))
    return format(quantity.normalize(), "f")


def _reconcile_unit(
    slot: ParsedItemSlot, catalogue_name: str, catalogue_unit: str
) -> tuple[ParsedItemSlot, str | None]:
    """Compare the spoken unit with the catalogue unit.

    Returns the (possibly converted) slot and an optional clarification question.
    Only gram<->kg and ml<->litre are converted automatically (Decimal, exact);
    any other mismatch (including seer) is left untouched and turned into a question.
    """
    if slot.unit is None or slot.unit == catalogue_unit:
        return slot, None

    ratio = _SAFE_UNIT_CONVERSIONS.get((slot.unit, catalogue_unit))
    if ratio is not None:
        if slot.quantity is None:
            return replace(slot, unit=catalogue_unit), None
        numerator, denominator = ratio
        converted = slot.quantity * Decimal(numerator) / Decimal(denominator)
        return replace(slot, quantity=converted, unit=catalogue_unit), None

    label = catalogue_name[:1].upper() + catalogue_name[1:]
    if slot.quantity is None:
        question = f"{label} {catalogue_unit} mein hota hai, kitne {catalogue_unit} likhun?"
    else:
        question = (
            f"{label} {catalogue_unit} mein hota hai, "
            f"{_format_quantity(slot.quantity)} {catalogue_unit} likhun?"
        )
    return slot, question


def _resolve_item_slots(
    conn: sqlite3.Connection,
    slots: list[ParsedItemSlot],
    missing_item_question: str,
) -> tuple[tuple[ParsedItemSlot, ...], list[str], list[str]]:
    if not slots:
        return (), ["items"], [missing_item_question]

    resolved_slots: list[ParsedItemSlot] = []
    missing: list[str] = []
    questions: list[str] = []

    for slot in slots:
        if not slot.raw_name:
            if "items" not in missing:
                missing.append("items")
            questions.append(missing_item_question)
            resolved_slots.append(slot)
            continue

        res = resolve_item(conn, slot.raw_name)
        enriched = ParsedItemSlot(
            raw_name=slot.raw_name,
            quantity=slot.quantity,
            unit=slot.unit,
            resolution=res,
        )
        unit_question: str | None = None
        if res.match is not None:
            catalogue_item = get_item(conn, res.match.id)
            enriched, unit_question = _reconcile_unit(
                enriched, catalogue_item.name, catalogue_item.unit
            )
        resolved_slots.append(enriched)
        if unit_question is not None:
            questions.append(unit_question)

        if res.status == "not_found":
            questions.append(
                f"Item '{slot.raw_name}' catalogue mein nahi mila. Konsa item likhna hai?"
            )
        elif res.status == "ambiguous":
            options = ", ".join(c.name for c in res.candidates)
            questions.append(
                f"Item '{slot.raw_name}' se aik se zyada items milte hain: {options}. Konsa chahiye?"
            )

        if enriched.quantity is None:
            if "quantity" not in missing:
                missing.append("quantity")
            if unit_question is None:
                item_label = res.match.name if res.match else slot.raw_name
                questions.append(f"'{item_label}' ki kitni miqdar chahiye?")

    return tuple(resolved_slots), missing, questions


def _parse_item_segment(segment: str) -> ParsedItemSlot | None:
    tokens = segment.strip().split()
    if not tokens:
        return None

    stop = {
        "aur",
        "and",
        *_MEIN_VARIANTS,
        "par",
        "pe",
        *_KE_VARIANTS,
        "ko",
        "se",
        "likh",
        "do",
        "lo",
        "dena",
        "dein",
        "de",
        "bech",
        "becha",
        "beche",
        "cash",
        "naqad",
        "nakad",
        "sale",
        "udhaar",
        "udhar",
        "khate",
        "khatay",
        "khaatay",
        "khata",
        "khaa",
        "tay",
        "khareeda",
        "khareede",
        "khareed",
        "kharida",
        "kharide",
        "purchase",
        "stock",
        "daal",
        "dal",
        "aaya",
        "add",
        "maal",
        "hai",
        "hain",
        "please",
        "bhi",
        "liya",
        "diye",
    }
    # Strip leading stop words before reading leading quantity/unit
    while tokens and tokens[0] in stop:
        tokens.pop(0)
    if not tokens:
        return None

    quantity: Decimal | None = None
    unit: str | None = None
    idx = 0

    if _NUMBER_RE.match(tokens[0]):
        try:
            quantity = Decimal(tokens[0])
        except InvalidOperation:
            quantity = None
        idx = 1

    if idx < len(tokens) and tokens[idx] in _UNITS:
        unit = tokens[idx]
        idx += 1

    # Also allow trailing quantity/unit like "chawal 2 kg"
    name_tokens = tokens[idx:]
    if quantity is None and len(name_tokens) >= 2 and _NUMBER_RE.match(name_tokens[-1]):
        quantity = Decimal(name_tokens[-1])
        name_tokens = name_tokens[:-1]
    elif (
        quantity is None
        and len(name_tokens) >= 3
        and name_tokens[-1] in _UNITS
        and _NUMBER_RE.match(name_tokens[-2])
    ):
        unit = name_tokens[-1]
        quantity = Decimal(name_tokens[-2])
        name_tokens = name_tokens[:-2]

    raw_name = " ".join(t for t in name_tokens if t not in stop).strip()
    if not raw_name and quantity is None:
        return None
    return ParsedItemSlot(raw_name=raw_name, quantity=quantity, unit=unit)


def _extract_customer_and_item_text(
    conn: sqlite3.Connection, norm: str, protected_tokens: set[str]
) -> tuple[str | None, str]:
    # 1. "<customer> <ke-variant> <khate-variant> [<mein-variant>] ..."
    match = re.search(
        r"\b([a-z0-9.\s]{1,60}?)\s+"
        r"(?:ke|k|ky|ki|ka)\s+"
        r"(?:khaa\s+tay|kha\s+tay|khate|khatay|khaatay|khata|naam)"
        r"(?:\s+(?:mein|may|me|main|mai))?\b",
        norm,
    )
    if match:
        candidate = match.group(1).strip()
        if " aur " in candidate:
            after_aur = candidate.rsplit(" aur ", 1)[-1].strip()
            parts = after_aur.split()
            if parts and (_NUMBER_RE.match(parts[0]) or parts[0] in _UNITS):
                customer = _pick_customer_suffix(conn, parts)
            else:
                customer = after_aur
        else:
            parts = candidate.split()
            if parts and _NUMBER_RE.match(parts[0]):
                customer = _pick_customer_suffix(conn, parts)
            else:
                customer = candidate

        customer = _strip_unprotected_trailing_verbs(customer, protected_tokens)
        if customer:
            span_start = match.start(1) + match.group(1).rfind(customer)
            item_part = (norm[:span_start] + " " + norm[match.end():]).strip()
            return customer, item_part

    # 2. "<customer> ko <items>"
    match_ko = re.match(r"^([a-z]+(?:\s+[a-z]+)?)\s+ko\s+(.+)$", norm)
    if match_ko:
        customer = _strip_unprotected_trailing_verbs(
            match_ko.group(1).strip(), protected_tokens
        )
        return customer or None, match_ko.group(2).strip()

    # 3. "<customer> <ka-variant> <items> udhaar"
    match_ka = re.match(
        r"^([a-z]+(?:\s+[a-z]+)?)\s+(?:ka|ke|k|ky|ki)\s+(.+)$", norm
    )
    if match_ka:
        customer = _strip_unprotected_trailing_verbs(
            match_ka.group(1).strip(), protected_tokens
        )
        return customer or None, match_ka.group(2).strip()

    return None, norm


def _pick_customer_suffix(conn: sqlite3.Connection, parts: list[str]) -> str:
    """Extract trailing customer name from a segment like '1 dozen anday ali raza'."""
    # Skip leading quantity + optional unit + at least one item token
    start_idx = 1
    if start_idx < len(parts) and parts[start_idx] in _UNITS:
        start_idx += 1
    min_item_end = start_idx + 1
    if len(parts) <= min_item_end:
        return ""

    tail = parts[min_item_end:]
    # Prefer the longest suffix (up to 3 words) that resolves to a known customer
    for size in range(min(3, len(tail)), 0, -1):
        candidate = " ".join(tail[-size:])
        res = resolve_customer(conn, candidate)
        if res.status in ("exact", "fuzzy", "ambiguous"):
            return candidate
    return " ".join(tail[-1:])


def _parse_sale_items_list(item_text: str) -> list[ParsedItemSlot]:
    cleaned = re.sub(
        r"\b(?:mein|may|me|main|mai|likh\s+do|likh\s+lo|likh\s+dena|likh\s+dein|likh\s+de|likho|"
        r"khaa\s+tay|kha\s+tay|khate|khatay|khaatay|khata|udhaar|udhar|"
        r"cash\s+sale|cash|naqad|nakad|bech\s+do|bech\s+dena|becha|beche|sale|"
        r"stock\s+purchase|stock\s+mein\s+daal\s+do|stock\s+mein\s+daal|stock\s+add|"
        r"khareed\s+liya|khareeda|khareede|khareed|kharida|kharide|purchase|"
        r"aaya\s+hai|aaya|de\s+do|de\s+dein|de\s+dena|dena|kar\s+do|kar\s+lo)\b",
        " ",
        item_text,
    )
    raw_segments = [seg.strip() for seg in re.split(r"\b(?:aur|and)\b", cleaned) if seg.strip()]
    segments: list[str] = []
    for seg in raw_segments:
        # Split whenever a new quantity starts after an existing quantity+item in the same segment
        # (e.g. "2 dozen ande 2 kg doodh" -> ["2 dozen ande", "2 kg doodh"]),
        # while preserving single trailing-quantity items like "chawal 2 kg".
        if re.match(r"^(?:(?:mein|may|me|main|mai)\s+)*\d+(?:\.\d+)?\b", seg):
            sub_segs = [s.strip() for s in re.split(r"\s+(?=\d+(?:\.\d+)?\b)", seg) if s.strip()]
            segments.extend(sub_segs)
        else:
            segments.append(seg)

    slots: list[ParsedItemSlot] = []
    for seg in segments:
        parsed_slot = _parse_item_segment(seg)
        if parsed_slot is not None:
            slots.append(parsed_slot)
    return slots


def _parse_undo(raw_text: str, norm: str) -> ParsedCommand:
    return ParsedCommand(
        raw_text=raw_text,
        normalised_text=norm,
        intent="undo_last",
        understood=True,
    )


def _parse_daily_summary(raw_text: str, norm: str) -> ParsedCommand:
    date_match = _ISO_DATE_RE.search(norm)
    target_date: str | None = None
    if date_match:
        target_date = date_match.group(1)
    elif re.search(r"\bkal\b", norm):
        target_date = (datetime.now(PKT).date() - timedelta(days=1)).isoformat()

    return ParsedCommand(
        raw_text=raw_text,
        normalised_text=norm,
        intent="daily_summary",
        understood=True,
        target_date=target_date,
    )


def _parse_balance_query(
    conn: sqlite3.Connection,
    raw_text: str,
    norm: str,
    protected_tokens: set[str],
) -> ParsedCommand:
    # Prefer extracting the customer name cleanly from the left side of "<name> <particle> <query>"
    # so trailing/predicate words like "hua", "hogya", or "hai" never leak into the name,
    # while protected tokens inside the customer name (e.g. "Zia Hai") stay intact.
    prefix_match = re.match(
        r"^(.+?)\s+(?:ka|ke|k|ky|ki|ne)\s+"
        r"(?:kitna|kitne|kitny|kitni|hisaab|hisab|udhaar|udhar|"
        r"balance|baqaya|bakaya|khata|khate|khatay|khaatay|paise|dena)\b",
        norm,
    )
    if prefix_match:
        customer_name = (
            _strip_unprotected_trailing_verbs(
                prefix_match.group(1).strip(), protected_tokens
            )
            or None
        )
    else:
        stop = {
            *_KE_VARIANTS,
            *_MEIN_VARIANTS,
            "ne",
            "ko",
            "se",
            "kitna",
            "kitne",
            "kitny",
            "kitni",
            "udhaar",
            "udhar",
            "balance",
            "khata",
            "khate",
            "khatay",
            "khaatay",
            "hisaab",
            "hisab",
            "baqaya",
            "bakaya",
            "paise",
            "rupay",
            "rs",
            "batao",
            "bata",
            "check",
            "karo",
            "kar",
            "do",
            "dena",
            "total",
            "mera",
            "abhi",
            *_TRAILING_VERBS,
        }
        cleaned = _clean_entity_fragment(norm, stop, protected_tokens)
        customer_name = _strip_unprotected_trailing_verbs(cleaned, protected_tokens) or None

    res, missing, questions = _resolve_customer_slot(
        conn,
        customer_name,
        "Kis customer ka udhaar balance dekhna hai?",
    )
    return ParsedCommand(
        raw_text=raw_text,
        normalised_text=norm,
        intent="balance_query",
        understood=True,
        customer_name=customer_name,
        customer_resolution=res,
        missing_slots=tuple(missing),
        questions=tuple(questions),
    )


def _parse_stock_query(
    conn: sqlite3.Connection, raw_text: str, norm: str
) -> ParsedCommand:
    stop = {
        "ka",
        "ke",
        "ki",
        "mein",
        "me",
        "stock",
        "kitna",
        "kitne",
        "kitni",
        "bacha",
        "bache",
        "bachi",
        "baqi",
        "baaqi",
        "available",
        "hai",
        "hain",
        "batao",
        "bata",
        "check",
        "karo",
        "kar",
        "do",
        "dukaan",
        "shop",
        "abhi",
    }
    item_name = _clean_entity_fragment(norm, stop)
    if not item_name:
        return ParsedCommand(
            raw_text=raw_text,
            normalised_text=norm,
            intent="stock_query",
            understood=True,
            missing_slots=("item",),
            questions=("Kis item ka stock dekhna hai?",),
        )

    res = resolve_item(conn, item_name)
    questions: list[str] = []
    if res.status == "not_found":
        questions.append(f"Item '{item_name}' catalogue mein nahi mila. Konsa item check karna hai?")
    elif res.status == "ambiguous":
        options = ", ".join(c.name for c in res.candidates)
        questions.append(
            f"Item '{item_name}' se aik se zyada items milte hain: {options}. Konsa item hai?"
        )

    return ParsedCommand(
        raw_text=raw_text,
        normalised_text=norm,
        intent="stock_query",
        understood=True,
        items=(ParsedItemSlot(raw_name=item_name, quantity=None, unit=None, resolution=res),),
        questions=tuple(questions),
    )


def _parse_payment_received(
    conn: sqlite3.Connection,
    raw_text: str,
    norm: str,
    protected_tokens: set[str],
) -> ParsedCommand:
    amount: int | None = None
    questions: list[str] = []
    missing: list[str] = []

    num_matches = _NUMBER_RE.findall(norm)
    cleaned_for_name = norm
    if num_matches:
        raw_num = num_matches[0]
        if "." in raw_num:
            questions.append(
                f"Raqam whole rupees (integer) mein batayein, '{raw_num}' nahi."
            )
        else:
            parsed_amt = int(raw_num)
            if parsed_amt <= 0:
                questions.append("Payment ki raqam 0 se zyada honi chahiye.")
            else:
                amount = parsed_amt
        cleaned_for_name = re.sub(rf"\b{re.escape(raw_num)}\b", " ", cleaned_for_name, count=1)
    else:
        missing.append("amount")
        questions.append("Kitne rupay wasool hue?")

    stop = {
        "ne",
        "se",
        "ko",
        *_KE_VARIANTS,
        *_MEIN_VARIANTS,
        "diye",
        "diya",
        "de",
        "wasool",
        "wusool",
        "kiye",
        "kiya",
        "jama",
        "karwaye",
        "karwaya",
        "kar",
        "do",
        "paid",
        "payment",
        "mile",
        "mila",
        "wapas",
        "rupay",
        "rupees",
        "rs",
        "paise",
        "udhaar",
        "udhar",
        "khate",
        "khatay",
        "khaatay",
        "hue",
        "hui",
        *_TRAILING_VERBS,
    }
    cleaned = _clean_entity_fragment(cleaned_for_name, stop, protected_tokens)
    customer_name = _strip_unprotected_trailing_verbs(cleaned, protected_tokens) or None
    res, cust_missing, cust_questions = _resolve_customer_slot(
        conn,
        customer_name,
        "Kis customer ne payment ki hai?",
    )
    missing.extend(cust_missing)
    questions.extend(cust_questions)

    return ParsedCommand(
        raw_text=raw_text,
        normalised_text=norm,
        intent="payment_received",
        understood=True,
        customer_name=customer_name,
        customer_resolution=res,
        amount=amount,
        missing_slots=tuple(missing),
        questions=tuple(questions),
    )


def _parse_stock_purchase(
    conn: sqlite3.Connection, raw_text: str, norm: str
) -> ParsedCommand:
    amount: int | None = None
    item_text = norm

    # Optional total cost like "2400 mein" or "rs 2400" or "cost 2400"
    cost_match = re.search(
        r"(?:\b(?:rs|rupay|cost)\s+(\d+(?:\.\d+)?)\b|\b(\d+(?:\.\d+)?)\s+(?:mein|rs|rupay)\b)",
        norm,
    )
    questions: list[str] = []
    if cost_match:
        raw_cost = cost_match.group(1) or cost_match.group(2)
        if "." in raw_cost:
            questions.append(
                f"Khareed ki qeemat whole rupees (integer) mein batayein, '{raw_cost}' nahi."
            )
        else:
            amount = int(raw_cost)
        item_text = (norm[: cost_match.start()] + " " + norm[cost_match.end() :]).strip()

    raw_slots = _parse_sale_items_list(item_text)
    resolved_slots, missing, item_questions = _resolve_item_slots(
        conn,
        raw_slots,
        "Stock purchase ke liye konsa item aur kitni miqdar add karni hai?",
    )
    questions.extend(item_questions)

    return ParsedCommand(
        raw_text=raw_text,
        normalised_text=norm,
        intent="stock_purchase",
        understood=True,
        items=resolved_slots,
        amount=amount,
        missing_slots=tuple(missing),
        questions=tuple(questions),
    )


PaymentType = Literal["credit", "cash"]


def decide_payment_type(
    norm: str, customer_present: bool
) -> PaymentType | None:
    """Decide credit vs cash for a sale; the single shared rule (reusable by an LLM layer).

    - Explicit credit cues (khate/udhaar/likh do ...) -> "credit".
    - Explicit cash cues (cash/naqad/becha ...) -> "cash".
    - Both kinds of cue (contradiction) -> None (ask).
    - No cue: a walk-in sale (no customer named) is "cash"; if a customer is named
      it is None, so the caller must ask "Cash hai ya udhaar?" instead of guessing.
    """
    credit_cue = _contains_phrase(norm, _CREDIT_CUES) or _contains_phrase(
        norm, _CREDIT_VERBS
    )
    cash_cue = _contains_phrase(norm, _CASH_EXPLICIT_WORDS)
    if credit_cue and cash_cue:
        return None
    if credit_cue:
        return "credit"
    if cash_cue:
        return "cash"
    return None if customer_present else "cash"


def _parse_sale(
    conn: sqlite3.Connection,
    raw_text: str,
    norm: str,
    *,
    protected_tokens: set[str],
) -> ParsedCommand:
    customer_name, item_text = _extract_customer_and_item_text(
        conn, norm, protected_tokens
    )
    payment_type = decide_payment_type(norm, customer_present=customer_name is not None)
    intent: IntentName = (
        "sale"
        if payment_type is None
        else ("credit_sale" if payment_type == "credit" else "cash_sale")
    )
    raw_slots = _parse_sale_items_list(item_text)

    resolved_slots, item_missing, item_questions = _resolve_item_slots(
        conn,
        raw_slots,
        "Konse items aur kitni miqdar likhni hai?",
    )

    missing = list(item_missing)
    questions = list(item_questions)
    customer_res: ResolutionResult | None = None

    if intent == "credit_sale":
        customer_res, cust_missing, cust_questions = _resolve_customer_slot(
            conn,
            customer_name,
            "Kis customer ke khate mein likhna hai?",
        )
        missing.extend(cust_missing)
        questions.extend(cust_questions)
    elif intent == "cash_sale" and customer_name is not None:
        resolved_cash_cust = resolve_customer(conn, customer_name)
        if resolved_cash_cust.status in ("exact", "fuzzy") and resolved_cash_cust.match is not None:
            customer_res = resolved_cash_cust
    elif customer_name is not None:
        customer_res, _, cust_questions = _resolve_customer_slot(
            conn,
            customer_name,
            "",
        )
        questions.extend(cust_questions)

    if intent == "sale":
        missing.append("payment_type")
        questions.append(PAYMENT_TYPE_QUESTION)

    return ParsedCommand(
        raw_text=raw_text,
        normalised_text=norm,
        intent=intent,
        understood=True,
        customer_name=customer_name,
        customer_resolution=customer_res,
        items=resolved_slots,
        missing_slots=tuple(missing),
        questions=tuple(questions),
    )


def parse_command(conn: sqlite3.Connection, text: str) -> ParsedCommand:
    """Parse a Roman-Urdu/English command into a validated intent, slots, and clarifying questions."""
    raw_norm = normalise(text)
    protected_tokens = _known_entity_tokens(conn)
    norm = _strip_edge_fillers(raw_norm, protected_tokens)
    if not norm:
        return ParsedCommand(
            raw_text=text,
            normalised_text="",
            intent="unknown",
            understood=False,
            questions=("Command khali hai. Dobara bolen ya likhen.",),
        )

    has_number = bool(_NUMBER_RE.search(norm))
    has_credit = _contains_phrase(norm, _CREDIT_CUES) or _contains_phrase(
        norm, _CREDIT_VERBS
    )
    has_explicit_cash = _contains_phrase(norm, _CASH_EXPLICIT_WORDS)
    has_give_sale = _contains_phrase(norm, ("de do", "de dein", "de de", "dena")) and has_number
    has_cash = has_explicit_cash or has_give_sale
    has_purchase = _contains_phrase(norm, _PURCHASE_CUES)
    has_payment = _contains_phrase(norm, _PAYMENT_CUES)
    has_balance = _contains_phrase(norm, _BALANCE_WORDS)
    has_query = _contains_phrase(norm, _QUERY_WORDS)
    has_stock = _contains_phrase(norm, _STOCK_CUES)

    # 1. Undo
    if "undo" in norm.split() or (
        _contains_phrase(norm, _UNDO_CUES) and not has_number and not has_credit
    ):
        return _parse_undo(text, norm)

    # 2. Daily summary
    if _contains_phrase(norm, _SUMMARY_CUES) and not (has_credit or has_purchase):
        return _parse_daily_summary(text, norm)

    # 3. Balance query (check before credit_sale because "udhaar" appears in both)
    has_credit_write_verb = _contains_phrase(
        norm, ("likh", "likho", "udhaar do", "udhar do", "khate mein", "khatay may")
    )
    if (
        has_balance
        and (has_query or not has_credit_write_verb)
        and not has_number
        and not has_payment
        and not has_credit_write_verb
    ):
        return _parse_balance_query(conn, text, norm, protected_tokens)

    # 4. Stock query
    has_stock_qty_q = _contains_phrase(norm, _STOCK_QTY_WORDS)
    if (has_stock or (has_stock_qty_q and not has_balance and not has_payment)) and not (
        has_credit or has_cash or has_purchase or has_payment or has_number
    ):
        return _parse_stock_query(conn, text, norm)

    # 5. Stock purchase
    if has_purchase:
        return _parse_stock_purchase(conn, text, norm)

    # 6. Payment received (allow "khate mein" with jama/wasool/paid when no units are present)
    has_unit = any(tok in _UNITS for tok in norm.split())
    if has_payment and (
        not has_credit
        or (
            not has_unit
            and _contains_phrase(
                norm, ("jama", "wasool", "wusool", "paid", "payment", "mile", "mila")
            )
        )
    ) and not has_cash:
        return _parse_payment_received(conn, text, norm, protected_tokens)

    # 7. Sale (credit, cash, or the internal pending "sale" state when payment_type is unknown)
    if has_credit or has_cash:
        return _parse_sale(conn, text, norm, protected_tokens=protected_tokens)

    return ParsedCommand(
        raw_text=text,
        normalised_text=norm,
        intent="unknown",
        understood=False,
        questions=(
            "Maaf kijiye, yeh baat samajh nahi aayi. Kya aap sale, payment, stock ya hisab puchna chahte hain?",
        ),
    )


def proposal_from_parsed(
    conn: sqlite3.Connection,
    store: ProposalStore,
    parsed: ParsedCommand,
    *,
    allow_new_customer: bool = False,
    force_new_customer: bool = False,
    selected_customer_id: int | None = None,
    pending_customer_name: str | None = None,
    pending_customer_phone: str | None = None,
) -> Proposal:
    """Convert a fully resolved write-intent ParsedCommand into a Phase 2 Proposal (preview only)."""
    if force_new_customer and selected_customer_id is not None:
        raise ValidationError(
            "Cannot combine force_new_customer with selected_customer_id."
        )
    if not parsed.understood or parsed.intent == "unknown":
        raise ValidationError(
            parsed.questions[0]
            if parsed.questions
            else "Cannot create proposal from an ununderstood command."
        )

    if parsed.intent == "sale":
        raise ValidationError(
            parsed.questions[-1] if parsed.questions else PAYMENT_TYPE_QUESTION
        )

    if parsed.intent not in WRITE_INTENTS:
        raise ValidationError(
            f"Intent {parsed.intent!r} is read-only/non-proposal and cannot create a transaction proposal."
        )

    non_customer_missing = [m for m in parsed.missing_slots if m != "customer"]
    if non_customer_missing:
        reason = (
            parsed.questions[0]
            if parsed.questions
            else f"Missing or ambiguous slots: {', '.join(parsed.missing_slots)}."
        )
        raise ValidationError(reason)

    customer_id: int | None = selected_customer_id
    if (
        customer_id is None
        and not force_new_customer
        and parsed.customer_resolution
        and parsed.customer_resolution.match
    ):
        customer_id = parsed.customer_resolution.match.id

    pending_name: str | None = None
    if parsed.intent == "credit_sale" and customer_id is None:
        candidate_name = (pending_customer_name or parsed.customer_name or "").strip()
        if allow_new_customer and candidate_name:
            pending_name = candidate_name
        elif not parsed.is_ready:
            reason = (
                parsed.questions[0]
                if parsed.questions
                else f"Missing or ambiguous slots: {', '.join(parsed.missing_slots)}."
            )
            raise ValidationError(reason)
    elif not parsed.is_ready and selected_customer_id is None:
        reason = (
            parsed.questions[0]
            if parsed.questions
            else f"Missing or ambiguous slots: {', '.join(parsed.missing_slots)}."
        )
        raise ValidationError(reason)

    if parsed.intent in ("credit_sale", "cash_sale"):
        sale_lines = [
            LineItemInput(
                item_id=slot.resolution.match.id,  # type: ignore[union-attr]
                quantity=slot.quantity,  # type: ignore[arg-type]
            )
            for slot in parsed.items
        ]
        return create_proposal(
            conn,
            store,
            tx_type=parsed.intent,
            customer_id=customer_id,
            pending_customer_name=pending_name,
            pending_customer_phone=pending_customer_phone if pending_name else None,
            sale_lines=sale_lines,
            source_text=parsed.raw_text,
        )

    if parsed.intent == "payment_received":
        return create_proposal(
            conn,
            store,
            tx_type="payment_received",
            customer_id=customer_id,
            amount=parsed.amount,
            source_text=parsed.raw_text,
        )

    # stock_purchase
    unit_cost = 0
    if parsed.amount is not None and len(parsed.items) == 1:
        qty = parsed.items[0].quantity
        if qty is not None and qty > 0:
            per_unit = Decimal(parsed.amount) / qty
            if per_unit == per_unit.to_integral_value():
                unit_cost = int(per_unit)

    purchase_lines = [
        PurchaseLineInput(
            item_id=slot.resolution.match.id,  # type: ignore[union-attr]
            quantity=slot.quantity,  # type: ignore[arg-type]
            unit_cost=unit_cost,
        )
        for slot in parsed.items
    ]
    return create_proposal(
        conn,
        store,
        tx_type="stock_purchase",
        purchase_lines=purchase_lines,
        source_text=parsed.raw_text,
    )
