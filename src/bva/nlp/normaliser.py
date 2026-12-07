"""Pure text normalisation for Urdu/Roman-Urdu shop commands."""

from __future__ import annotations

import re
from decimal import Decimal

_URDU_DIGIT_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫", "01234567890123456789.")

_UNIT_MAP: dict[str, str] = {
    "kilo": "kg",
    "kilos": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "kg": "kg",
    "kgs": "kg",
    "dozen": "dozen",
    "dozens": "dozen",
    "darjan": "dozen",
    "darjans": "dozen",
    "packet": "packet",
    "packets": "packet",
    "pack": "packet",
    "packs": "packet",
    "pkt": "packet",
    "pkts": "packet",
    "seer": "seer",
    "seers": "seer",
    "ser": "seer",
    "litre": "litre",
    "litres": "litre",
    "liter": "litre",
    "liters": "litre",
    "ltr": "litre",
    "ltrs": "litre",
    "piece": "piece",
    "pieces": "piece",
    "pcs": "piece",
    "pc": "piece",
    "adad": "piece",
    "ml": "ml",
    "mls": "ml",
    "millilitre": "ml",
    "millilitres": "ml",
    "milliliter": "ml",
    "milliliters": "ml",
    "gram": "gram",
    "grams": "gram",
    "gm": "gram",
    "gms": "gram",
}

_CARDINAL_WORDS: dict[str, Decimal] = {
    "ek": Decimal("1"),
    "aik": Decimal("1"),
    "do": Decimal("2"),
    "teen": Decimal("3"),
    "char": Decimal("4"),
    "chaar": Decimal("4"),
    "panch": Decimal("5"),
    "paanch": Decimal("5"),
    "chhe": Decimal("6"),
    "chhay": Decimal("6"),
    "che": Decimal("6"),
    "saat": Decimal("7"),
    "aath": Decimal("8"),
    "ath": Decimal("8"),
    "nau": Decimal("9"),
    "das": Decimal("10"),
    "gyarah": Decimal("11"),
    "barah": Decimal("12"),
    "pandrah": Decimal("15"),
    "bees": Decimal("20"),
    "pachees": Decimal("25"),
    "pachis": Decimal("25"),
    "tees": Decimal("30"),
    "chalis": Decimal("40"),
    "pachas": Decimal("50"),
    "pachaas": Decimal("50"),
    "saath": Decimal("60"),
    "sattar": Decimal("70"),
    "assi": Decimal("80"),
    "nabbe": Decimal("90"),
}

_STANDALONE_FRACTIONS: dict[str, Decimal] = {
    "pau": Decimal("0.25"),
    "paao": Decimal("0.25"),
    "adha": Decimal("0.5"),
    "aadha": Decimal("0.5"),
    "adhi": Decimal("0.5"),
    "aadhi": Decimal("0.5"),
    "pauna": Decimal("0.75"),
    "paona": Decimal("0.75"),
    "sawa": Decimal("1.25"),
    "derh": Decimal("1.5"),
    "daerh": Decimal("1.5"),
    "dhai": Decimal("2.5"),
    "dhaai": Decimal("2.5"),
}

_PREFIX_FRACTION_DELTAS: dict[str, Decimal] = {
    "sawa": Decimal("0.25"),
    "sadhe": Decimal("0.5"),
    "saadhe": Decimal("0.5"),
    "sarhe": Decimal("0.5"),
    "paune": Decimal("-0.25"),
    "paone": Decimal("-0.25"),
}

_MULTIPLIERS: dict[str, Decimal] = {
    "sau": Decimal("100"),
    "so": Decimal("100"),
    "hazar": Decimal("1000"),
    "hazaar": Decimal("1000"),
}

# Preceding Urdu verb stems after which "do" means the verb "give/do", not 2.
_VERB_STEMS_BEFORE_DO = frozenset(
    {
        "likh",
        "kar",
        "de",
        "bech",
        "bana",
        "bhej",
        "bata",
        "rakh",
        "daal",
        "dal",
        "kat",
        "kaat",
        "jama",
        "nikal",
        "chhod",
        "maaf",
        "wapas",
        "udhaar",
        "udhar",
    }
)

# Preceding words after which "no" means negation, not 9.
_NEGATION_CONTEXT_FOR_NO = frozenset({"yes", "or"})

_NUMERIC_TOKEN_RE = re.compile(r"^\d+(?:\.\d+)?$")
_PUNCTUATION_RE = re.compile(r"[,،۔?!;:\"'()\[\]{}=*~+/\\]+")


def _format_decimal(value: Decimal) -> str:
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")


def _parse_base_number(
    token: str,
    prev_token: str | None,
    *,
    is_trailing: bool = False,
) -> Decimal | None:
    if _NUMERIC_TOKEN_RE.match(token):
        return Decimal(token)
    if token == "do":
        if prev_token in _VERB_STEMS_BEFORE_DO:
            return None
        if is_trailing and prev_token is not None and prev_token not in _PREFIX_FRACTION_DELTAS:
            return None
    return _CARDINAL_WORDS.get(token)


def _consume_compound_number(
    tokens: list[str],
    index: int,
) -> tuple[Decimal, int] | None:
    """Try to parse a number/fraction/multiplier expression starting at tokens[index]."""
    token = tokens[index]
    prev_token = tokens[index - 1] if index > 0 else None

    # Prefix modifier: sawa <N>, sadhe <N>, paune <N>
    if token in _PREFIX_FRACTION_DELTAS:
        delta = _PREFIX_FRACTION_DELTAS[token]
        if index + 1 < len(tokens):
            base = _parse_base_number(tokens[index + 1], token)
            if base is not None and base >= 1:
                value = base + delta
                consumed = 2
                # Support e.g. "sawa do sau" -> 225, "sadhe teen hazar" -> 3500
                if index + 2 < len(tokens) and tokens[index + 2] in _MULTIPLIERS:
                    value = value * _MULTIPLIERS[tokens[index + 2]]
                    consumed = 3
                return value, index + consumed
        if token in _STANDALONE_FRACTIONS:
            return _STANDALONE_FRACTIONS[token], index + 1
        return None

    # Standalone fraction words: adha, derh, dhai, pau, pauna
    if token in _STANDALONE_FRACTIONS:
        value = _STANDALONE_FRACTIONS[token]
        if index + 1 < len(tokens) and tokens[index + 1] in _MULTIPLIERS:
            value = value * _MULTIPLIERS[tokens[index + 1]]
            return value, index + 2
        return value, index + 1

    # Cardinal word or digit token (optionally followed by multipliers / additions)
    is_trailing = index == len(tokens) - 1
    base = _parse_base_number(token, prev_token, is_trailing=is_trailing)
    if base is None:
        return None

    # Leave pure digit tokens untouched if not followed by a word multiplier
    if _NUMERIC_TOKEN_RE.match(token) and (
        index + 1 >= len(tokens) or tokens[index + 1] not in _MULTIPLIERS
    ):
        return None

    pos = index + 1
    total = Decimal("0")
    current = base
    while pos < len(tokens):
        nxt = tokens[pos]
        if nxt in _MULTIPLIERS:
            current = current * _MULTIPLIERS[nxt]
            total += current
            current = Decimal("0")
            pos += 1
            # Optional trailing cardinal after multiplier, e.g. "ek sau pachas"
            if pos < len(tokens):
                trailing = _parse_base_number(tokens[pos], tokens[pos - 1])
                if trailing is not None and not _NUMERIC_TOKEN_RE.match(tokens[pos]):
                    current = trailing
                    pos += 1
                    continue
        else:
            break

    total += current
    return total, pos


def normalise(text: str) -> str:
    """Normalise Urdu/Roman-Urdu text into lowercase ASCII digits, Decimal values, and canonical units."""
    cleaned = text.translate(_URDU_DIGIT_TRANS).strip().lower()
    if not cleaned:
        return ""

    # Remove punctuation except decimal points inside numbers
    cleaned = _PUNCTUATION_RE.sub(" ", cleaned)
    # Strip trailing dots not part of a decimal number
    cleaned = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", cleaned)
    # Separate attached units or currency markers like "2kg" or "500rs"
    cleaned = re.sub(
        r"(\d+(?:\.\d+)?)(kilo|kilos|kilogram|kilograms|kgs|kg|dozen|dozens|darjan|"
        r"packet|packets|pack|packs|pkt|pkts|seer|seers|ser|litre|litres|liter|liters|"
        r"ltr|ltrs|piece|pieces|pcs|pc|adad|gram|grams|gms|gm|"
        r"millilitres|millilitre|milliliters|milliliter|mls|ml|rs|rupay|rupees)\b",
        r"\1 \2",
        cleaned,
    )
    tokens = cleaned.split()

    out: list[str] = []
    i = 0
    while i < len(tokens):
        parsed = _consume_compound_number(tokens, i)
        if parsed is not None:
            value, next_i = parsed
            out.append(_format_decimal(value))
            i = next_i
            continue

        unit = _UNIT_MAP.get(tokens[i])
        if unit is not None:
            out.append(unit)
        else:
            out.append(tokens[i])
        i += 1

    return " ".join(out)
