"""Table-driven tests for Phase 3a normalisation, fuzzy entity resolution, and rule-based parsing."""

from __future__ import annotations

import sqlite3
from decimal import Decimal

import pytest

from bva.nlp import (
    ParsedCommand,
    normalise,
    parse_command,
    proposal_from_parsed,
    resolve_customer,
    resolve_item,
)
from bva.nlp.parser import WRITE_INTENTS, decide_payment_type
from bva.services import ProposalStore, ValidationError, add_customer, add_item


@pytest.fixture
def nlp_conn(db_conn: sqlite3.Connection) -> sqlite3.Connection:
    """Populate a temporary database with representative kiryana items and customers."""
    add_item(
        db_conn,
        name="chawal",
        aliases=["rice", "chaawal", "basmati"],
        unit="kg",
        price=280,
        stock=50,
        reorder_level=10,
    )
    add_item(
        db_conn,
        name="anday",
        aliases=["eggs", "anda"],
        unit="dozen",
        price=360,
        stock=20,
        reorder_level=5,
    )
    add_item(
        db_conn,
        name="chini",
        aliases=["sugar", "cheeni"],
        unit="kg",
        price=160,
        stock=40,
        reorder_level=8,
    )
    add_item(
        db_conn,
        name="atta",
        aliases=["flour", "aata"],
        unit="kg",
        price=150,
        stock=60,
        reorder_level=15,
    )
    add_item(
        db_conn,
        name="daal chana",
        aliases=["chana dal", "daal"],
        unit="kg",
        price=300,
        stock=25,
        reorder_level=5,
    )
    add_item(
        db_conn,
        name="cooking oil",
        aliases=["oil", "tail"],
        unit="litre",
        price=520,
        stock=30,
        reorder_level=6,
    )
    add_item(
        db_conn,
        name="chai patti",
        aliases=["tea", "patti"],
        unit="packet",
        price=450,
        stock=18,
        reorder_level=4,
    )
    add_item(
        db_conn,
        name="namak",
        aliases=["salt"],
        unit="packet",
        price=60,
        stock=35,
        reorder_level=8,
    )
    add_item(
        db_conn,
        name="doodh",
        aliases=["milk", "tetra milk"],
        unit="litre",
        price=260,
        stock=24,
        reorder_level=6,
    )

    add_customer(db_conn, name="Ali Raza", aliases=["Ali"])
    add_customer(db_conn, name="Bilal Ahmed", aliases=["Bilal"])
    add_customer(db_conn, name="Usman Tariq", aliases=["Usman"])
    add_customer(db_conn, name="Umer Farooq", aliases=["Umer"])
    # Deliberately create two Hamza customers to test ambiguity
    add_customer(db_conn, name="Hamza Malik", aliases=["Hamza"])
    add_customer(db_conn, name="Hamza Sheikh", aliases=["Hamza"])
    return db_conn


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  DO KILO CHAWAL  ", "2 kg chawal"),
        ("۰۱۲۳۴۵۶۷۸۹", "0123456789"),
        ("۲٫۵ کلو chawal", "2.5 کلو chawal"),
        ("ek dozen anday", "1 dozen anday"),
        ("do kilo chawal", "2 kg chawal"),
        ("teen seer doodh", "3 seer doodh"),
        ("char litre oil", "4 litre oil"),
        ("panch packet namak", "5 packet namak"),
        ("adha kilo chini", "0.5 kg chini"),
        ("sawa kilo atta", "1.25 kg atta"),
        ("derh darjan anday", "1.5 dozen anday"),
        ("dhai kilo chawal", "2.5 kg chawal"),
        ("sawa do kilo chawal", "2.25 kg chawal"),
        ("sadhe teen kilo chini", "3.5 kg chini"),
        ("paune do kilo atta", "1.75 kg atta"),
        ("paanch sau rupay", "500 rupay"),
        ("do hazar panch sau", "2500"),
        ("2kg chawal 3pkts namak 1ltr oil", "2 kg chawal 3 packet namak 1 litre oil"),
        ("do kilo chawal Ali ke khate mein likh do", "2 kg chawal ali ke khate mein likh do"),
        ("undo kar do!", "undo kar do"),
    ],
)
def test_normalise_table(raw: str, expected: str) -> None:
    assert normalise(raw) == expected


@pytest.mark.parametrize(
    ("query", "expected_status", "expected_name"),
    [
        ("Ali", "exact", "Ali Raza"),
        ("Bilal Ahmed", "exact", "Bilal Ahmed"),
        ("Bilaal", "fuzzy", "Bilal Ahmed"),
        ("Usmaan", "fuzzy", "Usman Tariq"),
        ("Hamza", "ambiguous", None),
        ("Zainab Unknown", "not_found", None),
    ],
)
def test_resolve_customer_table(
    nlp_conn: sqlite3.Connection,
    query: str,
    expected_status: str,
    expected_name: str | None,
) -> None:
    res = resolve_customer(nlp_conn, query)
    assert res.status == expected_status
    if expected_name is None:
        assert res.match is None
        if expected_status == "ambiguous":
            assert len(res.candidates) >= 2
    else:
        assert res.match is not None
        assert res.match.name == expected_name
        assert res.score >= 72.0


@pytest.mark.parametrize(
    ("query", "expected_status", "expected_name"),
    [
        ("chawal", "exact", "chawal"),
        ("rice", "exact", "chawal"),
        ("chawl", "fuzzy", "chawal"),
        ("cheeni", "exact", "chini"),
        ("aata", "exact", "atta"),
        ("cooking oil", "exact", "cooking oil"),
        ("unknownxyz", "not_found", None),
    ],
)
def test_resolve_item_table(
    nlp_conn: sqlite3.Connection,
    query: str,
    expected_status: str,
    expected_name: str | None,
) -> None:
    res = resolve_item(nlp_conn, query)
    assert res.status == expected_status
    if expected_name is None:
        assert res.match is None
    else:
        assert res.match is not None
        assert res.match.name == expected_name


# 44 Roman-Urdu / mixed phrases covering all 8 intents, misspellings,
# ambiguous entities, missing slots, and ununderstood commands.
PHRASE_CASES: list[tuple[str, str, bool, bool]] = [
    # --- credit_sale (ready) ---
    ("do kilo chawal aur ek dozen anday Ali ke khate mein likh do", "credit_sale", True, True),
    ("do kilo chawal, ek dozen anday aur Ali ke khate mein likh dena", "credit_sale", True, True),
    ("dhai kilo chawal Ali ke khate mein likh do", "credit_sale", True, True),
    ("Ali ko 2 kg chawal udhaar do", "credit_sale", True, True),
    ("Bilal ke naam 3 kg chini likh do", "credit_sale", True, True),
    ("sawa do kilo chawal aur adha kilo chini Usman ke khate mein likho", "credit_sale", True, True),
    ("Ali Raza ke khate mein derh darjan anday likh dena", "credit_sale", True, True),
    ("2 kg chawl Bilaal ke khate mein likh do", "credit_sale", True, True),  # misspellings
    ("۲ kilo atta Ali ke khate mein likh do", "credit_sale", True, True),  # Urdu numeral
    ("1 litre cooking oil aur 2 packet namak Usman ke khate mein likh do", "credit_sale", True, True),
    # --- cash_sale (ready) ---
    ("2 kg chawal cash", "cash_sale", True, True),
    ("ek dozen anday naqad beche", "cash_sale", True, True),
    ("panch kilo atta cash sale", "cash_sale", True, True),
    ("dhai kilo chini aur ek packet chai patti cash", "cash_sale", True, True),
    ("3 kg daal chana bech do", "cash_sale", True, True),
    # --- payment_received (ready) ---
    ("Ali ne 500 diye", "payment_received", True, True),
    ("Bilal se 1000 wasool kiye", "payment_received", True, True),
    ("Usman ne paanch sau rupay jama karwaye", "payment_received", True, True),
    ("Ali paid 750", "payment_received", True, True),
    ("500 rupay Bilal se mile", "payment_received", True, True),
    ("Ali ke khate mein 300 jama kar do", "payment_received", True, True),
    # --- stock_purchase (ready) ---
    ("10 kg chawal khareeda", "stock_purchase", True, True),
    ("5 dozen anday stock mein daal do", "stock_purchase", True, True),
    ("20 kg atta aur 10 litre cooking oil khareed liya", "stock_purchase", True, True),
    ("10 kg chawal khareeda 2400 mein", "stock_purchase", True, True),
    ("stock purchase 15 kg chini", "stock_purchase", True, True),
    # --- balance_query (ready) ---
    ("Ali ka kitna udhaar hai", "balance_query", True, True),
    ("Bilal ka balance batao", "balance_query", True, True),
    ("Usman ka hisab batao", "balance_query", True, True),
    ("kitna udhaar hai Ali ka", "balance_query", True, True),
    # --- stock_query (ready) ---
    ("chawal kitna hai", "stock_query", True, True),
    ("anday ka stock batao", "stock_query", True, True),
    ("chini kitni bachi hai", "stock_query", True, True),
    ("atta available hai", "stock_query", True, True),
    # --- daily_summary (ready) ---
    ("aaj ka hisab", "daily_summary", True, True),
    ("daily summary", "daily_summary", True, True),
    ("kal ki sale batao", "daily_summary", True, True),
    ("2026-12-07 ka summary", "daily_summary", True, True),
    # --- undo_last (ready) ---
    ("undo kar do", "undo_last", True, True),
    ("galti ho gayi wapas karo", "undo_last", True, True),
    # --- ambiguous / missing slots (understood=True, is_ready=False) ---
    ("2 kg chawal Hamza ke khate mein likh do", "credit_sale", True, False),
    ("Hamza ka kitna udhaar hai", "balance_query", True, False),
    ("2 kg chawal udhaar", "credit_sale", True, False),
    ("Ali ne paise diye", "payment_received", True, False),
    ("Ali ke khate mein likh do", "credit_sale", True, False),
    ("stock check karo", "stock_query", True, False),
    # --- not understood (understood=False, is_ready=False) ---
    ("aaj mausam kaisa hai", "unknown", False, False),
    ("chai bana do bhai", "unknown", False, False),
    ("asdfgh qwerty", "unknown", False, False),
]


@pytest.mark.parametrize(
    ("phrase", "expected_intent", "expected_understood", "expected_ready"),
    PHRASE_CASES,
)
def test_parse_command_49_phrases_table(
    nlp_conn: sqlite3.Connection,
    phrase: str,
    expected_intent: str,
    expected_understood: bool,
    expected_ready: bool,
) -> None:
    parsed = parse_command(nlp_conn, phrase)
    assert parsed.intent == expected_intent
    assert parsed.understood is expected_understood
    assert parsed.is_ready is expected_ready
    if not expected_ready:
        assert len(parsed.questions) >= 1


def test_parse_command_details_for_specific_cases(nlp_conn: sqlite3.Connection) -> None:
    # Multi-item credit sale slots
    p1 = parse_command(
        nlp_conn, "do kilo chawal aur ek dozen anday Ali ke khate mein likh do"
    )
    assert p1.is_ready
    assert p1.customer_resolution is not None
    assert p1.customer_resolution.match is not None
    assert p1.customer_resolution.match.name == "Ali Raza"
    assert [(s.resolution.match.name, s.quantity, s.unit) for s in p1.items] == [  # type: ignore[union-attr]
        ("chawal", Decimal("2"), "kg"),
        ("anday", Decimal("1"), "dozen"),
    ]

    # Ambiguous customer exposes both candidates in questions
    p_amb = parse_command(nlp_conn, "Hamza ka kitna udhaar hai")
    assert not p_amb.is_ready
    assert p_amb.customer_resolution is not None
    assert p_amb.customer_resolution.status == "ambiguous"
    assert {c.name for c in p_amb.customer_resolution.candidates} == {
        "Hamza Malik",
        "Hamza Sheikh",
    }
    assert "Hamza Malik" in p_amb.questions[0]
    assert "Hamza Sheikh" in p_amb.questions[0]

    # Missing slots report exact missing slot names
    p_no_amt = parse_command(nlp_conn, "Ali ne paise diye")
    assert "amount" in p_no_amt.missing_slots

    p_no_cust = parse_command(nlp_conn, "2 kg chawal udhaar")
    assert "customer" in p_no_cust.missing_slots


def test_proposal_from_parsed_uses_catalogue_prices_and_writes_nothing(
    nlp_conn: sqlite3.Connection,
) -> None:
    store = ProposalStore()
    tx_before = nlp_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]
    audit_before = nlp_conn.execute("SELECT COUNT(*) FROM audit_log;").fetchone()[0]

    # 1. Credit sale proposal
    parsed_credit = parse_command(
        nlp_conn, "do kilo chawal aur ek dozen anday Ali ke khate mein likh do"
    )
    prop_credit = proposal_from_parsed(nlp_conn, store, parsed_credit)
    assert prop_credit.status == "pending"
    assert prop_credit.total_amount == 2 * 280 + 1 * 360  # 920
    assert prop_credit.lines[0].unit_price == 280
    assert prop_credit.lines[1].unit_price == 360

    # 2. Cash sale proposal
    parsed_cash = parse_command(nlp_conn, "dhai kilo chini cash")
    prop_cash = proposal_from_parsed(nlp_conn, store, parsed_cash)
    assert prop_cash.total_amount == 400  # 2.5 * 160
    assert prop_cash.customer_id is None

    # 3. Payment proposal
    parsed_pay = parse_command(nlp_conn, "Ali ne 500 diye")
    prop_pay = proposal_from_parsed(nlp_conn, store, parsed_pay)
    assert prop_pay.total_amount == 500
    assert prop_pay.customer_name == "Ali Raza"

    # 4. Stock purchase proposal with total cost 2400 for 10 kg -> 240/kg
    parsed_buy = parse_command(nlp_conn, "10 kg chawal khareeda 2400 mein")
    prop_buy = proposal_from_parsed(nlp_conn, store, parsed_buy)
    assert prop_buy.total_amount == 2400
    assert prop_buy.lines[0].unit_price == 240

    # Zero ledger or audit writes occurred
    assert nlp_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == tx_before
    assert nlp_conn.execute("SELECT COUNT(*) FROM audit_log;").fetchone()[0] == audit_before

    # Read-only, ambiguous, and unknown commands are rejected safely
    for bad_phrase in (
        "Ali ka kitna udhaar hai",
        "Hamza ne 500 diye",
        "2 kg chawal udhaar",
        "aaj mausam kaisa hai",
    ):
        with pytest.raises(ValidationError):
            proposal_from_parsed(nlp_conn, store, parse_command(nlp_conn, bad_phrase))


# 4 real failing phrases + 10 similar variants each (44 regression cases)
ROBUSTNESS_REGRESSION_CASES: list[tuple[str, str, str, list[tuple[str, Decimal]]]] = [
    # --- Group 1: "Ali k khaa=tay may 2 darjan ande 2 litre doodh likh do" + 10 variants ---
    ("Ali k khaa=tay may 2 darjan ande 2 litre doodh likh do", "credit_sale", "Ali Raza", [("anday", Decimal("2")), ("doodh", Decimal("2"))]),
    ("Ali ke khate mein 2 dozen anday 2 litre doodh likh do", "credit_sale", "Ali Raza", [("anday", Decimal("2")), ("doodh", Decimal("2"))]),
    ("Ali ky khatay main 2 darjan ande 1 litre doodh likh dein", "credit_sale", "Ali Raza", [("anday", Decimal("2")), ("doodh", Decimal("1"))]),
    ("Ali ki khaatay mai 1 kilo chawal 2 kilo chini likh de", "credit_sale", "Ali Raza", [("chawal", Decimal("1")), ("chini", Decimal("2"))]),
    ("Bilal k khatay may 2 dozen ande 3 kilo atta likh lo", "credit_sale", "Bilal Ahmed", [("anday", Decimal("2")), ("atta", Decimal("3"))]),
    ("yaar Ali k khaa=tay me 2 kilo chawal 1 packet namak likh dena", "credit_sale", "Ali Raza", [("chawal", Decimal("2")), ("namak", Decimal("1"))]),
    ("bhai Usman ky khatay mai 2 darjan ande 2 litre doodh likh=do", "credit_sale", "Usman Tariq", [("anday", Decimal("2")), ("doodh", Decimal("2"))]),
    ("Umer k khate may 1.5 kilo chini 2 litre doodh likh dein", "credit_sale", "Umer Farooq", [("chini", Decimal("1.5")), ("doodh", Decimal("2"))]),
    ("Ali k khaatay main dhai kilo chawal 2 packet namak likh de", "credit_sale", "Ali Raza", [("chawal", Decimal("2.5")), ("namak", Decimal("2"))]),
    ("zara Bilal k khatay may 2 kilo atta 1 dozen ande likh do bhai", "credit_sale", "Bilal Ahmed", [("atta", Decimal("2")), ("anday", Decimal("1"))]),
    ("Ali ka khata me 2 darjan ande 2 litre doodh likh lo sahab", "credit_sale", "Ali Raza", [("anday", Decimal("2")), ("doodh", Decimal("2"))]),

    # --- Group 2: "yr usman ka kitna hisaab hua?" + 10 variants ---
    ("yr usman ka kitna hisaab hua?", "balance_query", "Usman Tariq", []),
    ("yaar usman ka kitna hisab hua", "balance_query", "Usman Tariq", []),
    ("bhai ali ka kitna hisaab hua?", "balance_query", "Ali Raza", []),
    ("sahab bilal ky kitne paise hue?", "balance_query", "Bilal Ahmed", []),
    ("zara umer ka kitna dena hai?", "balance_query", "Umer Farooq", []),
    ("acha ali ka baqaya kitna hua?", "balance_query", "Ali Raza", []),
    ("usman k hisaab kitna hogya?", "balance_query", "Usman Tariq", []),
    ("bilal ka kitna hisaab hai bhai?", "balance_query", "Bilal Ahmed", []),
    ("umer ki hisaab batao yaar", "balance_query", "Umer Farooq", []),
    ("ali ne kitna dena hai sahab?", "balance_query", "Ali Raza", []),
    ("yr bilal ka baqaya batao", "balance_query", "Bilal Ahmed", []),

    # --- Group 3: "yr usmaan ka kitna udhaar hogya?" + 10 variants ---
    ("yr usmaan ka kitna udhaar hogya?", "balance_query", "Usman Tariq", []),
    ("yaar usmaan ka kitna udhar hua?", "balance_query", "Usman Tariq", []),
    ("bhai bilaal ka kitna udhaar hogya?", "balance_query", "Bilal Ahmed", []),
    ("zara alii ka kitna udhaar hai?", "balance_query", "Ali Raza", []),
    ("umer ka udhaar kitna hogya yaar?", "balance_query", "Umer Farooq", []),
    ("sahab usmaan k udhaar kitna gaya?", "balance_query", "Usman Tariq", []),
    ("acha bilaal ka kitna udhaar ho gaya?", "balance_query", "Bilal Ahmed", []),
    ("usman ka udhaar kitna hua bhai?", "balance_query", "Usman Tariq", []),
    ("yr ali raza ka kitna udhaar hogya", "balance_query", "Ali Raza", []),
    ("usmaan ky kitne paise udhaar hain?", "balance_query", "Usman Tariq", []),
    ("yr umer farooq ka udhar kitna hua?", "balance_query", "Umer Farooq", []),

    # --- Group 4: "2 kilo chini umer k khatay may likh lo" + 10 variants ---
    ("2 kilo chini umer k khatay may likh lo", "credit_sale", "Umer Farooq", [("chini", Decimal("2"))]),
    ("2 kilo chini umer ke khate mein likh do", "credit_sale", "Umer Farooq", [("chini", Decimal("2"))]),
    ("3 kg chawal ali k khatay mai likh dein", "credit_sale", "Ali Raza", [("chawal", Decimal("3"))]),
    ("1 dozen ande bilal ky khaatay main likh de", "credit_sale", "Bilal Ahmed", [("anday", Decimal("1"))]),
    ("dhai kilo atta usman k khate me likh dena", "credit_sale", "Usman Tariq", [("atta", Decimal("2.5"))]),
    ("2 litre doodh ali k khaa=tay may likh lo", "credit_sale", "Ali Raza", [("doodh", Decimal("2"))]),
    ("yr 2 kilo chini umer k khatay may likh lo bhai", "credit_sale", "Umer Farooq", [("chini", Decimal("2"))]),
    ("1 litre cooking oil bilal ki khatay mein likh de", "credit_sale", "Bilal Ahmed", [("cooking oil", Decimal("1"))]),
    ("adha kilo chini aur 1 packet namak umer k khatay may likh lo", "credit_sale", "Umer Farooq", [("chini", Decimal("0.5")), ("namak", Decimal("1"))]),
    ("2 kilo chini 1 kilo atta umer k khatay may likh dein", "credit_sale", "Umer Farooq", [("chini", Decimal("2")), ("atta", Decimal("1"))]),
    ("zara 5 kilo chawal ali ky khate main likh do sahab", "credit_sale", "Ali Raza", [("chawal", Decimal("5"))]),
]


@pytest.mark.parametrize(
    ("phrase", "expected_intent", "expected_customer", "expected_items"),
    ROBUSTNESS_REGRESSION_CASES,
)
def test_robustness_regression_phrases_and_variants(
    nlp_conn: sqlite3.Connection,
    phrase: str,
    expected_intent: str,
    expected_customer: str,
    expected_items: list[tuple[str, Decimal]],
) -> None:
    parsed = parse_command(nlp_conn, phrase)
    assert parsed.intent == expected_intent
    assert parsed.is_ready, f"Expected ready parse, got questions={parsed.questions}"
    assert parsed.customer_resolution is not None
    assert parsed.customer_resolution.match is not None
    assert parsed.customer_resolution.match.name == expected_customer
    if expected_items:
        actual_items = [
            (slot.resolution.match.name, slot.quantity)  # type: ignore[union-attr]
            for slot in parsed.items
        ]
        assert actual_items == expected_items


def test_filler_and_trailing_verb_protection_for_known_names(
    nlp_conn: sqlite3.Connection,
) -> None:
    # Add customers whose names overlap filler words and trailing verbs
    add_customer(db_conn := nlp_conn, name="Zara Khan", aliases=["Zara"])
    add_customer(db_conn, name="Zia Hai", aliases=["Zia"])
    add_customer(db_conn, name="Ali Ho", aliases=["Ho"])
    add_customer(db_conn, name="Gaya Khan", aliases=["Gaya"])

    # "Zara" is protected when in DB, so it is NOT stripped as a filler
    p_zara_bal = parse_command(db_conn, "Zara ka kitna udhaar hai")
    assert p_zara_bal.intent == "balance_query"
    assert p_zara_bal.is_ready
    assert p_zara_bal.customer_resolution.match.name == "Zara Khan"  # type: ignore[union-attr]

    p_zara_sale = parse_command(db_conn, "Zara k khatay may 2 kilo chawal likh do")
    assert p_zara_sale.intent == "credit_sale"
    assert p_zara_sale.is_ready
    assert p_zara_sale.customer_resolution.match.name == "Zara Khan"  # type: ignore[union-attr]

    # "yr" is NOT in DB so it IS stripped at start, while "Zara" is kept
    p_yr_zara = parse_command(db_conn, "yr zara ka kitna hisaab hua?")
    assert p_yr_zara.intent == "balance_query"
    assert p_yr_zara.is_ready
    assert p_yr_zara.customer_resolution.match.name == "Zara Khan"  # type: ignore[union-attr]

    # Protected trailing-verb tokens in customer names are never stripped
    p_zia = parse_command(db_conn, "Zia Hai ka kitna udhaar hai")
    assert p_zia.intent == "balance_query"
    assert p_zia.is_ready
    assert p_zia.customer_resolution.match.name == "Zia Hai"  # type: ignore[union-attr]

    p_ho = parse_command(db_conn, "Ali Ho balance")
    assert p_ho.intent == "balance_query"
    assert p_ho.is_ready
    assert p_ho.customer_resolution.match.name == "Ali Ho"  # type: ignore[union-attr]

    p_gaya = parse_command(db_conn, "Gaya k khatay may 1 kilo chini likh lo")
    assert p_gaya.intent == "credit_sale"
    assert p_gaya.is_ready
    assert p_gaya.customer_resolution.match.name == "Gaya Khan"  # type: ignore[union-attr]


def test_kitna_dena_vs_item_dena_intent_distinction(
    nlp_conn: sqlite3.Connection,
) -> None:
    p_bal = parse_command(nlp_conn, "Ali ka kitna dena hai")
    assert p_bal.intent == "balance_query"
    assert p_bal.is_ready
    assert p_bal.customer_resolution.match.name == "Ali Raza"  # type: ignore[union-attr]

    p_sale = parse_command(nlp_conn, "Ali ko 2 kilo chawal dena")
    assert p_sale.intent == "sale"
    assert not p_sale.is_ready
    assert p_sale.missing_slots == ("payment_type",)
    assert "Cash hai ya udhaar?" in p_sale.questions
    assert p_sale.customer_resolution.match.name == "Ali Raza"  # type: ignore[union-attr]
    assert p_sale.items[0].resolution.match.name == "chawal"  # type: ignore[union-attr]
    assert p_sale.items[0].quantity == Decimal("2")


def _question_text(parsed: ParsedCommand) -> str:
    return " | ".join(parsed.questions)


def test_unit_mismatch_asks_instead_of_silently_changing_unit(
    nlp_conn: sqlite3.Connection,
) -> None:
    parsed = parse_command(nlp_conn, "2 kilo doodh Ali ke khate mein likh do")
    assert parsed.intent == "credit_sale"
    assert not parsed.is_ready
    assert "Doodh litre mein hota hai, 2 litre likhun?" in parsed.questions
    # The spoken unit and quantity are left untouched (no silent change).
    assert parsed.items[0].unit == "kg"
    assert parsed.items[0].quantity == Decimal("2")


def test_seer_is_never_auto_converted(nlp_conn: sqlite3.Connection) -> None:
    parsed = parse_command(nlp_conn, "2 seer chawal Ali ke khate mein likh do")
    assert parsed.intent == "credit_sale"
    assert not parsed.is_ready
    assert "Chawal kg mein hota hai, 2 kg likhun?" in parsed.questions
    assert parsed.items[0].unit == "seer"
    assert parsed.items[0].quantity == Decimal("2")
    with pytest.raises(ValidationError):
        proposal_from_parsed(nlp_conn, ProposalStore(), parsed)


def test_gram_to_kg_and_ml_to_litre_convert_safely_with_decimal(
    nlp_conn: sqlite3.Connection,
) -> None:
    gram = parse_command(nlp_conn, "500 gram chini cash")
    assert gram.intent == "cash_sale"
    assert gram.is_ready
    assert gram.items[0].unit == "kg"
    assert gram.items[0].quantity == Decimal("0.5")
    assert proposal_from_parsed(nlp_conn, ProposalStore(), gram).total_amount == 80  # 0.5 * 160

    ml = parse_command(nlp_conn, "250 ml doodh cash")
    assert ml.intent == "cash_sale"
    assert ml.is_ready
    assert ml.items[0].unit == "litre"
    assert ml.items[0].quantity == Decimal("0.25")
    assert proposal_from_parsed(nlp_conn, ProposalStore(), ml).total_amount == 65  # 0.25 * 260

    # Reverse direction: 2 litre when catalogue unit is ml is not in the fixture, so check kg->gram helper path
    # indirectly through the safe-conversion table.
    from bva.nlp.parser import _SAFE_UNIT_CONVERSIONS

    assert _SAFE_UNIT_CONVERSIONS[("litre", "ml")] == (1000, 1)
    assert _SAFE_UNIT_CONVERSIONS[("kg", "gram")] == (1000, 1)
    assert ("seer", "kg") not in _SAFE_UNIT_CONVERSIONS


def test_missing_quantity_question_never_prints_none(
    nlp_conn: sqlite3.Connection,
) -> None:
    with_unit = parse_command(nlp_conn, "Ali ke khate mein kilo doodh likh do")
    assert not with_unit.is_ready
    assert "quantity" in with_unit.missing_slots
    assert "Doodh litre mein hota hai, kitne litre likhun?" in with_unit.questions
    assert "None" not in _question_text(with_unit)

    no_unit = parse_command(nlp_conn, "Ali ke khate mein doodh likh do")
    assert not no_unit.is_ready
    assert "quantity" in no_unit.missing_slots
    assert "None" not in _question_text(no_unit)


def test_payment_type_cues_decide_directly(nlp_conn: sqlite3.Connection) -> None:
    cash = parse_command(nlp_conn, "Ali ko 2 kilo chawal cash dena")
    assert cash.intent == "cash_sale"
    assert cash.is_ready

    credit = parse_command(nlp_conn, "Ali ko 2 kilo chawal udhaar do")
    assert credit.intent == "credit_sale"
    assert credit.is_ready

    # Walk-in sale (no customer named) keeps the cash behaviour.
    walk_in = parse_command(nlp_conn, "2 kilo chawal dena")
    assert walk_in.intent == "cash_sale"
    assert walk_in.is_ready


def test_decide_payment_type_shared_function() -> None:
    assert decide_payment_type("2 kg chawal ali ke khate mein likh do", True) == "credit"
    assert decide_payment_type("2 kg chawal udhaar", False) == "credit"
    assert decide_payment_type("2 kg chawal cash", True) == "cash"
    assert decide_payment_type("2 kg chawal naqad", False) == "cash"
    assert decide_payment_type("ali ko 2 kg chawal dena", True) is None
    assert decide_payment_type("2 kg chawal dena", False) == "cash"
    # Contradictory cues are never guessed.
    assert decide_payment_type("2 kg chawal cash udhaar", True) is None
    assert decide_payment_type("2 kg chawal cash udhaar", False) is None


def test_sale_state_is_never_a_write_intent_and_cannot_make_a_proposal(
    nlp_conn: sqlite3.Connection,
) -> None:
    assert "sale" not in WRITE_INTENTS
    parsed = parse_command(nlp_conn, "Ali ko 2 kilo chawal dena")
    assert parsed.intent == "sale"
    tx_before = nlp_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]
    with pytest.raises(ValidationError, match="Cash hai ya udhaar"):
        proposal_from_parsed(nlp_conn, ProposalStore(), parsed)
    assert nlp_conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] == tx_before

    # A bare follow-up answer is stateless: it does not complete the pending sale.
    follow_up = parse_command(nlp_conn, "cash")
    assert not follow_up.is_ready
    assert follow_up.intent != "sale" or "payment_type" in follow_up.missing_slots

    # Re-submitting the original phrase with the answer appended does.
    combined = parse_command(nlp_conn, "Ali ko 2 kilo chawal dena cash")
    assert combined.intent == "cash_sale"
    assert combined.is_ready


def test_rules_doodh_kg_mismatch_raises_litre_question(
    nlp_conn: sqlite3.Connection,
) -> None:
    parsed = parse_command(nlp_conn, "Bilal ko 2 kilo doodh dena udhaar")
    assert parsed.source == "rules"
    assert parsed.intent == "credit_sale"
    assert not parsed.is_ready
    assert any("litre" in q.lower() for q in parsed.questions)

    with pytest.raises(ValidationError, match="litre"):
        proposal_from_parsed(nlp_conn, ProposalStore(), parsed)


def test_usman_chini_anday_credit_proposal_uses_catalogue_prices(
    nlp_conn: sqlite3.Connection,
) -> None:
    parsed = parse_command(
        nlp_conn, "Usman ke khate mein 3 kilo chini aur 1 dozen anday likh dena"
    )
    assert parsed.source == "rules"
    assert parsed.intent == "credit_sale"
    assert parsed.is_ready

    proposal = proposal_from_parsed(nlp_conn, ProposalStore(), parsed)
    assert proposal.type == "credit_sale"
    assert proposal.customer_name == "Usman Tariq"
    assert proposal.total_amount == 840
    assert [line.unit_price for line in proposal.lines] == [160, 360]

