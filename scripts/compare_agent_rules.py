"""Compare Path A (rules) vs Path B (tool-calling agent) on eval/heldout_phrases.txt."""

from __future__ import annotations

import csv
import sqlite3
import sys
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.seed import SAMPLE_CUSTOMERS, SAMPLE_ITEMS

from bva.agent import run_agent
from bva.db import init_db
from bva.llm import GroqLLMClient, parse_command_hybrid
from bva.mcp_server.tools import UndoProposalStore
from bva.nlp.normaliser import normalise
from bva.nlp.parser import WRITE_INTENTS, ParsedCommand, proposal_from_parsed
from bva.services import (
    ProposalStore,
    add_customer,
    add_item,
    get_customer_balance,
    get_daily_summary,
    get_item,
)

HELDOUT_PATH = ROOT / "eval" / "heldout_phrases.txt"
RESULTS_CSV_PATH = ROOT / "eval" / "results_agent_vs_rules.csv"


@dataclass(frozen=True, slots=True)
class HeldoutCase:
    index: int
    phrase: str
    expected_intent: str
    expected_customer: str
    expected_items: str
    expected_amount: str
    expected_ready: str


@dataclass(frozen=True, slots=True)
class EvalRow:
    path: str
    index: int
    phrase: str
    intent_ok: bool
    slots_ok: bool
    ready_ok: bool
    source: str
    used_fallback: bool
    actual_intent: str
    error: str = ""


def load_heldout(path: Path) -> list[HeldoutCase]:
    cases: list[HeldoutCase] = []
    idx = 0
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 6:
            raise ValueError(f"Expected 6 pipe-separated fields, got: {raw_line!r}")
        idx += 1
        cases.append(
            HeldoutCase(
                index=idx,
                phrase=parts[0],
                expected_intent=parts[1],
                expected_customer=parts[2],
                expected_items=parts[3],
                expected_amount=parts[4],
                expected_ready=parts[5].casefold(),
            )
        )
    return cases


def build_seeded_memory_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    init_db(conn)
    for item in SAMPLE_ITEMS:
        add_item(conn, **item)
    for customer in SAMPLE_CUSTOMERS:
        add_customer(conn, **customer)
    return conn


def _parse_expected_items(spec: str) -> list[tuple[str, Decimal | None]]:
    if spec == "-":
        return []
    out: list[tuple[str, Decimal | None]] = []
    for chunk in spec.split(";"):
        part = chunk.strip()
        if ":" not in part:
            out.append((part.casefold(), None))
            continue
        name, qty_unit = [x.strip() for x in part.split(":", 1)]
        norm_qu = normalise(qty_unit)
        first_tok = norm_qu.split()[0] if norm_qu else ""
        qty = Decimal(first_tok) if first_tok else None
        out.append((name.casefold(), qty))
    return out


def _check_slots(parsed: ParsedCommand, case: HeldoutCase) -> bool:
    # 1. Customer check
    if case.expected_customer == "-":
        if parsed.customer_name is not None:
            return False
    else:
        resolved_cust = (
            parsed.customer_resolution.match.name
            if parsed.customer_resolution and parsed.customer_resolution.match
            else (parsed.customer_name or "")
        )
        if case.expected_customer.casefold() not in resolved_cust.casefold():
            return False

    # 2. Items check
    expected_items = _parse_expected_items(case.expected_items)
    if not expected_items:
        if parsed.items:
            return False
    else:
        if len(parsed.items) != len(expected_items):
            return False
        actual_pairs: list[tuple[str, Decimal | None]] = []
        for slot in parsed.items:
            name = (
                slot.resolution.match.name
                if slot.resolution and slot.resolution.match
                else slot.raw_name
            )
            actual_pairs.append((name.casefold(), slot.quantity))
        for exp_name, exp_qty in expected_items:
            matched = False
            for idx, (act_name, act_qty) in enumerate(actual_pairs):
                if exp_name == act_name and (exp_qty is None or act_qty == exp_qty):
                    actual_pairs.pop(idx)
                    matched = True
                    break
            if not matched:
                return False

    # 3. Amount check
    if case.expected_amount == "-":
        if parsed.amount is not None:
            return False
    else:
        if parsed.amount != int(case.expected_amount):
            return False

    return True


def _check_ready(
    parsed: ParsedCommand,
    case: HeldoutCase,
    *,
    has_proposal: bool,
    has_answer: bool,
) -> bool:
    if case.expected_ready == "yes":
        if parsed.intent in WRITE_INTENTS or parsed.intent == "undo_last":
            return has_proposal
        if parsed.intent in ("balance_query", "stock_query", "daily_summary"):
            return parsed.is_ready and has_answer
        return False
    return (not has_proposal) and bool(parsed.questions)


def _readonly_answer(conn: sqlite3.Connection, parsed: ParsedCommand) -> str | None:
    if not (parsed.understood and parsed.is_ready):
        return None
    if parsed.intent == "balance_query" and parsed.customer_resolution and parsed.customer_resolution.match:
        cust = parsed.customer_resolution.match
        return f"{cust.name}: Rs {get_customer_balance(conn, cust.id)}"
    if parsed.intent == "stock_query" and parsed.items and parsed.items[0].resolution and parsed.items[0].resolution.match:
        item = get_item(conn, parsed.items[0].resolution.match.id)
        return f"{item.name}: {item.stock} {item.unit}"
    if parsed.intent == "daily_summary":
        summary = get_daily_summary(conn, parsed.target_date)
        return f"Rs {summary.total_sales}"
    return None


def evaluate_rules_path(
    conn: sqlite3.Connection, cases: list[HeldoutCase]
) -> list[EvalRow]:
    rows: list[EvalRow] = []
    for case in cases:
        try:
            parsed = parse_command_hybrid(conn, case.phrase, client=None)
            has_proposal = False
            if parsed.intent in WRITE_INTENTS and parsed.is_ready:
                proposal_from_parsed(conn, ProposalStore(), parsed)
                has_proposal = True
            elif parsed.intent == "undo_last" and parsed.is_ready:
                has_proposal = True
            answer = _readonly_answer(conn, parsed)

            rows.append(
                EvalRow(
                    path="rules",
                    index=case.index,
                    phrase=case.phrase,
                    intent_ok=(parsed.intent == case.expected_intent),
                    slots_ok=_check_slots(parsed, case),
                    ready_ok=_check_ready(
                        parsed, case, has_proposal=has_proposal, has_answer=answer is not None
                    ),
                    source=parsed.source,
                    used_fallback=False,
                    actual_intent=parsed.intent,
                )
            )
        except Exception as exc:
            rows.append(
                EvalRow(
                    path="rules",
                    index=case.index,
                    phrase=case.phrase,
                    intent_ok=False,
                    slots_ok=False,
                    ready_ok=False,
                    source="error",
                    used_fallback=False,
                    actual_intent="error",
                    error=str(exc),
                )
            )
    return rows


def evaluate_agent_path(
    conn: sqlite3.Connection, cases: list[HeldoutCase], client: GroqLLMClient
) -> list[EvalRow]:
    rows: list[EvalRow] = []
    for case in cases:
        try:
            res = run_agent(
                conn,
                case.phrase,
                llm_client=client,
                store=ProposalStore(),
                undo_store=UndoProposalStore(),
            )
            parsed = res.parsed
            has_proposal = (res.proposal is not None) or (res.undo_proposal is not None)
            has_answer = res.answer is not None

            rows.append(
                EvalRow(
                    path="agent",
                    index=case.index,
                    phrase=case.phrase,
                    intent_ok=(parsed.intent == case.expected_intent),
                    slots_ok=_check_slots(parsed, case),
                    ready_ok=_check_ready(
                        parsed, case, has_proposal=has_proposal, has_answer=has_answer
                    ),
                    source=parsed.source,
                    used_fallback=res.used_fallback,
                    actual_intent=parsed.intent,
                    error=res.error or "",
                )
            )
        except Exception as exc:
            rows.append(
                EvalRow(
                    path="agent",
                    index=case.index,
                    phrase=case.phrase,
                    intent_ok=False,
                    slots_ok=False,
                    ready_ok=False,
                    source="error",
                    used_fallback=False,
                    actual_intent="error",
                    error=str(exc),
                )
            )
    return rows


def print_table(title: str, rows: list[EvalRow]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'#':>2} | {'phrase':<54} | {'intent_ok':<9} | {'slots_ok':<8} | "
        f"{'ready_ok':<8} | {'source':<6} | {'used_fallback'}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        phrase_disp = r.phrase if len(r.phrase) <= 54 else r.phrase[:51] + "..."
        print(
            f"{r.index:>2} | {phrase_disp:<54} | {str(r.intent_ok):<9} | "
            f"{str(r.slots_ok):<8} | {str(r.ready_ok):<8} | {r.source:<6} | {r.used_fallback}"
        )

    total = len(rows)
    intent_cnt = sum(1 for r in rows if r.intent_ok)
    slots_cnt = sum(1 for r in rows if r.slots_ok)
    ready_cnt = sum(1 for r in rows if r.ready_ok)
    llm_cnt = sum(1 for r in rows if r.source == "llm")
    print(
        f"Totals: intent={intent_cnt}/{total}, slots={slots_cnt}/{total}, "
        f"ready={ready_cnt}/{total}, source=='llm'={llm_cnt}"
    )


def write_csv(path: Path, all_rows: list[EvalRow]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "path",
                "#",
                "phrase",
                "intent_ok",
                "slots_ok",
                "ready_ok",
                "source",
                "used_fallback",
                "actual_intent",
                "error",
            ]
        )
        for r in all_rows:
            writer.writerow(
                [
                    r.path,
                    r.index,
                    r.phrase,
                    r.intent_ok,
                    r.slots_ok,
                    r.ready_ok,
                    r.source,
                    r.used_fallback,
                    r.actual_intent,
                    r.error,
                ]
            )


def main() -> None:
    cases = load_heldout(HELDOUT_PATH)
    conn = build_seeded_memory_db()
    try:
        rules_rows = evaluate_rules_path(conn, cases)
        groq_client = GroqLLMClient()
        agent_rows = evaluate_agent_path(conn, cases, groq_client)
    finally:
        conn.close()

    print_table("Path A (rules)", rules_rows)
    print_table("Path B (agent)", agent_rows)
    write_csv(RESULTS_CSV_PATH, [*rules_rows, *agent_rows])
    print(f"\nWrote CSV results to {RESULTS_CSV_PATH}")


if __name__ == "__main__":
    main()
