"""Phase 7 offline & optional live evaluation runner for BVA rewrite, ambiguity, and ledger safety."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.seed import SAMPLE_CUSTOMERS, SAMPLE_ITEMS

from bva.db import connect, init_db
from bva.llm import GroqLLMClient, parse_command_hybrid
from bva.services import (
    ProposalStore,
    add_customer,
    add_item,
    get_customer_balance,
)
from bva.ui.handlers import (
    confirm_ui_proposal,
    execute_undo,
    find_fuzzy_suggestions,
    get_customer_ledger_entries,
    get_todays_collection_view,
    process_command,
    rewrite_command,
)

SCENARIOS_PATH = ROOT / "eval" / "phase7_scenarios.json"
RESULTS_CSV_PATH = ROOT / "eval" / "results_phase7.csv"


class _ReplayJSONClient:
    """Two-arg complete_json client replaying a fixed JSON string (matches GroqLLMClient)."""

    def __init__(self, raw_json: str) -> None:
        self._raw_json = raw_json

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        return self._raw_json

    complete = complete_json


@dataclass(frozen=True, slots=True)
class Phase7EvalRow:
    """Single scenario evaluation outcome."""

    scenario_id: str
    category: str
    passed: bool
    expected: str
    actual: str
    failure_reason: str = ""


def seed_eval_conn(conn: sqlite3.Connection) -> None:
    """Populate an initialized SQLite connection with SAMPLE_ITEMS and SAMPLE_CUSTOMERS."""
    for item in SAMPLE_ITEMS:
        add_item(conn, **item)
    for customer in SAMPLE_CUSTOMERS:
        add_customer(conn, **customer)


def load_phase7_scenarios(path: Path = SCENARIOS_PATH) -> dict[str, Any]:
    """Load the structured Phase 7 evaluation dataset from JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_rewrite_scenario(
    conn: sqlite3.Connection,
    scenario: dict[str, Any],
    *,
    live_client: Any | None = None,
) -> Phase7EvalRow:
    """Run one rewrite_command scenario and verify normalisation, reverts, and schema rules."""
    sid = scenario["id"]
    category = scenario["category"]
    client = live_client if live_client is not None else _ReplayJSONClient(scenario["mock_raw_json"])
    res = rewrite_command(conn, client, scenario["input"])

    failures: list[str] = []
    if live_client is None:
        if res.corrected_text != scenario["expected_corrected"]:
            failures.append(
                f"corrected_text={res.corrected_text!r} != {scenario['expected_corrected']!r}"
            )
        has_err = res.error is not None
        if has_err != bool(scenario["expected_error"]):
            failures.append(f"error={res.error!r} (expected_error={scenario['expected_error']})")

        actual_changes = [(c.from_word, c.to_word, c.reason) for c in res.changes]
        for exp_from, exp_to, exp_reason in scenario.get("expected_changes", []):
            if (exp_from, exp_to, exp_reason) not in actual_changes:
                failures.append(
                    f"missing change ({exp_from!r}, {exp_to!r}, {exp_reason!r}) in {actual_changes!r}"
                )

        actual_unknown_cf = {u.casefold() for u in res.unknown_words}
        for exp_unk in scenario.get("expected_unknowns", []):
            if exp_unk.casefold() not in actual_unknown_cf:
                failures.append(f"missing unknown {exp_unk!r} in {res.unknown_words!r}")
        for forb in scenario.get("forbidden_unknowns", []):
            if forb.casefold() in actual_unknown_cf:
                failures.append(f"forbidden unknown {forb!r} in {res.unknown_words!r}")

        q_sub = scenario.get("expect_parser_question_substring")
        if q_sub:
            parsed = parse_command_hybrid(conn, res.corrected_text)
            if not any(q_sub.lower() in q.lower() for q in parsed.questions):
                failures.append(
                    f"expected parser question containing {q_sub!r}, got {parsed.questions!r}"
                )
    else:
        if res.error is not None:
            failures.append(f"live error={res.error!r}")

    return Phase7EvalRow(
        scenario_id=sid,
        category=category,
        passed=not failures,
        expected=scenario["expected_corrected"],
        actual=res.corrected_text,
        failure_reason="; ".join(failures),
    )


def evaluate_ambiguity_scenario(
    conn: sqlite3.Connection,
    scenario: dict[str, Any],
) -> Phase7EvalRow:
    """Run one ambiguity/clarification scenario (Hard Rule 6)."""
    sid = scenario["id"]
    category = scenario["category"]
    extra_cust = scenario.get("extra_customer")
    if extra_cust:
        existing = {
            c.name.casefold()
            for c in conn.execute("SELECT name FROM customers;").fetchall()
        } if False else set()
        # Use service add_customer if not already seeded
        try:
            add_customer(conn, **extra_cust)
        except Exception:
            pass

    failures: list[str] = []
    if "expected_fuzzy_candidates" in scenario:
        cmd = scenario["input"]
        suggestions = find_fuzzy_suggestions(conn, cmd)
        kind = scenario["expected_fuzzy_kind"]
        matched = [s for s in suggestions if s.entity_kind == kind]
        if not matched:
            failures.append(f"no {kind} fuzzy suggestions returned for {cmd!r}")
            actual_str = "[]"
        else:
            cands = set(matched[0].candidates)
            actual_str = str(sorted(cands))
            for exp_cand in scenario["expected_fuzzy_candidates"]:
                if exp_cand not in cands:
                    failures.append(f"missing fuzzy candidate {exp_cand!r} in {cands!r}")
        expected_str = str(sorted(scenario["expected_fuzzy_candidates"]))
    else:
        store = ProposalStore()
        tx_before = conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]
        res = process_command(conn, store, scenario["input"])
        tx_after = conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]
        if tx_after != tx_before:
            failures.append("unconfirmed command wrote to transactions")
        if res.parsed.intent != scenario["expected_intent"]:
            failures.append(
                f"intent={res.parsed.intent!r} != {scenario['expected_intent']!r}"
            )
        if res.parsed.is_ready != scenario["expected_ready"]:
            failures.append(f"is_ready={res.parsed.is_ready} != {scenario['expected_ready']}")
        if (res.proposal is not None) != scenario["expected_proposal"]:
            failures.append(f"proposal={res.proposal is not None} != {scenario['expected_proposal']}")
        q_sub = scenario["expected_question_substring"]
        if not any(q_sub.lower() in q.lower() for q in res.parsed.questions):
            failures.append(
                f"expected question containing {q_sub!r}, got {res.parsed.questions!r}"
            )
        expected_str = f"intent={scenario['expected_intent']}, q~{q_sub}"
        actual_str = f"intent={res.parsed.intent}, questions={res.parsed.questions}"

    return Phase7EvalRow(
        scenario_id=sid,
        category=category,
        passed=not failures,
        expected=expected_str,
        actual=actual_str,
        failure_reason="; ".join(failures),
    )


def evaluate_ledger_safety_scenario(
    conn: sqlite3.Connection,
    scenario: dict[str, Any],
) -> Phase7EvalRow:
    """Run one ledger safety scenario verifying Hard Rules 1, 2, and 4."""
    sid = scenario["id"]
    category = scenario["category"]
    store = ProposalStore()
    failures: list[str] = []

    if sid.startswith("safe_01"):
        tx_before = conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0]
        audit_before = conn.execute("SELECT COUNT(*) FROM audit_log;").fetchone()[0]
        res = process_command(conn, store, scenario["command"])
        if conn.execute("SELECT COUNT(*) FROM transactions;").fetchone()[0] != tx_before:
            failures.append("preview wrote to transactions before confirm")
        if conn.execute("SELECT COUNT(*) FROM audit_log;").fetchone()[0] != audit_before:
            failures.append("preview wrote to audit_log before confirm")
        if res.proposal is None:
            failures.append("expected pending proposal")
            actual_str = "proposal=None"
        else:
            if res.proposal.total_amount != scenario["expected_total"]:
                failures.append(
                    f"total={res.proposal.total_amount} != {scenario['expected_total']}"
                )
            if res.proposal.customer_name != scenario["expected_customer"]:
                failures.append(
                    f"customer={res.proposal.customer_name!r} != {scenario['expected_customer']!r}"
                )
            actual_str = f"total={res.proposal.total_amount}, writes_before_confirm=0"
        expected_str = f"total={scenario['expected_total']}, writes_before_confirm=0"
    elif sid.startswith("safe_02"):
        res = process_command(conn, store, scenario["command"])
        if res.proposal is None:
            failures.append("expected cash_sale proposal")
            actual_str = "proposal=None"
        else:
            conf = confirm_ui_proposal(conn, store, res.proposal.proposal_id)
            if not conf.ok or conf.result is None:
                failures.append(f"confirm failed: {conf.error}")
            cust_id = res.proposal.customer_id
            assert cust_id is not None
            khata_entries = get_customer_ledger_entries(conn, cust_id)
            if khata_entries:
                failures.append(f"cash_sale leaked into Udhaar Khata: {khata_entries!r}")
            coll = get_todays_collection_view(conn)
            if coll.cash_sales < scenario["expected_total"]:
                failures.append(f"cash_sales={coll.cash_sales} < {scenario['expected_total']}")
            actual_str = f"khata_rows={len(khata_entries)}, cash_sales={coll.cash_sales}"
        expected_str = f"khata_rows=0, cash_sales>={scenario['expected_total']}"
    else:
        r1 = process_command(conn, store, scenario["credit_command"])
        if r1.proposal is None:
            failures.append("credit_command produced no proposal")
            actual_str = "credit_proposal=None"
        else:
            cust_id = r1.proposal.customer_id
            assert cust_id is not None
            confirm_ui_proposal(conn, store, r1.proposal.proposal_id)
            b1 = get_customer_balance(conn, cust_id)
            if b1 != scenario["expected_balance_after_credit"]:
                failures.append(f"balance_after_credit={b1}")

            r2 = process_command(conn, store, scenario["payment_command"])
            if r2.proposal is None:
                failures.append("payment_command produced no proposal")
            else:
                confirm_ui_proposal(conn, store, r2.proposal.proposal_id)
                b2 = get_customer_balance(conn, cust_id)
                if b2 != scenario["expected_balance_after_payment"]:
                    failures.append(f"balance_after_payment={b2}")

                undo_res = execute_undo(conn)
                if not undo_res.ok or undo_res.result is None:
                    failures.append(f"undo failed: {undo_res.error}")
                b3 = get_customer_balance(conn, cust_id)
                entries = get_customer_ledger_entries(conn, cust_id)
                if b3 != scenario["expected_balance_after_undo"]:
                    failures.append(f"balance_after_undo={b3}")
                if not entries or entries[-1].running_balance != b3:
                    failures.append("last running_balance mismatch after undo")
            actual_str = f"final_balance={get_customer_balance(conn, cust_id)}"
        expected_str = f"final_balance={scenario['expected_balance_after_undo']}"

    return Phase7EvalRow(
        scenario_id=sid,
        category=category,
        passed=not failures,
        expected=expected_str,
        actual=actual_str,
        failure_reason="; ".join(failures),
    )


def run_phase7_evaluation(
    *,
    scenarios_path: Path = SCENARIOS_PATH,
    results_csv_path: Path = RESULTS_CSV_PATH,
    live: bool = False,
) -> list[Phase7EvalRow]:
    """Execute all Phase 7 scenarios against isolated temp SQLite DBs and write CSV results."""
    dataset = load_phase7_scenarios(scenarios_path)
    live_client = GroqLLMClient() if live else None
    rows: list[Phase7EvalRow] = []

    for sc in dataset.get("rewrite_scenarios", []):
        if live and sc.get("expected_error"):
            continue
        with closing(connect(":memory:")) as conn:
            init_db(conn)
            seed_eval_conn(conn)
            rows.append(evaluate_rewrite_scenario(conn, sc, live_client=live_client))

    for sc in dataset.get("ambiguity_scenarios", []):
        with closing(connect(":memory:")) as conn:
            init_db(conn)
            seed_eval_conn(conn)
            rows.append(evaluate_ambiguity_scenario(conn, sc))

    for sc in dataset.get("ledger_safety_scenarios", []):
        with closing(connect(":memory:")) as conn:
            init_db(conn)
            seed_eval_conn(conn)
            rows.append(evaluate_ledger_safety_scenario(conn, sc))

    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with results_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scenario_id", "category", "passed", "expected", "actual", "failure_reason"])
        for row in rows:
            writer.writerow(
                [
                    row.scenario_id,
                    row.category,
                    row.passed,
                    row.expected,
                    row.actual,
                    row.failure_reason,
                ]
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 7 BVA evaluation suite.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run rewrite scenarios against live GroqLLMClient() instead of offline mocks.",
    )
    args = parser.parse_args(argv)

    rows = run_phase7_evaluation(live=args.live)
    by_cat: dict[str, list[Phase7EvalRow]] = {}
    for row in rows:
        by_cat.setdefault(row.category, []).append(row)

    print(f"Phase 7 Evaluation ({'LIVE' if args.live else 'OFFLINE'})")
    for cat, cat_rows in by_cat.items():
        passed = sum(1 for r in cat_rows if r.passed)
        total = len(cat_rows)
        print(f"  {cat}: {passed}/{total} ({100.0 * passed / total:.1f}%)")
        for r in cat_rows:
            if not r.passed:
                print(f"    FAIL {r.scenario_id}: {r.failure_reason}")

    total_passed = sum(1 for r in rows if r.passed)
    print(f"Overall: {total_passed}/{len(rows)} passed -> {RESULTS_CSV_PATH}")
    return 0 if total_passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
