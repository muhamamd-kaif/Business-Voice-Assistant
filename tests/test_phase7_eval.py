"""Phase 7 offline evaluation tests (SPEC Sections 3, 7, 8; Hard Rules 1, 2, 4, 6)."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import pytest

from scripts.eval_phase7 import (
    SCENARIOS_PATH,
    evaluate_ambiguity_scenario,
    evaluate_ledger_safety_scenario,
    evaluate_rewrite_scenario,
    load_phase7_scenarios,
    run_phase7_evaluation,
    seed_eval_conn,
)

_DATASET = load_phase7_scenarios(SCENARIOS_PATH)


@pytest.fixture
def eval_conn(db_conn: sqlite3.Connection) -> sqlite3.Connection:
    """Seed an isolated temporary DB for Phase 7 evaluation tests."""
    seed_eval_conn(db_conn)
    return db_conn


@pytest.mark.parametrize(
    "scenario",
    _DATASET["rewrite_scenarios"],
    ids=[s["id"] for s in _DATASET["rewrite_scenarios"]],
)
def test_phase7_rewrite_guardrail_scenarios(
    eval_conn: sqlite3.Connection,
    scenario: dict,
) -> None:
    row = evaluate_rewrite_scenario(eval_conn, scenario, live_client=None)
    assert row.passed, f"{row.scenario_id} failed: {row.failure_reason}"


@pytest.mark.parametrize(
    "scenario",
    _DATASET["ambiguity_scenarios"],
    ids=[s["id"] for s in _DATASET["ambiguity_scenarios"]],
)
def test_phase7_ambiguity_clarification_scenarios(
    eval_conn: sqlite3.Connection,
    scenario: dict,
) -> None:
    row = evaluate_ambiguity_scenario(eval_conn, scenario)
    assert row.passed, f"{row.scenario_id} failed: {row.failure_reason}"


@pytest.mark.parametrize(
    "scenario",
    _DATASET["ledger_safety_scenarios"],
    ids=[s["id"] for s in _DATASET["ledger_safety_scenarios"]],
)
def test_phase7_ledger_safety_scenarios(
    eval_conn: sqlite3.Connection,
    scenario: dict,
) -> None:
    row = evaluate_ledger_safety_scenario(eval_conn, scenario)
    assert row.passed, f"{row.scenario_id} failed: {row.failure_reason}"


def test_phase7_eval_runner_offline_writes_csv_and_passes_100_percent(
    tmp_path: Path,
) -> None:
    csv_out = tmp_path / "results_phase7.csv"
    rows = run_phase7_evaluation(
        scenarios_path=SCENARIOS_PATH,
        results_csv_path=csv_out,
        live=False,
    )
    assert len(rows) == (
        len(_DATASET["rewrite_scenarios"])
        + len(_DATASET["ambiguity_scenarios"])
        + len(_DATASET["ledger_safety_scenarios"])
    )
    assert all(r.passed for r in rows)
    assert csv_out.is_file()
    with csv_out.open("r", encoding="utf-8", newline="") as handle:
        parsed_rows = list(csv.DictReader(handle))
    assert len(parsed_rows) == len(rows)
    assert all(r["passed"] == "True" for r in parsed_rows)
