"""Interactive CLI to test Phase 3a parsing and proposal previews without committing."""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bva.db import connect, init_db
from bva.nlp import parse_command, proposal_from_parsed
from bva.nlp.parser import WRITE_INTENTS
from bva.services import LedgerError, ProposalStore, list_items


def _format_resolution(res) -> str:
    if res is None:
        return "none"
    if res.match is not None:
        return f"{res.status}: {res.match.name} (id={res.match.id}, score={res.score})"
    if res.candidates:
        names = ", ".join(f"{c.name} ({c.score})" for c in res.candidates)
        return f"{res.status}: [{names}]"
    return f"{res.status} (score={res.score})"


def run_repl(db_path: Path) -> None:
    """Run an interactive prompt that parses phrases and prints proposal previews."""
    with closing(connect(db_path)) as conn:
        init_db(conn)
        if not list_items(conn):
            print(
                f"Note: {db_path} has no items yet. "
                "Run `python scripts/seed.py` first for sample data."
            )

        store = ProposalStore()
        print(f"Using database: {db_path}")
        print("Type a command (or press Enter on an empty line to quit).")

        while True:
            try:
                raw = input("\n> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not raw.strip():
                break

            parsed = parse_command(conn, raw)
            print(f"Normalised   : {parsed.normalised_text}")
            print(f"Intent       : {parsed.intent} (understood={parsed.understood})")
            print("Slots        :")
            print(
                f"  customer   : {parsed.customer_name!r} -> "
                f"{_format_resolution(parsed.customer_resolution)}"
            )
            if parsed.items:
                print("  items      :")
                for item in parsed.items:
                    print(
                        f"    - name={item.raw_name!r}, qty={item.quantity}, "
                        f"unit={item.unit}, match={_format_resolution(item.resolution)}"
                    )
            else:
                print("  items      : []")
            print(f"  amount     : {parsed.amount}")
            print(f"  target_date: {parsed.target_date}")
            print(f"Missing slots: {list(parsed.missing_slots)}")
            print(f"Questions    : {list(parsed.questions)}")

            if parsed.intent in WRITE_INTENTS and parsed.is_ready:
                try:
                    proposal = proposal_from_parsed(conn, store, parsed)
                except LedgerError as exc:
                    print(f"Proposal     : cannot preview ({exc})")
                else:
                    print(
                        f"Proposal     : id={proposal.proposal_id}, "
                        f"type={proposal.type}, total=Rs {proposal.total_amount} "
                        "(preview only, nothing committed)"
                    )
                    if proposal.customer_name:
                        print(f"  customer   : {proposal.customer_name}")
                    for line in proposal.lines:
                        print(
                            f"  - {line.item_name}: {line.quantity} {line.unit} "
                            f"x Rs {line.unit_price} = Rs {line.line_total}"
                        )
            elif parsed.intent == "sale":
                print("Proposal     : waiting for payment_type (Cash hai ya udhaar?)")
            elif parsed.intent in WRITE_INTENTS:
                print("Proposal     : waiting for missing/ambiguous slots")
            elif parsed.understood:
                print(f"Proposal     : N/A ({parsed.intent} does not write to ledger)")
            else:
                print("Proposal     : N/A (not understood)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive BVA Phase 3a parser tester.")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(os.environ.get("BVA_DB_PATH", "bva.db")),
        help="Path to SQLite DB file (default: BVA_DB_PATH or bva.db)",
    )
    args = parser.parse_args()
    run_repl(args.db)


if __name__ == "__main__":
    main()
