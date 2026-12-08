"""Streamlit entrypoint for the Business Voice Assistant UI (Phase 5)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bva.ui.app import render_app


def main() -> None:
    load_dotenv()
    db_path = Path(os.environ.get("BVA_DB_PATH", "bva.db"))
    render_app(db_path)


if __name__ == "__main__":
    main()
