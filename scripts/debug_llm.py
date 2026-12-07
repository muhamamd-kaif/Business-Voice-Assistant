"""Debug script to inspect raw GroqLLMClient JSON output for a sample command."""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bva.llm import GroqLLMClient, load_system_prompt


def main() -> None:
    load_dotenv()
    system_prompt = load_system_prompt()
    client = GroqLLMClient()
    text = "Bilal ne 300 rupay diye"
    raw = client.complete_json(system_prompt, text)
    print("RAW RESPONSE:")
    print(raw)


if __name__ == "__main__":
    main()
