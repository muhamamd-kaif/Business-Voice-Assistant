"""Prompt loading and formatting helpers for Phase 3b LLM parsing."""

from __future__ import annotations

from pathlib import Path

DEFAULT_SYSTEM_PROMPT_PATH = (
    Path(__file__).resolve().parents[3] / "prompts" / "parse_system.md"
)


def load_system_prompt(path: Path | None = None) -> str:
    """Load and return the system prompt markdown text."""
    prompt_path = path or DEFAULT_SYSTEM_PROMPT_PATH
    if not prompt_path.is_file():
        raise FileNotFoundError(f"System prompt file not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()


def build_user_prompt(text: str, *, normalised_text: str | None = None) -> str:
    """Format a shopkeeper utterance for the LLM parser."""
    cleaned = text.strip()
    if normalised_text and normalised_text.strip() and normalised_text.strip() != cleaned:
        return (
            f"Command: {cleaned}\n"
            f"Normalised: {normalised_text.strip()}"
        )
    return f"Command: {cleaned}"

