"""Deterministic fake LLM client for offline unit tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any


class FakeLLMClient:
    """In-memory LLMClient returning canned or computed JSON responses."""

    def __init__(
        self,
        *,
        responses: dict[str, str | dict[str, Any]] | None = None,
        default_response: str | dict[str, Any] | None = None,
        handler: Callable[[str, str], str] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.responses = responses or {}
        self.default_response = default_response
        self.handler = handler
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Record the prompt pair and return a deterministic response."""
        self.calls.append((system_prompt, user_prompt))
        if self.error is not None:
            raise self.error
        if self.handler is not None:
            return self.handler(system_prompt, user_prompt)

        for key, value in self.responses.items():
            if key in user_prompt:
                return _serialise(value)

        if self.default_response is not None:
            return _serialise(self.default_response)

        return json.dumps(
            {
                "intent": "unknown",
                "customer": None,
                "items": [],
                "payment_type": "unknown",
                "amount": None,
                "date": None,
            }
        )

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        """Alias for complete() returning raw JSON string."""
        return self.complete(system_prompt, user_prompt)


def _serialise(value: str | dict[str, Any]) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value)

