"""Deterministic fake LLM client for offline unit tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from bva.llm.client import ToolCall, ToolCompletion


class FakeLLMClient:
    """In-memory LLMClient returning canned or computed JSON / tool-call responses."""

    def __init__(
        self,
        *,
        responses: dict[str, str | dict[str, Any]] | None = None,
        default_response: str | dict[str, Any] | None = None,
        handler: Callable[[str, str], str] | None = None,
        tool_responses: dict[str, ToolCompletion | list[ToolCall]] | None = None,
        default_tool_completion: ToolCompletion | None = None,
        tool_handler: Callable[[str, str, list[dict[str, Any]]], ToolCompletion]
        | None = None,
        error: Exception | None = None,
    ) -> None:
        self.responses = responses or {}
        self.default_response = default_response
        self.handler = handler
        self.tool_responses = tool_responses or {}
        self.default_tool_completion = default_tool_completion
        self.tool_handler = tool_handler
        self.error = error
        self.calls: list[tuple[str, str]] = []
        self.tool_calls: list[tuple[str, str, list[dict[str, Any]]]] = []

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

    def complete_with_tools(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
    ) -> ToolCompletion:
        """Record the tool-calling prompt and return a scripted ToolCompletion."""
        self.tool_calls.append((system_prompt, user_prompt, tools))
        if self.error is not None:
            raise self.error
        if self.tool_handler is not None:
            return self.tool_handler(system_prompt, user_prompt, tools)

        for key, value in self.tool_responses.items():
            if key in user_prompt:
                if isinstance(value, ToolCompletion):
                    return value
                return ToolCompletion(tool_calls=tuple(value))

        if self.default_tool_completion is not None:
            return self.default_tool_completion

        return ToolCompletion()


def _serialise(value: str | dict[str, Any]) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value)

