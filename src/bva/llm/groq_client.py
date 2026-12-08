"""Groq-backed implementation of the provider-agnostic LLMClient interface."""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv
from groq import Groq

from bva.llm.client import LLMError, ToolCall, ToolCompletion

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"


class GroqLLMClient:
    """LLMClient wrapper around the Groq Chat Completions API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
        load_env: bool = True,
    ) -> None:
        if load_env and client is None and api_key is None:
            load_dotenv()

        self.model = model or os.environ.get("GROQ_MODEL") or DEFAULT_GROQ_MODEL
        if client is not None:
            self._client = client
            return

        resolved_key = (api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")).strip()
        if not resolved_key:
            raise LLMError("GROQ_API_KEY is missing. Set it in .env or pass api_key.")
        self._client = Groq(api_key=resolved_key)

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Send system + user prompts to Groq and return the assistant message content."""
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = response.choices[0].message.content
        except Exception as exc:  # pragma: no cover - defensive wrap around SDK errors
            raise LLMError(f"Groq completion failed: {exc}") from exc

        if not content:
            raise LLMError("Groq returned an empty completion.")
        return content

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        """Alias for complete() returning raw JSON string."""
        return self.complete(system_prompt, user_prompt)

    def complete_with_tools(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
    ) -> ToolCompletion:
        """Send prompts + JSON tool schemas to Groq with tool_choice='auto'."""
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                temperature=0,
                tools=tools,
                tool_choice="auto",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            message = response.choices[0].message
        except Exception as exc:  # pragma: no cover - defensive wrap around SDK errors
            raise LLMError(f"Groq tool completion failed: {exc}") from exc

        parsed_calls: list[ToolCall] = []
        for tc in getattr(message, "tool_calls", None) or ():
            fn = getattr(tc, "function", None)
            name = getattr(fn, "name", "") if fn is not None else ""
            raw_args = getattr(fn, "arguments", "{}") if fn is not None else "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise LLMError(f"Invalid tool call arguments JSON: {exc}") from exc
            if not isinstance(args, dict):
                raise LLMError("Tool call arguments must be a JSON object.")
            parsed_calls.append(
                ToolCall(
                    name=name,
                    arguments=args,
                    id=str(getattr(tc, "id", "") or ""),
                )
            )

        return ToolCompletion(
            tool_calls=tuple(parsed_calls),
            content=getattr(message, "content", None),
        )

