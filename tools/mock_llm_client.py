from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Sequence

from autogen_core import FunctionCall
from autogen_core.models import CreateResult, RequestUsage


class MockReplayChatCompletionClient:
    def __init__(
        self,
        model: str,
        agent: str,
        trace_path: str,
        model_info=None,
    ):
        self.model = model
        self._agent = agent
        self.model_info = model_info or {
            "function_calling": True,
            "json_output": True,
            "structured_output": True,
            "vision": False,
            "family": "mock",
        }
        self._responses = self._load_agent_responses(Path(trace_path), agent)
        self._index = 0

    async def create(
        self,
        messages: Sequence[object],
        *,
        tools=(),
        json_output=None,
        extra_create_args=None,
        cancellation_token=None,
    ) -> CreateResult:
        if self._index >= len(self._responses):
            raise RuntimeError(
                f"Mock replay exhausted for agent '{self._agent}'. "
                f"Available responses: {len(self._responses)}."
            )

        record = self._responses[self._index]
        self._index += 1
        content = self._deserialize_output(record.get("output_text", ""))
        usage = RequestUsage(
            prompt_tokens=int(record.get("prompt_tokens", 0)),
            completion_tokens=int(record.get("completion_tokens", 0)),
        )
        finish_reason = "function_calls" if isinstance(content, list) else "stop"
        return CreateResult(
            finish_reason=finish_reason,
            content=content,
            usage=usage,
            cached=False,
        )

    def count_tokens(self, messages: Sequence[object], *, tools=()) -> int:
        return sum(len(str(getattr(m, "content", ""))) for m in messages)

    def remaining_tokens(self, messages: Sequence[object], *, tools=()) -> int:
        return 1_000_000

    @staticmethod
    def _load_agent_responses(path: Path, agent: str) -> list[dict]:
        if not path.exists():
            raise FileNotFoundError(f"Mock trace file not found: {path}")

        rows: list[dict] = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("agent") == agent:
                    rows.append(record)
        if not rows:
            raise ValueError(f"No mock responses found for agent '{agent}' in {path}")
        return rows

    @staticmethod
    def _deserialize_output(output_text: str):
        stripped = (output_text or "").strip()
        if stripped.startswith("FunctionCall("):
            return [MockReplayChatCompletionClient._parse_function_call(stripped)]
        return output_text

    @staticmethod
    def _parse_function_call(text: str):
        match = re.match(
            r"FunctionCall\(id='(?P<id>[^']+)', arguments='(?P<arguments>.*)', name='(?P<name>[^']+)'\)$",
            text,
            re.DOTALL,
        )
        if not match:
            raise ValueError(f"Could not parse mock FunctionCall payload: {text[:200]}")

        call_id = match.group("id")
        call_name = match.group("name")
        raw_arguments = match.group("arguments")
        arguments = ast.literal_eval(f"'{raw_arguments}'")
        return FunctionCall(id=call_id, arguments=arguments, name=call_name)
