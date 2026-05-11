"""
tools/llm_client.py  –  AutoGen client factory with usage tracking.

Single entry point for instantiating an AutoGen chat-completion client
from any LLMConfig preset.  Automatically records token usage and cost
through tools/observability.py after every call.

Usage
-----
    from tools.config_loader import get_config
    from tools.llm_client import build_client

    cfg    = get_config("openai-gpt-4o")          # or list_configs()[0]
    client = build_client(cfg, agent="SchemaDiscovery")

    # Use it exactly like a raw AutoGen client:
    response = await client.create(messages)       # returns CreateResult
    text = response.content                        # str

Supported providers
-------------------
    openai    →  OpenAIChatCompletionClient   (also works for custom base_url endpoints)
    anthropic →  AnthropicChatCompletionClient

Token tracking
--------------
    Every call is automatically recorded in tools/observability via a thin
    middleware wrapper.  No extra code needed at the call site.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Sequence

from tools.config_loader import LLMConfig

if TYPE_CHECKING:
    from autogen_core.models import (
        ChatCompletionClient,
        LLMMessage,
        CreateResult,
        RequestUsage,
    )


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def build_client(cfg: LLMConfig, agent: str = "unknown") -> "ChatCompletionClient":
    """
    Build a tracked AutoGen chat-completion client from an LLMConfig preset.

    Parameters
    ----------
    cfg : LLMConfig
        A fully-resolved config from config_loader.get_config() or list_configs().
    agent : str
        Label used in observability records (e.g. "SchemaDiscovery").

    Returns
    -------
    ChatCompletionClient
        Wraps OpenAIChatCompletionClient or AnthropicChatCompletionClient.
        Both expose the same async `.create(messages)` interface.
        Token usage is recorded in tools/observability after each call.

    Raises
    ------
    ValueError
        If cfg.provider is not "openai" or "anthropic".
    """
    if cfg.provider == "openai":
        base = _build_openai_client(cfg)
    elif cfg.provider == "anthropic":
        base = _build_anthropic_client(cfg)
    elif cfg.provider == "mock":
        base = _build_mock_client(cfg, agent)
    else:
        raise ValueError(
            f"Unsupported provider '{cfg.provider}'. "
            "Must be 'openai', 'anthropic', or 'mock'."
        )

    return _TrackedClient(base, cfg=cfg, agent=agent)


# ---------------------------------------------------------------------------
# Provider-specific raw client builders
# ---------------------------------------------------------------------------

def _build_openai_client(cfg: LLMConfig) -> "ChatCompletionClient":
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    kwargs: dict = dict(model=cfg.model, api_key=cfg.api_key)
    if cfg.base_url:
        kwargs["base_url"] = cfg.base_url
    if cfg.model_info:
        kwargs["model_info"] = cfg.model_info

    return OpenAIChatCompletionClient(**kwargs)


def _build_anthropic_client(cfg: LLMConfig) -> "ChatCompletionClient":
    from autogen_ext.models.anthropic import AnthropicChatCompletionClient

    kwargs: dict = dict(model=cfg.model, api_key=cfg.api_key)
    if cfg.base_url:
        kwargs["base_url"] = cfg.base_url

    return AnthropicChatCompletionClient(**kwargs)


def _build_mock_client(cfg: LLMConfig, agent: str) -> "ChatCompletionClient":
    from tools.mock_llm_client import MockReplayChatCompletionClient

    if not cfg.mock_trace_path:
        raise ValueError(
            f"Mock config '{cfg.file_name}' requires 'mock_trace_path'."
        )

    return MockReplayChatCompletionClient(
        model=cfg.model,
        agent=agent,
        trace_path=cfg.mock_trace_path,
        model_info=cfg.model_info,
    )


# ---------------------------------------------------------------------------
# Tracking middleware
# ---------------------------------------------------------------------------

class _TrackedClient:
    """
    Thin async wrapper around any AutoGen ChatCompletionClient.

    Intercepts `.create()` calls, forwards them to the underlying client,
    then records the response's token usage in tools/observability.

    All other attributes (model_info, count_tokens, etc.) are delegated
    transparently to the wrapped client so callers don't notice the wrapper.
    """

    def __init__(self, client: "ChatCompletionClient", cfg: LLMConfig, agent: str):
        self._client = client
        self._cfg = cfg
        self._agent = agent

    # ------------------------------------------------------------------
    # Primary method — async create
    # ------------------------------------------------------------------

    async def create(
        self,
        messages: "Sequence[LLMMessage]",
        *,
        tools=(),
        json_output=None,
        extra_create_args=None,
        cancellation_token=None,
    ) -> "CreateResult":
        import time
        from tools.observability import record as obs_record
        from tools.logger import get_logger
        
        logger = get_logger("LLMClient")

        extra_create_args = extra_create_args or {}
        serialized_prompt = _serialize_messages(messages)

        # Log the request
        logger.info(f"LLM API Request to {self._cfg.model}", extra={
            "agent": self._agent,
            "provider": self._cfg.provider,
            "messages": [m.model_dump() if hasattr(m, 'model_dump') else str(m) for m in messages]
        })

        t0 = time.perf_counter()
        result = await self._client.create(
            messages,
            tools=tools,
            json_output=json_output,
            extra_create_args=extra_create_args,
            cancellation_token=cancellation_token,
        )
        latency_ms = (time.perf_counter() - t0) * 1_000

        # Extract token counts from the CreateResult
        usage: "RequestUsage | None" = getattr(result, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
        completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
        serialized_output = _serialize_output(getattr(result, "content", None))

        obs_record(
            agent=self._agent,
            model=self._cfg.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            input_cost_per_mtok=self._cfg.cost.input_cost_per_mtok,
            output_cost_per_mtok=self._cfg.cost.output_cost_per_mtok,
            input_prompt=serialized_prompt,
            output_text=serialized_output,
        )

        return result

    # ------------------------------------------------------------------
    # Delegate everything else to the wrapped client
    # ------------------------------------------------------------------

    def __getattr__(self, name: str):
        return getattr(self._client, name)

    def __repr__(self) -> str:
        return (
            f"<_TrackedClient agent={self._agent!r} "
            f"model={self._cfg.model!r} provider={self._cfg.provider!r}>"
        )


def _serialize_messages(messages: "Sequence[LLMMessage]") -> str:
    parts: list[str] = []
    for msg in messages:
        source = getattr(msg, "source", None) or getattr(msg, "type", None) or msg.__class__.__name__
        content = getattr(msg, "content", None)
        if isinstance(content, list):
            content_str = _serialize_output(content)
        else:
            content_str = str(content)
        parts.append(f"[{source}]\n{content_str}")
    return "\n\n".join(parts)


def _serialize_output(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        items: list[str] = []
        for item in content:
            if hasattr(item, "model_dump"):
                try:
                    items.append(json.dumps(item.model_dump(), ensure_ascii=False, indent=2))
                except Exception:
                    items.append(str(item))
            else:
                items.append(str(item))
        return "\n".join(items)
    if hasattr(content, "model_dump"):
        try:
            return json.dumps(content.model_dump(), ensure_ascii=False, indent=2)
        except Exception:
            return str(content)
    return str(content)
