from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from typing import Any

from litellm import acompletion

from metaculus_bot.azure_foundry import azure_v1_endpoint, is_azure_foundry_model
from metaculus_bot.constants import OAI_ANTH_OPENROUTER_KEY_ENV, OPENROUTER_API_KEY_ENV
from metaculus_bot.fallback_openrouter import (
    record_donated_key_fallback,
    should_retry_with_general_key,
    should_route_via_donated_key,
)
from metaculus_bot.research.agentic.types import LoopConfig

LlmCall = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], Awaitable[Any]]


def _resolve_model_route(model_id: str) -> tuple[str, bool, str | None, str | None]:
    if is_azure_foundry_model(model_id):
        model = f"openai/{model_id.removeprefix('azure/')}"
        azure_key = os.getenv("AZURE_OPENAI_API_KEY")
        azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        if not azure_key:
            raise RuntimeError("Missing required environment variable: AZURE_OPENAI_API_KEY")
        if not azure_endpoint:
            raise RuntimeError("Missing required environment variable: AZURE_OPENAI_ENDPOINT")
        return model, True, azure_key, azure_v1_endpoint(azure_endpoint)
    model = model_id if model_id.startswith("openrouter/") else f"openrouter/{model_id}"
    return model, False, None, None


def _completion_kwargs(
    *,
    model: str,
    config: LoopConfig,
    is_azure: bool,
    azure_key: str | None,
    azure_base_url: str | None,
    messages: list[dict[str, Any]],
    tools_json: list[dict[str, Any]] | None,
    api_key: str | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": model,
        # Shallow copy: litellm may mutate the caller's list in place in some
        # code paths; copying the container preserves the loop's append-only
        # prefix (dict identity is kept — providers cache on it).
        # Shallow copy: litellm may mutate the list container in place; preserve
        # the loop's append-only prefix while keeping message dict identity.
        "messages": list(messages),
        "parallel_tool_calls": True,
        "temperature": None,
        # litellm ≥1.92 eagerly imports its proxy MCP-gateway handler whenever
        # tools is passed. The loop owns dispatch, so skip that unused import.
        "_skip_mcp_handler": True,
    }
    if is_azure:
        kwargs["api_key"] = azure_key
        kwargs["api_base"] = azure_base_url
    else:
        kwargs["reasoning_effort"] = config.reasoning_effort
        # OpenRouter's LiteLLM adapter needs this whitelist to pass the parameter.
        kwargs["allowed_openai_params"] = ["reasoning_effort"]
    if tools_json is not None:
        kwargs["tools"] = tools_json
    if api_key and not is_azure:
        kwargs["api_key"] = api_key
    return kwargs


def build_default_llm_call(config: LoopConfig) -> LlmCall:
    model, is_azure, azure_key, azure_base_url = _resolve_model_route(config.model)
    donated_key = os.getenv(OAI_ANTH_OPENROUTER_KEY_ENV)
    personal_key = os.getenv(OPENROUTER_API_KEY_ENV)
    use_fallback = (
        not is_azure
        and should_route_via_donated_key(model)
        and donated_key
        and personal_key
        and donated_key != personal_key
    )

    async def _call_once(
        messages: list[dict[str, Any]], tools_json: list[dict[str, Any]] | None, api_key: str | None
    ) -> Any:
        kwargs = _completion_kwargs(
            model=model,
            config=config,
            is_azure=is_azure,
            azure_key=azure_key,
            azure_base_url=azure_base_url,
            messages=messages,
            tools_json=tools_json,
            api_key=api_key,
        )
        return await acompletion(**kwargs)

    async def _call(messages: list[dict[str, Any]], tools_json: list[dict[str, Any]] | None) -> Any:
        if use_fallback:
            assert donated_key is not None
            assert personal_key is not None
            try:
                return await _call_once(messages, tools_json, donated_key)
            except Exception as exc:  # HARNESS-SCAN-EXEMPT-broad-except  # classifier re-raises non-key-scoped errors
                if not should_retry_with_general_key(exc):
                    raise
                # Same accounting as FallbackOpenRouterLlm.invoke: counted once in the
                # generic total (plus at most one subset) and logged as a PAID
                # PERSONAL-KEY FALLBACK. Without this the highest-volume donated-key
                # path in the bot — v2 runs on every question in all four prod
                # workflows — failed over to the paid key completely silently.
                await record_donated_key_fallback(model, exc)
                return await _call_once(messages, tools_json, personal_key)

        api_key = donated_key if should_route_via_donated_key(model) and donated_key else personal_key
        # The counted/logged fallback DECISION is now shared with fallback_openrouter
        # (record_donated_key_fallback). Only the transport differs: this path calls
        # raw litellm.acompletion for tool-loop support, where the wrapper goes
        # through GeneralLlm. Share the transport too if this grows a retry ladder.
        return await _call_once(messages, tools_json, api_key)

    return _call
