from __future__ import annotations

import pytest

from metaculus_bot.azure_foundry import (
    AZURE_GLM_SUPPORT_MODEL,
    AZURE_GPT_FORECASTER_MODEL,
    AzureFoundryLlm,
    azure_v1_endpoint,
    build_azure_foundry_llm,
    validate_azure_configuration,
)
from metaculus_bot.fallback_openrouter import build_llm_with_openrouter_fallback
from metaculus_bot.llm_configs import (
    DISAGREEMENT_ANALYZER_LLM,
    FORECASTER_LLMS,
    MARKET_QUERY_AUTHOR_LLM_CONFIG,
    MARKET_RANKER_LLM_CONFIG,
    PARSER_LLM,
    STACKER_FALLBACK_LLM,
    STACKER_LLM,
    SUMMARIZER_LLM,
)


def test_endpoint_normalizes_resource_and_v1_urls() -> None:
    assert azure_v1_endpoint("https://example.openai.azure.com") == (
        "https://example.openai.azure.com/openai/v1/"
    )
    assert azure_v1_endpoint("https://example.services.ai.azure.com/openai/v1") == (
        "https://example.services.ai.azure.com/openai/v1/"
    )
    with pytest.raises(ValueError, match="absolute HTTPS"):
        azure_v1_endpoint("http://example.openai.azure.com")


def test_validate_azure_configuration_reports_missing_workflow_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT"):
        validate_azure_configuration()


def test_azure_builder_uses_deployment_and_strips_openrouter_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "azure-key")

    llm = build_azure_foundry_llm(
        AZURE_GLM_SUPPORT_MODEL,
        reasoning={"effort": "low"},
        reasoning_effort="low",
        allowed_openai_params=["reasoning_effort"],
        extra_body={"provider": {"require_parameters": True}},
        max_tokens=123,
    )

    assert isinstance(llm, AzureFoundryLlm)
    assert llm.model == AZURE_GLM_SUPPORT_MODEL
    assert llm.litellm_kwargs["model"] == "openai/zai-org--glm-5.2-fp8"
    assert llm.litellm_kwargs["base_url"] == "https://example.openai.azure.com/openai/v1/"
    assert llm.litellm_kwargs["api_key"] == "azure-key"
    assert "reasoning" not in llm.litellm_kwargs
    assert "reasoning_effort" not in llm.litellm_kwargs
    assert "allowed_openai_params" not in llm.litellm_kwargs
    assert "extra_body" not in llm.litellm_kwargs


@pytest.mark.asyncio
async def test_invoke_fails_explicitly_when_azure_credentials_are_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    llm = build_azure_foundry_llm(AZURE_GPT_FORECASTER_MODEL)

    with pytest.raises(RuntimeError, match="AZURE_OPENAI_ENDPOINT"):
        await llm.invoke("test")


def test_general_builder_dispatches_azure_without_openrouter_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "azure-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "personal")
    monkeypatch.setenv("OAI_ANTH_OPENROUTER_KEY", "donated")

    llm = build_llm_with_openrouter_fallback(AZURE_GPT_FORECASTER_MODEL)

    assert isinstance(llm, AzureFoundryLlm)
    assert llm.model == AZURE_GPT_FORECASTER_MODEL


def test_production_model_roles_use_requested_azure_deployments() -> None:
    assert len(FORECASTER_LLMS) == 1
    assert FORECASTER_LLMS[0].model == AZURE_GPT_FORECASTER_MODEL
    support_models = (
        DISAGREEMENT_ANALYZER_LLM,
        PARSER_LLM,
        STACKER_LLM,
        STACKER_FALLBACK_LLM,
        SUMMARIZER_LLM,
    )
    assert all(llm.model == AZURE_GLM_SUPPORT_MODEL for llm in support_models)
    assert MARKET_RANKER_LLM_CONFIG["model"] == AZURE_GLM_SUPPORT_MODEL
    assert MARKET_QUERY_AUTHOR_LLM_CONFIG["model"] == AZURE_GLM_SUPPORT_MODEL
