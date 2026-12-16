"""Azure OpenAI / Microsoft Foundry v1 model routing."""

from __future__ import annotations

import os
from typing import Any

from forecasting_tools import GeneralLlm

from metaculus_bot.constants import AZURE_OPENAI_API_KEY_ENV, AZURE_OPENAI_ENDPOINT_ENV

AZURE_MODEL_PREFIX = "azure/"
AZURE_GPT_FORECASTER_MODEL = "azure/gpt-5.6-sol-1"
AZURE_GLM_SUPPORT_MODEL = "azure/zai-org--glm-5.2-fp8"
AZURE_API_BASE_SUFFIX = "/openai/v1/"


def is_azure_foundry_model(model: str) -> bool:
    return model.startswith(AZURE_MODEL_PREFIX)


def azure_v1_endpoint(endpoint: str) -> str:
    normalized = endpoint.strip().rstrip("/")
    if not normalized.startswith("https://"):
        raise ValueError(f"{AZURE_OPENAI_ENDPOINT_ENV} must be an absolute HTTPS URL")
    if normalized.endswith("/openai/v1"):
        return normalized + "/"
    return normalized + AZURE_API_BASE_SUFFIX


def validate_azure_configuration() -> None:
    missing = [
        env_name
        for env_name in (AZURE_OPENAI_API_KEY_ENV, AZURE_OPENAI_ENDPOINT_ENV)
        if not os.getenv(env_name)
    ]
    if missing:
        raise RuntimeError("Missing required environment variables: " + ", ".join(missing))
    azure_v1_endpoint(os.environ[AZURE_OPENAI_ENDPOINT_ENV])


class AzureFoundryLlm(GeneralLlm):
    """A forecasting-tools LLM bound to an Azure v1 deployment."""

    def __init__(self, *, model: str, **kwargs: Any) -> None:
        if not is_azure_foundry_model(model):
            raise ValueError(f"Not an Azure deployment slug: {model!r}")

        deployment = model.removeprefix(AZURE_MODEL_PREFIX)
        if not deployment:
            raise ValueError("Azure deployment slug is missing its deployment name")

        kwargs.pop("reasoning", None)
        kwargs.pop("reasoning_effort", None)
        kwargs.pop("allowed_openai_params", None)
        extra_body = kwargs.get("extra_body")
        if isinstance(extra_body, dict):
            extra_body = {key: value for key, value in extra_body.items() if key != "provider"}
            if extra_body:
                kwargs["extra_body"] = extra_body
            else:
                kwargs.pop("extra_body")

        endpoint = os.getenv(AZURE_OPENAI_ENDPOINT_ENV)
        api_key = os.getenv(AZURE_OPENAI_API_KEY_ENV)
        if endpoint:
            kwargs["base_url"] = azure_v1_endpoint(endpoint)
        if api_key:
            kwargs["api_key"] = api_key

        super().__init__(model=f"openai/{deployment}", **kwargs)
        self.model = model

    async def invoke(self, prompt: Any, system_prompt: str | None = None) -> str:  # type: ignore[override]
        endpoint = os.getenv(AZURE_OPENAI_ENDPOINT_ENV)
        api_key = os.getenv(AZURE_OPENAI_API_KEY_ENV)
        if not endpoint:
            raise RuntimeError(f"Missing required environment variable: {AZURE_OPENAI_ENDPOINT_ENV}")
        if not api_key:
            raise RuntimeError(f"Missing required environment variable: {AZURE_OPENAI_API_KEY_ENV}")

        self.litellm_kwargs["base_url"] = azure_v1_endpoint(endpoint)
        self.litellm_kwargs["api_key"] = api_key
        return await super().invoke(prompt, system_prompt)


def build_azure_foundry_llm(model: str, **kwargs: Any) -> AzureFoundryLlm:
    return AzureFoundryLlm(model=model, **kwargs)
