from __future__ import annotations

import asyncio
import logging
import os
import random
from dataclasses import dataclass

import requests
from openai import APIStatusError, AsyncOpenAI, OpenAIError
from openai.types.chat import ChatCompletionMessageParam

from bot.config import BotConfig
from bot.llm.limits import RequestLimiter

logger = logging.getLogger(__name__)
NVIDIA_BASE = "https://integrate.api.nvidia.com/v1"
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
AZURE_API_BASE_SUFFIX = "/openai/v1/"


@dataclass(frozen=True)
class Model:
    provider: str
    model_id: str


class LLMClient:
    def __init__(self, config: BotConfig, budget: RequestLimiter) -> None:
        self.budget = budget
        self.events: list[dict[str, object]] = []
        providers = {choice.provider for choice in config.forecaster_models + config.critic_models}
        self.clients = {}
        if "nvidia" in providers:
            self.clients["nvidia"] = AsyncOpenAI(
                api_key=os.environ["NVIDIA_API_KEY"], base_url=NVIDIA_BASE, max_retries=0
            )
        if "openrouter" in providers:
            self.clients["openrouter"] = AsyncOpenAI(
                api_key=os.environ["OPENROUTER_API_KEY"], base_url=OPENROUTER_BASE, max_retries=0
            )
        if "azure" in providers:
            endpoint = self.azure_v1_endpoint(os.environ["AZURE_OPENAI_ENDPOINT"])
            self.clients["azure"] = AsyncOpenAI(
                api_key=os.environ["AZURE_OPENAI_API_KEY"], base_url=endpoint, max_retries=0
            )
        self.available = self._available_models(config)

    @staticmethod
    def azure_v1_endpoint(endpoint: str) -> str:
        normalized = endpoint.strip().rstrip("/")
        if not normalized.startswith("https://"):
            raise ValueError("AZURE_OPENAI_ENDPOINT must be an absolute HTTPS URL")
        if normalized.endswith("/openai/v1"):
            return normalized + "/"
        return normalized + AZURE_API_BASE_SUFFIX

    @staticmethod
    def _catalog(url: str, api_key: str, *, auth_header: str = "Authorization") -> set[str]:
        auth_value = f"Bearer {api_key}" if auth_header == "Authorization" else api_key
        response = requests.get(url, headers={auth_header: auth_value}, timeout=20)
        response.raise_for_status()
        payload = response.json()
        return {str(entry["id"]) for entry in payload.get("data", []) if isinstance(entry, dict) and "id" in entry}

    def _available_models(self, config: BotConfig) -> dict[str, list[Model]]:
        catalogs: dict[str, set[str]] = {}
        providers = {choice.provider for choice in config.forecaster_models + config.critic_models}
        for provider in providers:
            if provider == "nvidia":
                url, key_env, auth_header = f"{NVIDIA_BASE}/models", "NVIDIA_API_KEY", "Authorization"
            elif provider == "openrouter":
                url, key_env, auth_header = f"{OPENROUTER_BASE}/models", "OPENROUTER_API_KEY", "Authorization"
            else:
                url = f"{self.azure_v1_endpoint(os.environ['AZURE_OPENAI_ENDPOINT'])}models"
                key_env, auth_header = "AZURE_OPENAI_API_KEY", "api-key"
            key = os.getenv(key_env, "")
            try:
                catalogs[provider] = self._catalog(url, key, auth_header=auth_header) if key else set()
            except requests.RequestException:
                logger.exception("Could not load %s model catalog", provider)
                catalogs[provider] = set()
        available: dict[str, list[Model]] = {"forecaster": [], "critic": []}
        for role, choices in (("forecaster", config.forecaster_models), ("critic", config.critic_models)):
            for choice in choices:
                if choice.model not in catalogs[choice.provider]:
                    logger.warning("Skipping unavailable %s model %s/%s", role, choice.provider, choice.model)
                    continue
                available[role].append(Model(choice.provider, choice.model))
        if not available["forecaster"] or not available["critic"]:
            raise RuntimeError("No configured models were available in the provider catalogs")
        return available

    async def complete(self, model: Model, messages: list[ChatCompletionMessageParam]) -> str:
        client = self.clients[model.provider]
        last_error: Exception | None = None
        for attempt in range(3):
            await self.budget.acquire(model.provider)
            request_messages = messages.copy()
            try:
                if model.provider == "azure":
                    result = await client.chat.completions.create(
                        model=model.model_id,
                        messages=request_messages,
                    )
                else:
                    result = await client.chat.completions.create(
                        model=model.model_id,
                        messages=request_messages,
                        temperature=0.2,
                    )
                content = result.choices[0].message.content
                if not content:
                    raise ValueError(f"Empty completion from {model.model_id}")
                self.events.append(
                    {
                        "provider": model.provider,
                        "model": model.model_id,
                        "attempt": attempt + 1,
                        "messages": request_messages,
                        "response": content,
                    }
                )
                return content
            except APIStatusError as exc:
                last_error = exc
                self.events.append(
                    {
                        "provider": model.provider,
                        "model": model.model_id,
                        "attempt": attempt + 1,
                        "messages": request_messages,
                        "error": str(exc),
                        "status_code": exc.status_code,
                    }
                )
                if exc.status_code != 429 and exc.status_code < 500:
                    raise
                if attempt < 2:
                    await asyncio.sleep(min(30.0, 2**attempt + random.uniform(0, 1)))  # noqa: S311  # Retry jitter is not security-sensitive.
            except Exception as exc:
                self.events.append(
                    {
                        "provider": model.provider,
                        "model": model.model_id,
                        "attempt": attempt + 1,
                        "messages": request_messages,
                        "error": str(exc),
                    }
                )
                raise
        assert last_error is not None
        raise last_error

    async def fallback_complete(self, models: list[Model], messages: list[ChatCompletionMessageParam]) -> str:
        errors: list[str] = []
        for model in models:
            try:
                return await self.complete(model, messages)
            except (OpenAIError, ValueError) as exc:
                logger.warning("%s/%s failed: %s", model.provider, model.model_id, exc)
                errors.append(f"{model.provider}/{model.model_id}: {exc}")
        raise RuntimeError("All configured models failed: " + "; ".join(errors))

    def role_models(self, role: str, index: int) -> list[Model]:
        choices = self.available[role]
        return [choices[(index + offset) % len(choices)] for offset in range(len(choices))]
