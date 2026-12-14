from __future__ import annotations

from typing import Protocol, TypeVar

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from bot.llm.client import Model

T = TypeVar("T", bound=BaseModel)


class CompletionClient(Protocol):
    async def fallback_complete(self, models: list[Model], messages: list[ChatCompletionMessageParam]) -> str: ...


class DebateClient(CompletionClient, Protocol):
    def role_models(self, role: str, index: int) -> list[Model]: ...


class SearchClient(Protocol):
    async def search(self, query: str, *, before_date: str | None = None) -> list[dict[str, str]]: ...

    async def fetch(self, url: str) -> str: ...
