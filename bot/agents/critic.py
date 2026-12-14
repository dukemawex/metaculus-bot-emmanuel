from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TypeVar

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from bot.agents.protocols import CompletionClient, SearchClient
from bot.agents.react_loop import ReactLoop, load_prompt
from bot.llm.client import Model
from bot.models import CritiqueReview

T = TypeVar("T", bound=BaseModel)


class CriticAgent:
    def __init__(self, llm: CompletionClient, search: SearchClient, models: list[Model], max_search_turns: int) -> None:
        self.llm, self.search, self.models = llm, search, models
        self.max_search_turns = max_search_turns

    async def review(
        self,
        question_prompt: str,
        current_forecast: BaseModel,
        schema: type[T],
        *,
        blind_enabled: bool,
        before_date: str | None = None,
    ) -> tuple[BaseModel | None, CritiqueReview]:
        today = datetime.now(UTC).date().isoformat()
        blind: BaseModel | None = None
        if blind_enabled:
            blind_messages: list[ChatCompletionMessageParam] = [
                {"role": "system", "content": load_prompt("critic_blind_system.txt", today=today)},
                {"role": "user", "content": question_prompt},
            ]
            blind = await ReactLoop(self.llm, self.search, self.max_search_turns).run(
                self.models, blind_messages, schema, before_date=before_date
            )
        review_messages: list[ChatCompletionMessageParam] = [
            {
                "role": "system",
                "content": load_prompt(
                    "critic_review_system.txt",
                    today=today,
                    blind_forecast=json.dumps(blind.model_dump() if blind else {"unavailable": True}),
                ),
            },
            {
                "role": "user",
                "content": question_prompt + "\n\nCurrent forecast:\n" + json.dumps(current_forecast.model_dump()),
            },
        ]
        review = await ReactLoop(self.llm, self.search, self.max_search_turns).run(
            self.models, review_messages, CritiqueReview, before_date=before_date
        )
        return blind, review
