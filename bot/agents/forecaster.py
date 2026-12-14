from __future__ import annotations

import json
from datetime import UTC, datetime

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from bot.agents.protocols import CompletionClient, SearchClient
from bot.agents.react_loop import ReactLoop, load_prompt
from bot.config import Refinements
from bot.llm.client import Model
from bot.models import CritiqueReview


class ForecasterAgent:
    def __init__(self, loop: ReactLoop, models: list[Model], system_prompt: str) -> None:
        self.loop, self.models = loop, models
        self.messages: list[ChatCompletionMessageParam] = [{"role": "system", "content": system_prompt}]

    @classmethod
    def create(
        cls,
        *,
        llm: CompletionClient,
        search: SearchClient,
        models: list[Model],
        rounds: int,
        refinements: Refinements,
    ) -> ForecasterAgent:
        today = datetime.now(UTC).date().isoformat()
        outside_view = (
            "Outside view first: name 1-3 reference classes and their base rates before question-specific evidence."
            if refinements.outside_view_first
            else ""
        )
        status_quo = (
            "Status quo: explicitly answer, 'What happens if nothing changes before the resolution date?'"
            if refinements.status_quo_weighting
            else ""
        )
        system = load_prompt("forecaster_system.txt", today=today, outside_view=outside_view, status_quo=status_quo)
        return cls(ReactLoop(llm, search, rounds), models, system)

    async def forecast(
        self, question_prompt: str, schema: type[BaseModel], *, before_date: str | None = None
    ) -> BaseModel:
        if len(self.messages) == 1:
            self.messages.append({"role": "user", "content": question_prompt})
        return await self.loop.run(self.models, self.messages, schema, before_date=before_date)

    async def update(
        self,
        critique: CritiqueReview,
        schema: type[BaseModel],
        *,
        before_date: str | None = None,
    ) -> BaseModel:
        critique_text = json.dumps(critique.model_dump(), ensure_ascii=False)
        update_prompt = load_prompt("forecaster_update.txt", critique_json=critique_text)
        self.messages.append({"role": "user", "content": update_prompt})
        return await self.loop.run(self.models, self.messages, schema, before_date=before_date)
