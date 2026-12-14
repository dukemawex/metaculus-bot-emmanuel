from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ValidationError

from bot.agents.protocols import CompletionClient, SearchClient
from bot.llm.client import Model
from bot.models import Action

T = TypeVar("T", bound=BaseModel)
PROMPT_DIR = Path(__file__).parents[1] / "prompts"


def load_prompt(name: str, **values: str) -> str:
    prompt = (PROMPT_DIR / name).read_text(encoding="utf-8")
    for key, value in values.items():
        prompt = prompt.replace("{" + key + "}", value)
    return prompt


class ReactLoop:
    def __init__(self, llm: CompletionClient, search: SearchClient, max_search_turns: int = 5) -> None:
        self.llm, self.search, self.max_search_turns = llm, search, max_search_turns

    async def _next_action(self, models: list[Model], messages: list[ChatCompletionMessageParam]) -> Action:
        for attempt in range(2):
            content = await self.llm.fallback_complete(models, messages)
            messages.append({"role": "assistant", "content": content})
            try:
                return Action.model_validate_json(content)
            except ValidationError:
                if attempt:
                    raise
                messages.append(
                    {
                        "role": "user",
                        "content": "Invalid action JSON. Return one valid JSON object matching the required schema.",
                    }
                )
        raise RuntimeError("Could not parse an action response")

    async def _execute_search(
        self, action: Action, before_date: str | None, messages: list[ChatCompletionMessageParam]
    ) -> None:
        results = []
        for query in action.queries or []:
            results.extend(await self.search.search(query, before_date=before_date))
        messages.append(
            {"role": "user", "content": "Search results:\n" + json.dumps(results, ensure_ascii=False)[:24000]}
        )

    async def _execute_fetch(self, action: Action, messages: list[ChatCompletionMessageParam]) -> None:
        url = action.url or ""
        content = await self.search.fetch(url)
        messages.append({"role": "user", "content": f"Fetched source {url}:\n{content[:24000]}"})

    async def run(
        self,
        models: list[Model],
        messages: list[ChatCompletionMessageParam],
        output_schema: type[T],
        *,
        before_date: str | None = None,
    ) -> T:
        searches = 0
        fetches = 0
        final_required = 0
        invalid_final_retry = False
        while True:
            if (searches >= self.max_search_turns or fetches >= 5) and final_required == 0:
                messages.append({"role": "user", "content": "Tool limit reached. Return your final JSON forecast now."})
                final_required = 1
            action = await self._next_action(models, messages)
            if action.action == "final":
                try:
                    return output_schema.model_validate(action.response)
                except ValidationError as exc:
                    if invalid_final_retry:
                        raise
                    invalid_final_retry = True
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Your final response failed schema validation: {exc}. Return one corrected final JSON response.",
                        }
                    )
                    continue
            if final_required:
                self._require_final(messages, final_required)
                final_required += 1
                continue
            if action.action == "search":
                searches += 1
                await self._execute_search(action, before_date, messages)
                continue
            if action.action == "fetch":
                if fetches >= 5:
                    messages.append({"role": "user", "content": "Fetch limit reached. Return a final answer now."})
                    final_required = 1
                    continue
                fetches += 1
                await self._execute_fetch(action, messages)
                continue

    @staticmethod
    def _require_final(messages: list[ChatCompletionMessageParam], attempt: int) -> None:
        if attempt == 1:
            messages.append(
                {"role": "user", "content": "Do not use tools again. Return a valid final JSON response now."}
            )
            return
        raise RuntimeError("Model did not return a final answer after tool-use limit")
