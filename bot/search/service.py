from __future__ import annotations

import asyncio
import logging

from bot.llm.limits import RequestLimiter
from bot.search.cache import SearchCache
from bot.search.nimble import NimbleFetch, NimbleSearch
from bot.search.tavily import TavilySearch

logger = logging.getLogger(__name__)


class SearchService:
    def __init__(
        self,
        cache: SearchCache,
        budget: RequestLimiter,
        *,
        tavily: TavilySearch,
        nimble: NimbleSearch,
        fetcher: NimbleFetch,
        cache_enabled: bool = True,
    ) -> None:
        self.cache, self.budget = cache, budget
        self.tavily, self.nimble, self.fetcher = tavily, nimble, fetcher
        self.cache_enabled = cache_enabled
        self.events: list[dict[str, object]] = []

    async def search(self, query: str, *, before_date: str | None = None) -> list[dict[str, str]]:
        cached = self.cache.get(query) if self.cache_enabled else None
        if cached is not None:
            filtered = self._before(cached, before_date)
            self.events.append({"query": query, "cache_hit": True, "results": filtered})
            return filtered
        results: list[dict[str, str]] = []
        provider_errors = []
        try:
            await self.budget.acquire("tavily")
            results = await asyncio.to_thread(self.tavily.search, query)
        except Exception as exc:
            logger.exception("Tavily search failed")
            provider_errors.append({"provider": "tavily", "error": str(exc)})
        if len(self._before(results, before_date)) < 2:
            try:
                await self.budget.acquire("nimble")
                results = await asyncio.to_thread(self.nimble.search, query)
            except Exception as exc:
                logger.exception("Nimble search failed")
                provider_errors.append({"provider": "nimble", "error": str(exc)})
        elif results:
            results = await self._fetch_thin_tavily_results(results)
        if self.cache_enabled:
            self.cache.put(query, results)
        filtered = self._before(results, before_date)
        self.events.append({"query": query, "results": filtered, "errors": provider_errors})
        if not filtered:
            logger.warning("Both search providers returned no eligible results for query=%r", query)
        return filtered

    async def fetch(self, url: str) -> str:
        await self.budget.acquire("nimble")
        try:
            content = await asyncio.to_thread(self.fetcher.fetch, url)
        except Exception as exc:
            self.events.append({"fetch_url": url, "error": str(exc)})
            raise
        self.events.append({"fetch_url": url, "content": content})
        return content

    async def _fetch_thin_tavily_results(self, results: list[dict[str, str]]) -> list[dict[str, str]]:
        enriched = []
        for result in results:
            enriched_result = result
            if len(enriched_result["snippet"]) < 500 and enriched_result["url"]:
                try:
                    content = await self.fetch(enriched_result["url"])
                    if content:
                        enriched_result = {
                            **enriched_result,
                            "snippet": content[:12000],
                            "source": "Tavily + Nimble fetch",
                        }
                except Exception:
                    logger.exception("Nimble page fetch failed for %s", enriched_result["url"])
            enriched.append(enriched_result)
        return enriched

    @staticmethod
    def _before(results: list[dict[str, str]], before_date: str | None) -> list[dict[str, str]]:
        if before_date is None:
            return results
        return [item for item in results if item["date"] and item["date"][:10] < before_date]
