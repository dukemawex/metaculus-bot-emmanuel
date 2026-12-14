from __future__ import annotations

import os
from typing import Any

from tavily import TavilyClient


class TavilySearch:
    def __init__(self, api_key: str | None = None) -> None:
        self.client = TavilyClient(api_key=api_key or os.environ["TAVILY_API_KEY"])

    def search(self, query: str) -> list[dict[str, str]]:
        response: dict[str, Any] = self.client.search(
            query=query,
            search_depth="advanced",
            max_results=5,
            include_raw_content=True,
        )
        return [
            {
                "title": str(item.get("title", "")),
                "url": str(item.get("url", "")),
                "date": str(item.get("published_date", "")),
                "snippet": str(item.get("raw_content") or item.get("content") or "")[:4000],
                "source": "Tavily",
            }
            for item in response.get("results", [])
        ]
