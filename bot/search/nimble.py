from __future__ import annotations

import ipaddress
import os
from typing import Any
from urllib.parse import urlsplit

import requests

NIMBLE_BASE = "https://api.nimbleway.com/v2"


class NimbleSearch:
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.environ["NIMBLE_API_KEY"]

    def search(self, query: str) -> list[dict[str, str]]:
        response = requests.post(
            f"{NIMBLE_BASE}/search",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={"query": query[:1500], "search_depth": "standard", "max_results": 5, "full_content": False},
            timeout=30,
        )
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        return [
            {
                "title": str(item.get("title", "")),
                "url": str(item.get("url", "")),
                "date": str(item.get("metadata", {}).get("published_date", "")),
                "snippet": str(item.get("content") or item.get("description") or "")[:4000],
                "source": "Nimble",
            }
            for item in payload.get("results", [])
        ]


class NimbleFetch:
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.environ["NIMBLE_API_KEY"]

    def fetch(self, url: str) -> str:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Nimble fetch requires a public HTTP(S) URL without embedded credentials")
        host = parsed.hostname.lower()
        if host in {"localhost", "localhost.localdomain"} or host.endswith((".localhost", ".local", ".internal")):
            raise ValueError("Nimble fetch refuses local or internal hostnames")
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            address = None
        if address is not None and not address.is_global:
            raise ValueError("Nimble fetch refuses non-public IP addresses")
        response = requests.post(
            f"{NIMBLE_BASE}/extract",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={"url": url, "formats": ["markdown"]},
            timeout=45,
        )
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        data = payload.get("data", {})
        if isinstance(data, dict):
            return str(data.get("markdown") or data.get("content") or data.get("text") or "")[:12000]
        return str(data)[:12000]
