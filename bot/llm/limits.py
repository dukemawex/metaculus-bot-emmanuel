from __future__ import annotations

import asyncio
import sqlite3
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol


class RequestLimiter(Protocol):
    async def acquire(self, provider: str) -> None: ...


class ProviderBudgets:
    def __init__(self, budgets: Mapping[str, RequestLimiter]) -> None:
        self.budgets = budgets

    async def acquire(self, provider: str) -> None:
        try:
            budget = self.budgets[provider]
        except KeyError as exc:
            raise ValueError(f"No request budget configured for {provider}") from exc
        await budget.acquire(provider)


class RequestBudget:
    def __init__(self, path: Path, daily_limit: int, rate: float) -> None:
        self.path = path
        self.daily_limit = daily_limit
        self.interval = 1 / max(rate, 0.001)
        self._lock = asyncio.Lock()
        self._next_request: dict[str, float] = {}
        with sqlite3.connect(path) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS request_counts(provider TEXT, day TEXT, count INTEGER, PRIMARY KEY(provider, day))"
            )

    async def acquire(self, provider: str) -> None:
        async with self._lock:
            now = time.monotonic()
            next_time = self._next_request.get(provider, now)
            self._next_request[provider] = max(now, next_time) + self.interval
            delay = max(0.0, next_time - now)
        if delay:
            await asyncio.sleep(delay)
        async with self._lock:
            today = datetime.now(UTC).date().isoformat()
            with sqlite3.connect(self.path, timeout=10) as db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute(
                    "SELECT count FROM request_counts WHERE provider=? AND day=?", (provider, today)
                ).fetchone()
                count = row[0] if row else 0
                if count >= self.daily_limit:
                    raise RuntimeError(f"Daily request cap reached for provider {provider}: {count}/{self.daily_limit}")
                db.execute(
                    "INSERT INTO request_counts(provider, day, count) VALUES (?, ?, 1) "
                    "ON CONFLICT(provider, day) DO UPDATE SET count=count+1",
                    (provider, today),
                )
