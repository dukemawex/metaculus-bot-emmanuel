from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path


class SearchCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        with sqlite3.connect(path) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS search_cache(query TEXT, day TEXT, value TEXT, PRIMARY KEY(query, day))"
            )

    def get(self, query: str) -> list[dict[str, str]] | None:
        today = datetime.now(UTC).date().isoformat()
        with sqlite3.connect(self.path) as db:
            row = db.execute("SELECT value FROM search_cache WHERE query=? AND day=?", (query, today)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, query: str, results: list[dict[str, str]]) -> None:
        if not results:
            return
        today = datetime.now(UTC).date().isoformat()
        with sqlite3.connect(self.path) as db:
            db.execute(
                "INSERT OR REPLACE INTO search_cache(query, day, value) VALUES (?, ?, ?)",
                (query, today, json.dumps(results)),
            )
