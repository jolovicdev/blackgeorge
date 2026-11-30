import json
from typing import Any

from blackgeorge.memory.base import MemoryScope, MemoryStore
from blackgeorge.store.base import _SQLiteBase
from blackgeorge.utils import to_json_value, utc_now

_TABLES = (
    "CREATE TABLE IF NOT EXISTS memories ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, scope TEXT NOT NULL, key TEXT NOT NULL, "
    "value TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, UNIQUE(scope, key))",
)


class SQLiteMemoryStore(_SQLiteBase, MemoryStore):
    def __init__(self, path: str) -> None:
        super().__init__(path, _TABLES)

    def write(self, key: str, value: Any, scope: MemoryScope) -> None:
        now = utc_now().isoformat()
        payload = json.dumps(to_json_value(value), ensure_ascii=True, default=str)
        self._execute(
            "INSERT INTO memories (scope, key, value, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT(scope, key) "
            "DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            (scope, key, payload, now, now),
        )

    def read(self, key: str, scope: MemoryScope) -> Any | None:
        row = self._query_one(
            "SELECT value FROM memories WHERE scope = ? AND key = ?", (scope, key)
        )
        return json.loads(row[0]) if row else None

    def search(self, query: str, scope: MemoryScope) -> list[tuple[str, Any]]:
        rows = self._query("SELECT key, value FROM memories WHERE scope = ?", (scope,))
        return [
            (k, val)
            for k, raw in rows
            for val in (json.loads(raw),)
            if query in k or query in str(val)
        ]

    def reset(self, scope: MemoryScope) -> None:
        self._execute("DELETE FROM memories WHERE scope = ?", (scope,))
