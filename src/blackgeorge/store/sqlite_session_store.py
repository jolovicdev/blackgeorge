import json
import sqlite3
from datetime import datetime
from typing import Any

from blackgeorge.core.message import Message
from blackgeorge.store.base import _SQLiteBase
from blackgeorge.store.session_store import SessionRecord, SessionStore
from blackgeorge.utils import new_id, utc_now

_COLS = "id, worker_name, metadata, created_at, updated_at"
_TABLES = (
    "CREATE TABLE IF NOT EXISTS sessions ("
    "id TEXT PRIMARY KEY, worker_name TEXT NOT NULL, metadata TEXT NOT NULL, "
    "created_at TEXT NOT NULL, updated_at TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS session_messages ("
    "id TEXT PRIMARY KEY, session_id TEXT NOT NULL, message_json TEXT NOT NULL, "
    "timestamp TEXT NOT NULL, FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE)",
)
_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_sessions_worker ON sessions(worker_name)",
    "CREATE INDEX IF NOT EXISTS idx_session_messages_session ON session_messages(session_id)",
    "CREATE INDEX IF NOT EXISTS idx_session_messages_timestamp ON session_messages(timestamp)",
)


def _row_to_session(row: tuple[Any, ...]) -> SessionRecord:
    return SessionRecord(
        session_id=row[0],
        worker_name=row[1],
        metadata=json.loads(row[2]),
        created_at=datetime.fromisoformat(row[3]),
        updated_at=datetime.fromisoformat(row[4]),
    )


class SQLiteSessionStore(_SQLiteBase, SessionStore):
    def __init__(self, db_path: str) -> None:
        super().__init__(db_path, _TABLES, _INDEXES)

    def _insert_messages(self, session_id: str, messages: list[Message], now: str) -> None:
        if messages:
            self._conn.executemany(
                "INSERT INTO session_messages (id, session_id, message_json, timestamp) "
                "VALUES (?, ?, ?, ?)",
                [
                    (f"{session_id}_{i}_{new_id()}", session_id, m.model_dump_json(), now)
                    for i, m in enumerate(messages)
                ],
            )

    def create_session(
        self, session_id: str, worker_name: str, metadata: dict[str, Any] | None = None
    ) -> None:
        now = utc_now().isoformat()
        try:
            self._execute(
                f"INSERT INTO sessions ({_COLS}) VALUES (?, ?, ?, ?, ?)",
                (session_id, worker_name, json.dumps(metadata or {}, ensure_ascii=True), now, now),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Session '{session_id}' already exists") from exc

    def update_session(self, session_id: str, metadata: dict[str, Any] | None = None) -> None:
        now = utc_now().isoformat()
        if metadata is not None:
            self._execute(
                "UPDATE sessions SET metadata = ?, updated_at = ? WHERE id = ?",
                (json.dumps(metadata, ensure_ascii=True), now, session_id),
            )
        else:
            self._execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))

    def get_session(self, session_id: str) -> SessionRecord | None:
        row = self._query_one(f"SELECT {_COLS} FROM sessions WHERE id = ?", (session_id,))
        return _row_to_session(row) if row else None

    def list_sessions(
        self, worker_name: str | None = None, limit: int | None = None
    ) -> list[SessionRecord]:
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        where = "WHERE worker_name = ? " if worker_name is not None else ""
        row_limit = -1 if limit is None else limit
        params: tuple[Any, ...] = (
            (worker_name, row_limit) if worker_name is not None else (row_limit,)
        )
        rows = self._query(
            f"SELECT {_COLS} FROM sessions {where}ORDER BY updated_at DESC, rowid DESC LIMIT ?",
            params,
        )
        return [_row_to_session(row) for row in rows]

    def delete_session(self, session_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM session_messages WHERE session_id = ?", (session_id,))
            self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    def add_messages(self, session_id: str, messages: list[Message]) -> None:
        with self._lock, self._conn:
            self._insert_messages(session_id, messages, utc_now().isoformat())

    def replace_messages(self, session_id: str, messages: list[Message]) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM session_messages WHERE session_id = ?", (session_id,))
            self._insert_messages(session_id, messages, utc_now().isoformat())

    def get_messages(self, session_id: str) -> list[Message]:
        rows = self._query(
            "SELECT message_json FROM session_messages WHERE session_id = ? "
            "ORDER BY timestamp ASC, rowid ASC",
            (session_id,),
        )
        return [Message.model_validate_json(row[0]) for row in rows]
