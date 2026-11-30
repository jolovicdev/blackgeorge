import contextlib
import json
import sqlite3
import threading
from datetime import datetime
from typing import Any

from blackgeorge.core.message import Message
from blackgeorge.store.session_store import SessionRecord, SessionStore
from blackgeorge.utils import new_id, utc_now


def _serialize_message(message: Message) -> str:
    return message.model_dump_json()


def _deserialize_message(payload: str) -> Message:
    return Message.model_validate(json.loads(payload))


def _row_to_session(row: tuple[str, str, str, str, str]) -> SessionRecord:
    return SessionRecord(
        session_id=row[0],
        worker_name=row[1],
        metadata=json.loads(row[2]),
        created_at=datetime.fromisoformat(row[3]),
        updated_at=datetime.fromisoformat(row[4]),
    )


def _insert_messages(
    conn: sqlite3.Connection, session_id: str, messages: list[Message], now: str
) -> None:
    if not messages:
        return
    conn.executemany(
        """
        INSERT INTO session_messages (id, session_id, message_json, timestamp)
        VALUES (?, ?, ?, ?)
        """,
        [
            (
                f"{session_id}_{index}_{new_id()}",
                session_id,
                _serialize_message(message),
                now,
            )
            for index, message in enumerate(messages)
        ],
    )


class SQLiteSessionStore(SessionStore):
    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._closed = False
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout = 5000")
            if self._db_path != ":memory:":
                with contextlib.suppress(sqlite3.OperationalError):
                    self._conn.execute("PRAGMA journal_mode = WAL")
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    worker_name TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    message_json TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                )
                """
            )
        with contextlib.suppress(sqlite3.OperationalError), self._lock, self._conn:
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_worker ON sessions(worker_name)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_session_messages_session "
                "ON session_messages(session_id)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_session_messages_timestamp "
                "ON session_messages(timestamp)"
            )

    def create_session(
        self,
        session_id: str,
        worker_name: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now().isoformat()
        metadata_json = json.dumps(metadata or {}, ensure_ascii=True)
        try:
            with self._lock, self._conn:
                self._conn.execute(
                    """
                    INSERT INTO sessions (id, worker_name, metadata, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (session_id, worker_name, metadata_json, now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Session '{session_id}' already exists") from exc

    def update_session(
        self,
        session_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now().isoformat()
        with self._lock, self._conn:
            if metadata is not None:
                self._conn.execute(
                    """
                    UPDATE sessions
                    SET metadata = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (json.dumps(metadata, ensure_ascii=True), now, session_id),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE sessions
                    SET updated_at = ?
                    WHERE id = ?
                    """,
                    (now, session_id),
                )

    def get_session(self, session_id: str) -> SessionRecord | None:
        with self._lock:
            cursor = self._conn.execute(
                """
                SELECT id, worker_name, metadata, created_at, updated_at
                FROM sessions WHERE id = ?
                """,
                (session_id,),
            )
            row = cursor.fetchone()
        if not row:
            return None
        return _row_to_session(row)

    def list_sessions(
        self,
        worker_name: str | None = None,
        limit: int | None = None,
    ) -> list[SessionRecord]:
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        row_limit = -1 if limit is None else limit
        with self._lock:
            if worker_name is not None:
                cursor = self._conn.execute(
                    """
                    SELECT id, worker_name, metadata, created_at, updated_at
                    FROM sessions
                    WHERE worker_name = ?
                    ORDER BY updated_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (worker_name, row_limit),
                )
            else:
                cursor = self._conn.execute(
                    """
                    SELECT id, worker_name, metadata, created_at, updated_at
                    FROM sessions
                    ORDER BY updated_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (row_limit,),
                )
            rows = cursor.fetchall()
        return [_row_to_session(row) for row in rows]

    def delete_session(self, session_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM session_messages WHERE session_id = ?", (session_id,))
            self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    def add_messages(self, session_id: str, messages: list[Message]) -> None:
        now = utc_now().isoformat()
        with self._lock, self._conn:
            _insert_messages(self._conn, session_id, messages, now)

    def replace_messages(self, session_id: str, messages: list[Message]) -> None:
        now = utc_now().isoformat()
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM session_messages WHERE session_id = ?", (session_id,))
            _insert_messages(self._conn, session_id, messages, now)

    def get_messages(self, session_id: str) -> list[Message]:
        with self._lock:
            cursor = self._conn.execute(
                """
                SELECT message_json FROM session_messages
                WHERE session_id = ?
                ORDER BY timestamp ASC, rowid ASC
                """,
                (session_id,),
            )
            rows = cursor.fetchall()
        return [_deserialize_message(row[0]) for row in rows]

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> "SQLiteSessionStore":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()
