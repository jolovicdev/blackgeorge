import threading
from dataclasses import replace
from typing import Any

from blackgeorge.core.message import Message
from blackgeorge.store.session_store import SessionRecord, SessionStore
from blackgeorge.utils import utc_now


class InMemorySessionStore(SessionStore):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionRecord] = {}
        self._messages: dict[str, list[Message]] = {}

    def create_session(
        self, session_id: str, worker_name: str, metadata: dict[str, Any] | None = None
    ) -> None:
        with self._lock:
            if session_id in self._sessions:
                raise ValueError(f"Session '{session_id}' already exists")
            now = utc_now()
            self._sessions[session_id] = SessionRecord(
                session_id, worker_name, now, now, metadata or {}
            )
            self._messages[session_id] = []

    def update_session(self, session_id: str, metadata: dict[str, Any] | None = None) -> None:
        with self._lock:
            if (record := self._sessions.get(session_id)) is None:
                return
            self._sessions[session_id] = replace(
                record,
                metadata=metadata if metadata is not None else record.metadata,
                updated_at=utc_now(),
            )

    def get_session(self, session_id: str) -> SessionRecord | None:
        with self._lock:
            return self._sessions.get(session_id)

    def list_sessions(
        self, worker_name: str | None = None, limit: int | None = None
    ) -> list[SessionRecord]:
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        with self._lock:
            sessions = [
                s
                for s in reversed(self._sessions.values())
                if worker_name is None or s.worker_name == worker_name
            ]
        sessions.sort(key=lambda s: s.updated_at, reverse=True)
        return sessions[:limit] if limit is not None else sessions

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            self._messages.pop(session_id, None)

    def add_messages(self, session_id: str, messages: list[Message]) -> None:
        with self._lock:
            self._messages.setdefault(session_id, []).extend(messages)

    def replace_messages(self, session_id: str, messages: list[Message]) -> None:
        with self._lock:
            self._messages[session_id] = list(messages)

    def get_messages(self, session_id: str) -> list[Message]:
        with self._lock:
            return list(self._messages.get(session_id, ()))
