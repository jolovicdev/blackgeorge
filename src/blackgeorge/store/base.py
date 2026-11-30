import contextlib
import sqlite3
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Self

from blackgeorge.core import Event, RunStatus
from blackgeorge.store.state import RunState


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    status: RunStatus
    input: Any
    output: str | None
    output_json: Any | None
    created_at: datetime
    updated_at: datetime
    state: RunState | None


class RunStore:
    def create_run(self, run_id: str, input_payload: Any) -> None:
        raise NotImplementedError

    def update_run(
        self,
        run_id: str,
        status: RunStatus,
        output: str | None,
        output_json: Any | None,
        state: RunState | None,
    ) -> None:
        raise NotImplementedError

    def get_run(self, run_id: str) -> RunRecord | None:
        raise NotImplementedError

    def list_runs(
        self, status: RunStatus | None = None, limit: int | None = None, offset: int = 0
    ) -> list[RunRecord]:
        raise NotImplementedError

    def add_event(self, event: Event) -> None:
        raise NotImplementedError

    def get_events(self, run_id: str) -> list[Event]:
        raise NotImplementedError

    def close(self) -> None:
        return None


class _SQLiteBase:
    def __init__(self, path: str, tables: Sequence[str], indexes: Sequence[str] = ()) -> None:
        self._path, self._lock, self._closed = path, threading.Lock(), False
        self._conn = sqlite3.connect(path, check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout = 5000")
            if path != ":memory:":
                with contextlib.suppress(sqlite3.OperationalError):
                    self._conn.execute("PRAGMA journal_mode = WAL")
        with self._lock, self._conn:
            for ddl in tables:
                self._conn.execute(ddl)
        if indexes:
            with contextlib.suppress(sqlite3.OperationalError), self._lock, self._conn:
                for ddl in indexes:
                    self._conn.execute(ddl)

    def _execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with self._lock, self._conn:
            self._conn.execute(sql, params)

    def _query(self, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def _query_one(self, sql: str, params: tuple[Any, ...] = ()) -> Any:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
