import json
import sqlite3
from datetime import datetime
from typing import Any

from blackgeorge.core.event import Event
from blackgeorge.core.types import RunStatus
from blackgeorge.store.base import RunRecord, RunStore, _SQLiteBase
from blackgeorge.store.state import RunState
from blackgeorge.utils import to_json_value, utc_now

_COLS = "id, status, input, output, output_json, state_json, created_at, updated_at"
_TABLES = (
    "CREATE TABLE IF NOT EXISTS runs ("
    "id TEXT PRIMARY KEY, status TEXT NOT NULL, input TEXT, output TEXT, "
    "output_json TEXT, state_json TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS events ("
    "id TEXT PRIMARY KEY, run_id TEXT NOT NULL, type TEXT NOT NULL, "
    "payload TEXT NOT NULL, timestamp TEXT NOT NULL)",
)
_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_events_run_id ON events(run_id)",
    "CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp)",
    "CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status)",
    "CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at)",
)


def _dump(value: Any) -> str:
    return json.dumps(to_json_value(value), ensure_ascii=True)


def _row_to_record(row: tuple[Any, ...]) -> RunRecord:
    return RunRecord(
        run_id=row[0],
        status=row[1],
        input=json.loads(row[2]) if row[2] else None,
        output=row[3],
        output_json=json.loads(row[4]) if row[4] else None,
        created_at=datetime.fromisoformat(row[6]),
        updated_at=datetime.fromisoformat(row[7]),
        state=RunState.model_validate_json(row[5]) if row[5] is not None else None,
    )


class SQLiteRunStore(_SQLiteBase, RunStore):
    def __init__(self, path: str) -> None:
        super().__init__(path, _TABLES, _INDEXES)

    def create_run(self, run_id: str, input_payload: Any) -> None:
        now = utc_now().isoformat()
        try:
            self._execute(
                f"INSERT INTO runs ({_COLS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (run_id, "running", _dump(input_payload), None, None, None, now, now),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Run '{run_id}' already exists") from exc

    def update_run(
        self,
        run_id: str,
        status: RunStatus,
        output: str | None,
        output_json: Any | None,
        state: RunState | None,
    ) -> None:
        self._execute(
            "UPDATE runs SET status=?, output=?, output_json=?, state_json=?, updated_at=? "
            "WHERE id=?",
            (
                status,
                output,
                _dump(output_json) if output_json is not None else None,
                _dump(state) if state is not None else None,
                utc_now().isoformat(),
                run_id,
            ),
        )

    def get_run(self, run_id: str) -> RunRecord | None:
        row = self._query_one(f"SELECT {_COLS} FROM runs WHERE id = ?", (run_id,))
        return _row_to_record(row) if row else None

    def list_runs(
        self, status: RunStatus | None = None, limit: int | None = None, offset: int = 0
    ) -> list[RunRecord]:
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        where = "WHERE status = ? " if status is not None else ""
        params: tuple[Any, ...] = (
            (status, -1 if limit is None else limit, offset)
            if status is not None
            else (-1 if limit is None else limit, offset)
        )
        rows = self._query(
            f"SELECT {_COLS} FROM runs {where}"
            "ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
            params,
        )
        return [_row_to_record(row) for row in rows]

    def add_event(self, event: Event) -> None:
        self._execute(
            "INSERT INTO events (id, run_id, type, payload, timestamp) VALUES (?, ?, ?, ?, ?)",
            (event.event_id, event.run_id, event.type, _dump(event), event.timestamp.isoformat()),
        )

    def get_events(self, run_id: str) -> list[Event]:
        rows = self._query(
            "SELECT payload FROM events WHERE run_id = ? ORDER BY timestamp ASC, rowid ASC",
            (run_id,),
        )
        return [Event.model_validate_json(row[0]) for row in rows]
