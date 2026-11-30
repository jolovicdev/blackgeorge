import threading
from typing import Any

from blackgeorge.core.event import Event
from blackgeorge.core.types import RunStatus
from blackgeorge.store.base import RunRecord, RunStore
from blackgeorge.store.state import RunState
from blackgeorge.utils import utc_now


class InMemoryRunStore(RunStore):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: dict[str, RunRecord] = {}
        self._events: dict[str, list[Event]] = {}

    def create_run(self, run_id: str, input_payload: Any) -> None:
        with self._lock:
            if run_id in self._runs:
                raise ValueError(f"Run '{run_id}' already exists")
            now = utc_now()
            self._runs[run_id] = RunRecord(
                run_id=run_id,
                status="running",
                input=input_payload,
                output=None,
                output_json=None,
                created_at=now,
                updated_at=now,
                state=None,
            )
            self._events[run_id] = []

    def update_run(
        self,
        run_id: str,
        status: RunStatus,
        output: str | None,
        output_json: Any,
        state: RunState | None,
    ) -> None:
        with self._lock:
            record = self._runs.get(run_id)
            now = utc_now()
            if record is None:
                self._runs[run_id] = RunRecord(
                    run_id=run_id,
                    status=status,
                    input=None,
                    output=output,
                    output_json=output_json,
                    created_at=now,
                    updated_at=now,
                    state=state,
                )
                return
            self._runs[run_id] = RunRecord(
                run_id=record.run_id,
                status=status,
                input=record.input,
                output=output,
                output_json=output_json,
                created_at=record.created_at,
                updated_at=now,
                state=state,
            )

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._lock:
            return self._runs.get(run_id)

    def list_runs(
        self,
        status: RunStatus | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[RunRecord]:
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        with self._lock:
            records = [
                record
                for record in self._runs.values()
                if status is None or record.status == status
            ]
        records.sort(key=lambda record: record.created_at, reverse=True)
        records = records[offset:]
        if limit is not None:
            records = records[:limit]
        return records

    def add_event(self, event: Event) -> None:
        with self._lock:
            self._events.setdefault(event.run_id, []).append(event)

    def get_events(self, run_id: str) -> list[Event]:
        with self._lock:
            return list(self._events.get(run_id, []))
