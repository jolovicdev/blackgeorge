import argparse
import json
import os
import sys
from typing import Any

from blackgeorge.store.base import RunRecord
from blackgeorge.store.sqlite import SQLiteRunStore
from blackgeorge.store.sqlite_session_store import SQLiteSessionStore
from blackgeorge.utils import to_json_value

DEFAULT_DB = os.path.join(".blackgeorge", "blackgeorge.db")


def _error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


def _run_payload(record: RunRecord) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "run_id": record.run_id,
        "status": record.status,
        "input": record.input,
        "output": record.output,
        "output_json": record.output_json,
        "created_at": record.created_at.isoformat(),
        "updated_at": record.updated_at.isoformat(),
    }
    if record.state is not None and record.state.metrics:
        payload["metrics"] = to_json_value(record.state.metrics)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="blackgeorge", description="Inspect blackgeorge runs and sessions."
    )
    parser.add_argument(
        "--db",
        default=DEFAULT_DB,
        help="path to the SQLite database (default: .blackgeorge/blackgeorge.db)",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    runs_sub = commands.add_parser("runs", help="list and inspect runs").add_subparsers(
        dest="runs_command", required=True
    )
    runs_list = runs_sub.add_parser("list", help="list runs, newest first")
    runs_list.add_argument(
        "--status", choices=["completed", "paused", "failed", "running"], default=None
    )
    runs_list.add_argument("--limit", type=int, default=None)
    runs_sub.add_parser("show", help="show one run as JSON").add_argument("run_id")

    sessions_list = (
        commands.add_parser("sessions", help="list sessions")
        .add_subparsers(dest="sessions_command", required=True)
        .add_parser("list", help="list sessions, recently updated first")
    )
    sessions_list.add_argument("--worker", default=None)
    sessions_list.add_argument("--limit", type=int, default=None)

    args = parser.parse_args(argv)
    if getattr(args, "limit", None) is not None and args.limit < 0:
        return _error("--limit must be non-negative")
    if not os.path.exists(args.db):
        return _error(f"no database at {args.db}")

    if args.command == "runs":
        with SQLiteRunStore(args.db) as store:
            if args.runs_command == "list":
                for run in store.list_runs(status=args.status, limit=args.limit):
                    print(f"{run.run_id}  {run.status}  {run.updated_at.isoformat()}")
                return 0
            record = store.get_run(args.run_id)
            if record is None:
                return _error(f"run not found: {args.run_id}")
            print(json.dumps(_run_payload(record), indent=2, default=str))
            return 0

    with SQLiteSessionStore(args.db) as session_store:
        for session in session_store.list_sessions(worker_name=args.worker, limit=args.limit):
            print(f"{session.session_id}  {session.worker_name}  {session.updated_at.isoformat()}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
