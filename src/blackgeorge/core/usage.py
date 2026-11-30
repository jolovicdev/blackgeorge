import math
from typing import Any

from blackgeorge.core.report import Report

USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")
TOTAL_KEYS = ("cost_usd", *USAGE_KEYS)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def add_token_usage(target: dict[str, Any], usage: dict[str, Any]) -> None:
    for key in USAGE_KEYS:
        value = usage.get(key)
        if _is_number(value):
            target[key] = target.get(key, 0) + value
    if "total_tokens" not in usage:
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        if _is_number(prompt) and _is_number(completion):
            target["total_tokens"] = target.get("total_tokens", 0) + prompt + completion


def record_turn(
    metrics: dict[str, Any],
    totals: dict[str, Any],
    usage: dict[str, Any],
    cost_usd: float,
) -> None:
    safe_cost = cost_usd if _is_number(cost_usd) else 0.0
    metrics["cost_usd"] = metrics.get("cost_usd", 0.0) + safe_cost
    totals["cost_usd"] = totals.get("cost_usd", 0.0) + safe_cost
    add_token_usage(metrics.setdefault("usage", {}), usage)
    add_token_usage(totals, usage)


def totals_from_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    totals: dict[str, Any] = {}
    cost = metrics.get("cost_usd")
    if _is_number(cost):
        totals["cost_usd"] = cost
    usage = metrics.get("usage")
    if isinstance(usage, dict):
        add_token_usage(totals, usage)
    return totals


def restore_totals(totals: dict[str, Any], stored: Any) -> None:
    if totals or not isinstance(stored, dict):
        return
    for key in TOTAL_KEYS:
        value = stored.get(key)
        if _is_number(value):
            totals[key] = value


def run_metrics(totals: dict[str, Any]) -> dict[str, Any]:
    metrics: dict[str, Any] = {"cost_usd": totals.get("cost_usd", 0.0)}
    usage = {key: totals[key] for key in USAGE_KEYS if key in totals}
    if usage:
        metrics["usage"] = usage
    return metrics


def with_run_metrics(report: Report, totals: dict[str, Any]) -> Report:
    return report.model_copy(update={"metrics": {**report.metrics, **run_metrics(totals)}})
