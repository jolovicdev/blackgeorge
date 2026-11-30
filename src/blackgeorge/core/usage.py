import math
from typing import Any, TypeGuard

from blackgeorge.core.report import Report

USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")
TOTAL_KEYS = ("cost_usd", *USAGE_KEYS)


def is_non_negative_number(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def add_token_usage(target: dict[str, Any], usage: dict[str, Any]) -> None:
    for key in USAGE_KEYS:
        if is_non_negative_number(value := usage.get(key)):
            target[key] = target.get(key, 0) + value
    if "total_tokens" not in usage:
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if is_non_negative_number(prompt) and is_non_negative_number(completion):
            target["total_tokens"] = target.get("total_tokens", 0) + prompt + completion


def record_turn(
    metrics: dict[str, Any], totals: dict[str, Any], usage: dict[str, Any], cost_usd: float
) -> None:
    safe_cost = cost_usd if is_non_negative_number(cost_usd) else 0.0
    metrics["cost_usd"] = metrics.get("cost_usd", 0.0) + safe_cost
    totals["cost_usd"] = totals.get("cost_usd", 0.0) + safe_cost
    add_token_usage(metrics.setdefault("usage", {}), usage)
    add_token_usage(totals, usage)


def totals_from_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    totals: dict[str, Any] = {}
    if is_non_negative_number(cost := metrics.get("cost_usd")):
        totals["cost_usd"] = cost
    if isinstance(usage := metrics.get("usage"), dict):
        add_token_usage(totals, usage)
    return totals


def restore_totals(totals: dict[str, Any], stored: Any) -> None:
    if totals or not isinstance(stored, dict):
        return
    totals.update({k: v for k in TOTAL_KEYS if is_non_negative_number(v := stored.get(k))})


def run_metrics(totals: dict[str, Any]) -> dict[str, Any]:
    metrics: dict[str, Any] = {"cost_usd": totals.get("cost_usd", 0.0)}
    if usage := {k: totals[k] for k in USAGE_KEYS if k in totals}:
        metrics["usage"] = usage
    return metrics


def with_run_metrics(report: Report, totals: dict[str, Any]) -> Report:
    return report.model_copy(update={"metrics": {**report.metrics, **run_metrics(totals)}})
