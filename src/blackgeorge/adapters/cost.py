import math
from typing import Any, TypeGuard

import litellm
from litellm.cost_calculator import completion_cost


def _is_non_negative_number(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def model_cost_info(model: str) -> dict[str, Any] | None:
    model_cost = getattr(litellm, "model_cost", None)
    if not isinstance(model_cost, dict):
        return None
    parts = model.split("/")
    for index in range(len(parts)):
        candidate = "/".join(parts[index:])
        info = model_cost.get(candidate)
        if isinstance(info, dict):
            return info
    return None


def calculate_cost(
    response: Any,
    model: str | None = None,
    usage: dict[str, Any] | None = None,
) -> float | None:
    try:
        kwargs: dict[str, Any] = {"completion_response": response}
        if model is not None:
            kwargs["model"] = model
        cost = completion_cost(**kwargs)
        if _is_non_negative_number(cost):
            return float(cost)
    except Exception:
        pass
    if model is None or model_cost_info(model) is None or not usage:
        return None
    return usage_cost(model, usage)


def get_model_pricing(model: str) -> dict[str, float] | None:
    info = model_cost_info(model)
    return info if info is not None else None


def get_prompt_cost(model: str, tokens: int) -> float | None:
    pricing = get_model_pricing(model)
    if not pricing:
        return None
    if "input_cost_per_million" in pricing:
        return pricing["input_cost_per_million"] * tokens / 1_000_000
    if "input_cost_per_token" in pricing:
        return pricing["input_cost_per_token"] * tokens
    return None


def get_completion_cost(model: str, tokens: int) -> float | None:
    pricing = get_model_pricing(model)
    if not pricing:
        return None
    if "output_cost_per_million" in pricing:
        return pricing["output_cost_per_million"] * tokens / 1_000_000
    if "output_cost_per_token" in pricing:
        return pricing["output_cost_per_token"] * tokens
    return None


def usage_cost(model: str, usage: dict[str, Any]) -> float:
    cost = 0.0
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if _is_non_negative_number(prompt_tokens):
        cost += get_prompt_cost(model, int(prompt_tokens)) or 0.0
    if _is_non_negative_number(completion_tokens):
        cost += get_completion_cost(model, int(completion_tokens)) or 0.0
    return cost
