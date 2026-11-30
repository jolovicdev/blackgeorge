from typing import Any

import litellm
from litellm.cost_calculator import completion_cost

from blackgeorge.core.usage import is_non_negative_number


def model_cost_info(model: str) -> dict[str, Any] | None:
    model_cost = getattr(litellm, "model_cost", None)
    if not isinstance(model_cost, dict):
        return None
    parts = model.split("/")
    for i in range(len(parts)):
        if isinstance(info := model_cost.get("/".join(parts[i:])), dict):
            return info
    return None


def _token_cost(pricing: dict[str, Any] | None, tokens: int, prefix: str) -> float | None:
    if not pricing:
        return None
    if f"{prefix}_cost_per_million" in pricing:
        return float(pricing[f"{prefix}_cost_per_million"]) * tokens / 1_000_000
    if f"{prefix}_cost_per_token" in pricing:
        return float(pricing[f"{prefix}_cost_per_token"]) * tokens
    return None


def get_model_pricing(model: str) -> dict[str, float] | None:
    return model_cost_info(model)


def get_prompt_cost(model: str, tokens: int) -> float | None:
    return _token_cost(model_cost_info(model), tokens, "input")


def get_completion_cost(model: str, tokens: int) -> float | None:
    return _token_cost(model_cost_info(model), tokens, "output")


def usage_cost(model: str, usage: dict[str, Any]) -> float:
    pricing = model_cost_info(model)
    cost = 0.0
    if is_non_negative_number(prompt := usage.get("prompt_tokens")):
        cost += _token_cost(pricing, int(prompt), "input") or 0.0
    if is_non_negative_number(completion := usage.get("completion_tokens")):
        cost += _token_cost(pricing, int(completion), "output") or 0.0
    return cost


def calculate_cost(
    response: Any, model: str | None = None, usage: dict[str, Any] | None = None
) -> float | None:
    try:
        kwargs: dict[str, Any] = {"completion_response": response}
        if model is not None:
            kwargs["model"] = model
        if is_non_negative_number(cost := completion_cost(**kwargs)):
            return float(cost)
    except Exception:
        pass
    if model is None or model_cost_info(model) is None or not usage:
        return None
    return usage_cost(model, usage)
