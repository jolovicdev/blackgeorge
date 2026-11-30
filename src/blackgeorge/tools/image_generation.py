import json
from collections.abc import Mapping, Sequence
from typing import cast

import litellm

from blackgeorge.tools.base import ToolResult, tool

_DEFAULT_MODEL = "openrouter/google/gemini-3-pro-image-preview"


def _val(obj: object, key: str) -> object | None:
    if isinstance(obj, Mapping):
        return cast(Mapping[str, object], obj).get(key)
    return getattr(obj, key, None)


def _seq(obj: object) -> Sequence[object] | None:
    if isinstance(obj, Sequence) and not isinstance(obj, str | bytes) and len(obj) > 0:
        return obj
    return None


def _extract_url(obj: object) -> str | None:
    img_url = _val(obj, "image_url")
    for cand in (img_url, _val(img_url, "url") if img_url is not None else None, _val(obj, "url")):
        if isinstance(cand, str) and cand:
            return cand
    return None


def _extract_image_generation(response: object) -> dict[str, str]:
    if not (data := _seq(_val(response, "data"))):
        return {}
    return {
        k: v
        for k in ("url", "b64_json", "revised_prompt")
        if isinstance(v := _val(data[0], k), str) and v
    }


def _extract_chat_image(response: object) -> dict[str, str]:
    if not (choices := _seq(_val(response, "choices"))):
        return {}
    msg = _val(choices[0], "message")
    if (images := _seq(_val(msg, "images"))) and (url := _extract_url(images[0])):
        return {"url": url}
    content = _val(msg, "content")
    if isinstance(content, str) and content.startswith("data:image/"):
        return {"url": content}
    if blocks := _seq(content):
        for block in blocks:
            if url := _extract_url(block):
                return {"url": url}
    return {}


def _tool_result(payload: dict[str, str]) -> ToolResult:
    compact = dict(payload)
    if compact.get("url", "").startswith("data:image/"):
        compact["url"] = "[data-url omitted]"
    if compact.get("b64_json"):
        compact["b64_json"] = "[b64_json omitted]"
    return ToolResult(content=json.dumps(compact, ensure_ascii=True, default=str), data=payload)


def _finalize(result: dict[str, str], err: Exception | None) -> ToolResult:
    if result:
        return _tool_result(result)
    if err is not None:
        raise err
    return _tool_result({})


def _chat_kwargs(prompt: str, model: str) -> dict[str, object]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "modalities": ["image", "text"],
    }


@tool(description="Generate an image from a text prompt using an AI model")
def generate_image(
    prompt: str, model: str = _DEFAULT_MODEL, size: str = "1024x1024", quality: str = "standard"
) -> ToolResult:
    err: Exception | None = None
    try:
        if result := _extract_image_generation(
            litellm.image_generation(prompt=prompt, model=model, size=size, quality=quality)
        ):
            return _tool_result(result)
    except Exception as exc:
        err = exc
    return _finalize(_extract_chat_image(litellm.completion(**_chat_kwargs(prompt, model))), err)


@tool(description="Generate an image asynchronously from a text prompt")
async def agenerate_image(
    prompt: str, model: str = _DEFAULT_MODEL, size: str = "1024x1024", quality: str = "standard"
) -> ToolResult:
    err: Exception | None = None
    try:
        if result := _extract_image_generation(
            await litellm.aimage_generation(prompt=prompt, model=model, size=size, quality=quality)
        ):
            return _tool_result(result)
    except Exception as exc:
        err = exc
    return _finalize(
        _extract_chat_image(await litellm.acompletion(**_chat_kwargs(prompt, model))), err
    )
