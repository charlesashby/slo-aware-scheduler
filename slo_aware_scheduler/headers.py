from __future__ import annotations

import json
from typing import Any

from aiohttp import web

from .models import RequestMetadata

HEADER_TTFT_SLO_MS = "x-scheduler-ttft-slo-ms"
HEADER_E2E_SLO_MS = "x-scheduler-e2e-slo-ms"


def forward_headers(request: web.Request) -> dict[str, str]:
    blocked = {"host", "content-length", "connection"}
    return {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in blocked
        and not key.lower().startswith("x-scheduler-")
    }


def header_value(headers: Any, *names: str) -> str | None:
    for name in names:
        raw = headers.get(name)
        if isinstance(raw, str) and raw.strip():
            return raw
    return None


def header_float(headers: Any, *names: str) -> float | None:
    raw = header_value(headers, *names)
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if isinstance(text, str) and text:
            parts.append(text)
    return "\n".join(parts)


def extract_prompt_text(payload: dict[str, Any]) -> str:
    prompt = payload.get("prompt")
    if isinstance(prompt, str) and prompt:
        return prompt
    if isinstance(prompt, list):
        parts = [item for item in prompt if isinstance(item, str) and item]
        if parts:
            return "\n".join(parts)
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        text = message_content_to_text(message.get("content"))
        if text:
            parts.append(text)
    return "\n".join(parts)


def estimate_prompt_tokens(text: str) -> int | None:
    """
    Heuristic to estimate the tokens based onthe number of characters ie 4 chars ~= 1 token
    """
    clean = text.strip()
    if not clean:
        return None
    return max(1, (len(clean) + 3) // 4)


def extract_request_metadata(request: web.Request, body: bytes) -> RequestMetadata:
    payload: dict[str, Any] = {}
    try:
        decoded = json.loads(body.decode("utf-8"))
        if isinstance(decoded, dict):
            payload = decoded
    except Exception:
        payload = {}

    max_tokens_value = payload.get("max_tokens")
    max_tokens = int(max_tokens_value) if isinstance(max_tokens_value, (int, float)) else None
    prompt_tokens = estimate_prompt_tokens(extract_prompt_text(payload))
    return RequestMetadata(
        task_kind=None,
        ttft_slo_ms=header_float(request.headers, HEADER_TTFT_SLO_MS),
        e2e_slo_ms=header_float(request.headers, HEADER_E2E_SLO_MS),
        prompt_tokens=prompt_tokens,
        text_prompt_tokens=prompt_tokens,
        image_prompt_tokens=0,
        expected_output_tokens=max_tokens,
        max_tokens=max_tokens,
    )


def event_has_token_text(event_text: str) -> bool:
    for raw_line in event_text.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        choices = obj.get("choices")
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            text = choice.get("text")
            if isinstance(text, str) and text:
                return True
            delta = choice.get("delta")
            if isinstance(delta, dict):
                content = delta.get("content")
                if isinstance(content, str) and content:
                    return True
            message = choice.get("message")
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str) and content:
                    return True
    return False
