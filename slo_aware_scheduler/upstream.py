from __future__ import annotations

from time import monotonic
from typing import Any

from aiohttp import web

from .headers import event_has_token_text


def backend_url(base_url: str, path_qs: str) -> str:
    return f"{base_url.rstrip('/')}{path_qs}"


def copy_upstream_headers(upstream_headers: Any, response_headers: Any) -> None:
    for key, value in upstream_headers.items():
        if key.lower() in {"transfer-encoding", "content-length", "connection"}:
            continue
        response_headers[key] = value


def detect_first_token_time(
    *,
    sse_buffer: bytearray,
    chunk: bytes,
    now: float,
    first_token_at: float | None,
) -> float | None:
    sse_buffer.extend(chunk)
    if first_token_at is not None:
        return first_token_at
    while True:
        separator = sse_buffer.find(b"\n\n")
        if separator < 0:
            return None
        event = bytes(sse_buffer[:separator])
        del sse_buffer[: separator + 2]
        if event_has_token_text(event.decode("utf-8", errors="ignore")):
            return now


async def relay_stream(upstream: Any, response: web.StreamResponse) -> tuple[float | None, list[float]]:
    first_token_at: float | None = None
    previous_chunk_at: float | None = None
    itl_ms_values: list[float] = []
    sse_buffer = bytearray()
    async for chunk in upstream.content.iter_chunked(16 * 1024):
        now = monotonic()
        first_token_at = detect_first_token_time(
            sse_buffer=sse_buffer,
            chunk=chunk,
            now=now,
            first_token_at=first_token_at,
        )
        if previous_chunk_at is not None:
            itl_ms_values.append((now - previous_chunk_at) * 1000.0)
        previous_chunk_at = now
        await response.write(chunk)
    await response.write_eof()
    return first_token_at, itl_ms_values
