from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .state import SchedulerState


def nested_percentiles(
    percentile_fn: Callable[[list[float], float], float | None],
    values: list[float],
) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "p50_ms": percentile_fn(values, 0.50),
        "p95_ms": percentile_fn(values, 0.95),
    }


async def compact_request_stats_summary(
    state: SchedulerState,
) -> dict[str, dict[str, float | int | None] | float]:
    async with state.lock:
        request_metrics = state.request_metrics
        ttft_values = list(request_metrics.ttft_ms)
        e2e_values = list(request_metrics.e2e_ms)
        tpot_values = list(request_metrics.tpot_ms)
        dispatched_total = int(request_metrics.dispatched_total)
        uptime_s = max(0.0, state.now() - request_metrics.router_started_at)
    percentile = state.estimator.percentile
    req_per_s = float(dispatched_total) / uptime_s if uptime_s > 0.0 else 0.0
    return {
        "ttft": nested_percentiles(percentile, ttft_values),
        "e2e": nested_percentiles(percentile, e2e_values),
        "tpot": nested_percentiles(percentile, tpot_values),
        "req_per_s": req_per_s,
    }


async def stats_payload(
    state: SchedulerState,
) -> dict[str, dict[str, float | int | None] | float]:
    return await compact_request_stats_summary(state)
