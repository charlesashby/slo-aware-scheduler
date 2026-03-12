from __future__ import annotations

import asyncio
import logging
from time import monotonic
from typing import Any

from aiohttp import ClientSession, ClientTimeout, web

from .headers import forward_headers
from .monitor import parse_prometheus_metrics, read_gpu_utilization_fraction
from .models import Job, LatencyEstimate
from .state import SchedulerState
from .upstream import backend_url, copy_upstream_headers, relay_stream

LOGGER = logging.getLogger("slo_aware_scheduler")


async def metrics_loop(app: web.Application) -> None:
    state: SchedulerState = app["state"]
    client: ClientSession = app["client"]
    interval_s = float(app["metrics_poll_interval_s"])
    while True:
        gpu_util = read_gpu_utilization_fraction()
        metrics: dict[str, float | int | None]
        try:
            async with client.get(backend_url(state.backend_url, "/metrics")) as response:
                metrics = dict(parse_prometheus_metrics(await response.text()))
                metrics["up"] = 1.0 if response.status == 200 else 0.0
                metrics["http_status"] = response.status
                if isinstance(gpu_util, float):
                    metrics["router:gpu_utilization"] = gpu_util
        except Exception:
            metrics = {"up": 0.0}
        await state.set_metrics(metrics)
        await asyncio.sleep(interval_s)


async def dispatch_job(
    app: web.Application,
    job: Job,
    latency_estimate: LatencyEstimate | None,
) -> None:
    client: ClientSession = app["client"]
    state: SchedulerState = app["state"]
    upstream_url = backend_url(state.backend_url, job.request.rel_url.path_qs)
    dispatch_started_at = monotonic()
    try:
        async with client.request(
            job.request.method,
            upstream_url,
            data=job.body if job.body else None,
            headers=forward_headers(job.request),
        ) as upstream:
            response = web.StreamResponse(status=upstream.status)
            copy_upstream_headers(upstream.headers, response.headers)
            await response.prepare(job.request)
            first_token_at, itl_ms_values = await relay_stream(upstream, response)
            end = monotonic()
            backend_ttft_ms = (first_token_at - dispatch_started_at) * 1000.0 if first_token_at else None
            ttft_ms = (first_token_at - job.enqueued_at) * 1000.0 if first_token_at else None
            e2e_ms = (end - job.enqueued_at) * 1000.0
            await state.add_request_stats(
                ttft_ms=ttft_ms,
                backend_ttft_ms=backend_ttft_ms,
                e2e_ms=e2e_ms,
                itl_ms_values=itl_ms_values,
            )
            if not job.response_future.done():
                job.response_future.set_result(response)
    except Exception as exc:
        LOGGER.exception("dispatch_error job_id=%s", job.job_id)
        if not job.response_future.done():
            job.response_future.set_result(
                web.json_response({"error": "backend_error", "detail": str(exc)}, status=502)
            )
    finally:
        await state.mark_dispatch_end()


async def dispatch_once(app: web.Application) -> None:
    state: SchedulerState = app["state"]
    in_flight_tasks: set[asyncio.Task[Any]] = app["dispatch_tasks"]
    batch = await state.build_batch()
    for job, latency_estimate in batch:
        task = asyncio.create_task(dispatch_job(app, job, latency_estimate))
        in_flight_tasks.add(task)
        task.add_done_callback(lambda finished: in_flight_tasks.discard(finished))


async def scheduler_loop(app: web.Application) -> None:
    interval_s = float(app["dispatch_interval_s"])
    while True:
        await dispatch_once(app)
        await asyncio.sleep(interval_s)


async def start_background_tasks(app: web.Application) -> None:
    app["client"] = ClientSession(timeout=ClientTimeout(total=None))
    app["metrics_task"] = asyncio.create_task(metrics_loop(app))
    app["scheduler_task"] = asyncio.create_task(scheduler_loop(app))


async def stop_background_tasks(app: web.Application) -> None:
    for key in ("scheduler_task", "metrics_task"):
        task = app.get(key)
        if isinstance(task, asyncio.Task):
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
    for task in list(app["dispatch_tasks"]):
        task.cancel()
    for task in list(app["dispatch_tasks"]):
        try:
            await task
        except Exception:
            pass
    client = app.get("client")
    if isinstance(client, ClientSession):
        await client.close()
