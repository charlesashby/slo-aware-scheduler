from __future__ import annotations

import argparse
import asyncio
import logging
from dataclasses import dataclass
from time import monotonic

from aiohttp import web

from .aimd import AIMDPolicy
from .anneal import AnnealingPolicy
from .headers import extract_request_metadata
from .models import Job
from .policy import BasePolicy
from .report import stats_payload
from .runtime import start_background_tasks, stop_background_tasks
from .state import SchedulerState, StateConfig


@dataclass(frozen=True)
class AppConfig:
    backend_url: str
    host: str = "0.0.0.0"
    port: int = 8000
    policy: str = "anneal"
    max_pending_jobs: int = 1024
    max_kv_cache_usage: float = 0.95
    dispatch_interval_ms: float = 100.0
    metrics_poll_interval_s: float = 2.0

    @property
    def dispatch_interval_s(self) -> float:
        return max(0.001, float(self.dispatch_interval_ms) / 1000.0)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "AppConfig":
        return cls(
            backend_url=args.backend_url,
            host=args.host,
            port=args.port,
            policy=str(args.policy),
            max_pending_jobs=args.max_pending_jobs,
            max_kv_cache_usage=args.max_kv_cache_usage,
            dispatch_interval_ms=args.dispatch_interval_ms,
            metrics_poll_interval_s=args.metrics_poll_interval_s,
        )


async def proxy_request(request: web.Request) -> web.StreamResponse:
    state: SchedulerState = request.app["state"]
    loop = asyncio.get_running_loop()
    future: asyncio.Future[web.StreamResponse] = loop.create_future()
    body = await request.read()
    job = Job(
        job_id=await state.allocate_job_id(),
        request=request,
        body=body,
        response_future=future,
        enqueued_at=monotonic(),
        metadata=extract_request_metadata(request, body),
    )
    if not await state.enqueue(job):
        return web.json_response({"error": "overloaded", "detail": "pending queue full"}, status=429)
    return await future


async def health(_: web.Request) -> web.Response:
    return web.json_response({"ok": True})


async def stats(request: web.Request) -> web.Response:
    state: SchedulerState = request.app["state"]
    return web.json_response(await stats_payload(state))


def build_app(config: AppConfig) -> web.Application:
    app = web.Application()
    policy: BasePolicy
    if config.policy == "aimd":
        policy = AIMDPolicy()
    else:
        policy = AnnealingPolicy()
    app["state"] = SchedulerState(
        config=StateConfig(
            backend_url=config.backend_url,
            max_pending_jobs=config.max_pending_jobs,
            max_kv_cache_usage=config.max_kv_cache_usage,
        ),
        policy=policy,
    )
    app["dispatch_tasks"] = set()
    app["dispatch_interval_s"] = config.dispatch_interval_s
    app["metrics_poll_interval_s"] = float(config.metrics_poll_interval_s)
    app.on_startup.append(start_background_tasks)
    app.on_cleanup.append(stop_background_tasks)
    app.router.add_get("/healthz", health)
    app.router.add_get("/stats", stats)
    app.router.add_route("*", "/v1/{tail:.*}", proxy_request)
    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Minimal single-backend SLO-aware vLLM scheduler")
    parser.add_argument("--backend-url", required=True, help="Base URL of the vLLM server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--policy", choices=("anneal", "aimd"), default="anneal")
    parser.add_argument("--max-pending-jobs", type=int, default=1024)
    parser.add_argument("--max-kv-cache-usage", type=float, default=0.95)
    parser.add_argument("--dispatch-interval-ms", type=float, default=100.0)
    parser.add_argument("--metrics-poll-interval-s", type=float, default=2.0)
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config = AppConfig.from_args(parse_args())
    app = build_app(config)
    web.run_app(app, host=config.host, port=config.port)
