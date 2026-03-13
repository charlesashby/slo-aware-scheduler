from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from time import monotonic

from .latency import LatencyPredictor
from .models import Job, LatencyEstimate
from .policy import BasePolicy

@dataclass(frozen=True)
class StateConfig:
    backend_url: str
    max_pending_jobs: int = 1024
    max_kv_cache_usage: float = 0.95


@dataclass
class QueueState:
    pending_jobs: deque[Job]
    in_flight: int = 0
    next_job_id: int = 1
    last_activity_at: float = 0.0


@dataclass
class RequestMetrics:
    router_started_at: float
    dispatched_total: int
    completed_requests: int
    ttft_ms: deque[float]
    backend_ttft_ms: deque[float]
    e2e_ms: deque[float]
    itl_ms: deque[float]
    tpot_ms: deque[float]


class SchedulerState:
    def __init__(
        self,
        *,
        config: StateConfig,
        policy: BasePolicy,
    ) -> None:
        self.backend_url = config.backend_url.rstrip("/")
        self.policy = policy
        self.estimator = LatencyPredictor()
        self.max_pending_jobs = int(config.max_pending_jobs)
        self.max_kv_cache_usage = float(config.max_kv_cache_usage)
        started_at = monotonic()
        self.lock = asyncio.Lock()
        self.queue = QueueState(pending_jobs=deque(), last_activity_at=started_at)
        self.metrics: dict[str, float | int | None] = {}
        self.request_metrics = RequestMetrics(
            router_started_at=started_at,
            dispatched_total=0,
            completed_requests=0,
            ttft_ms=deque(),
            backend_ttft_ms=deque(),
            e2e_ms=deque(),
            itl_ms=deque(),
            tpot_ms=deque(),
        )

    @staticmethod
    def now() -> float:
        return monotonic()

    def is_backend_admissible(self) -> bool:
        capacity_limit = float(max(1, int(self.policy.MAX_CONCURRENCY)))
        up = self.metrics.get("up")
        if not isinstance(up, (int, float)) or float(up) < 1.0:
            return False
        running = self.metrics.get("vllm:num_requests_running")
        if isinstance(running, (int, float)) and float(running) >= capacity_limit:
            return False
        kv_cache = self.metrics.get("vllm:kv_cache_usage_perc")
        if isinstance(kv_cache, (int, float)) and float(kv_cache) >= self.max_kv_cache_usage:
            return False
        return True

    def available_slots(self) -> int:
        if not self.is_backend_admissible():
            return 0
        capacity_limit = float(max(1, int(self.policy.MAX_CONCURRENCY)))
        running = self.metrics.get("vllm:num_requests_running")
        running_count = float(running) if isinstance(running, (int, float)) else 0.0
        return int(max(0.0, capacity_limit - max(running_count, float(self.queue.in_flight))))

    def estimate_job(self, *, job: Job, batch_size: int, dispatch_started_at: float) -> LatencyEstimate | None:
        request_metrics = self.request_metrics
        return self.estimator.estimate(
            job=job,
            metrics=self.metrics,
            recent_ttft=request_metrics.ttft_ms,
            recent_backend_ttft=request_metrics.backend_ttft_ms,
            recent_tpot=request_metrics.tpot_ms,
            recent_e2e=request_metrics.e2e_ms,
            batch_size=batch_size,
            dispatch_started_at=dispatch_started_at,
        )

    async def enqueue(self, job: Job) -> bool:
        async with self.lock:
            if len(self.queue.pending_jobs) >= self.max_pending_jobs:
                return False
            self.queue.pending_jobs.append(job)
            self.queue.last_activity_at = monotonic()
            return True

    async def allocate_job_id(self) -> int:
        async with self.lock:
            job_id = self.queue.next_job_id
            self.queue.next_job_id += 1
            return job_id

    async def set_metrics(self, metrics: dict[str, float | int | None]) -> None:
        async with self.lock:
            self.metrics = metrics

    async def mark_dispatch_end(self) -> None:
        async with self.lock:
            self.queue.in_flight = max(0, self.queue.in_flight - 1)
            self.queue.last_activity_at = monotonic()

    async def add_request_stats(
        self,
        *,
        ttft_ms: float | None,
        backend_ttft_ms: float | None,
        e2e_ms: float | None,
        itl_ms_values: list[float],
    ) -> None:
        async with self.lock:
            request_metrics = self.request_metrics
            request_metrics.completed_requests += 1
            if isinstance(ttft_ms, float) and ttft_ms > 0.0:
                request_metrics.ttft_ms.append(ttft_ms)
            if isinstance(backend_ttft_ms, float) and backend_ttft_ms > 0.0:
                request_metrics.backend_ttft_ms.append(backend_ttft_ms)
            if isinstance(e2e_ms, float) and e2e_ms > 0.0:
                request_metrics.e2e_ms.append(e2e_ms)
            for value in itl_ms_values:
                request_metrics.itl_ms.append(value)
            if itl_ms_values:
                request_metrics.tpot_ms.append(sum(itl_ms_values) / float(len(itl_ms_values)))
            self.queue.last_activity_at = monotonic()

    async def build_batch(self) -> list[tuple[Job, LatencyEstimate | None]]:
        async with self.lock:
            created_at = monotonic()
            pending_before = list(self.queue.pending_jobs)
            slots = self.available_slots()
            schedule = self.policy.build_schedule(
                state=self,
                queued_jobs=pending_before,
                hard_limit=slots,
                created_at=created_at,
            )
            selected_jobs = schedule.ordered_jobs[: schedule.dispatch_limit]
            selected_ids = {job.job_id for job in selected_jobs}
            self.queue.pending_jobs = deque(job for job in pending_before if job.job_id not in selected_ids)
            self.queue.in_flight += len(selected_jobs)
            if selected_jobs:
                self.request_metrics.dispatched_total += len(selected_jobs)
            return [(job, schedule.estimates_by_job_id.get(job.job_id)) for job in selected_jobs]
