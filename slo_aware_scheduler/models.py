from __future__ import annotations

import asyncio
from dataclasses import dataclass

from aiohttp import web


@dataclass(frozen=True)
class RequestMetadata:
    task_kind: str | None
    ttft_slo_ms: float | None
    e2e_slo_ms: float | None
    prompt_tokens: int | None
    text_prompt_tokens: int | None
    image_prompt_tokens: int | None
    expected_output_tokens: int | None
    max_tokens: int | None

    def as_dict(self) -> dict[str, float | int | str | None]:
        return {
            "task_kind": self.task_kind,
            "ttft_slo_ms": self.ttft_slo_ms,
            "e2e_slo_ms": self.e2e_slo_ms,
            "prompt_tokens": self.prompt_tokens,
            "text_prompt_tokens": self.text_prompt_tokens,
            "image_prompt_tokens": self.image_prompt_tokens,
            "expected_output_tokens": self.expected_output_tokens,
            "max_tokens": self.max_tokens,
        }


@dataclass(frozen=True)
class LatencyEstimate:
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    total_ms: float
    queue_wait_ms: float
    batch_size: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "ttft_ms": self.ttft_ms,
            "tpot_ms": self.tpot_ms,
            "e2e_ms": self.e2e_ms,
            "total_ms": self.total_ms,
            "queue_wait_ms": self.queue_wait_ms,
            "batch_size": self.batch_size,
        }


@dataclass
class Job:
    job_id: int
    request: web.Request
    body: bytes
    response_future: asyncio.Future[web.StreamResponse]
    enqueued_at: float
    metadata: RequestMetadata


@dataclass
class ScheduleStats:
    score: float
    objective_g: float
    met_count: int
    total_latency_ms: float


@dataclass
class Schedule:
    ordered_jobs: list[Job]
    batch_sizes: list[int]
    dispatch_limit: int
    stats: ScheduleStats
    estimates_by_job_id: dict[int, LatencyEstimate]

    @property
    def score(self) -> float:
        return self.stats.score

    @property
    def objective_g(self) -> float:
        return self.stats.objective_g

    @property
    def met_count(self) -> int:
        return self.stats.met_count

    @property
    def total_latency_ms(self) -> float:
        return self.stats.total_latency_ms
