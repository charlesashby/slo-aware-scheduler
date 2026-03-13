from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from .models import Job, Schedule, ScheduleStats

if TYPE_CHECKING:
    from .state import SchedulerState


class BasePolicy(ABC):
    MAX_CONCURRENCY = 64

    @staticmethod
    def empty_schedule(
        *,
        ordered_jobs: list[Job],
    ) -> Schedule:
        return Schedule(
            ordered_jobs=list(ordered_jobs),
            batch_sizes=[],
            dispatch_limit=0,
            stats=ScheduleStats(
                score=0.0,
                objective_g=0.0,
                met_count=0,
                total_latency_ms=0.0,
            ),
            estimates_by_job_id={},
        )

    @staticmethod
    def split_into_fixed_size_batches(total_jobs: int, max_batch_size: int) -> list[int]:
        if total_jobs <= 0 or max_batch_size <= 0:
            return []
        batches: list[int] = []
        remaining = int(total_jobs)
        while remaining > 0:
            size = min(max_batch_size, remaining)
            batches.append(size)
            remaining -= size
        return batches

    @classmethod
    def normalized_batches(cls, batch_sizes: list[int], total_jobs: int, max_batch_size: int) -> list[int]:
        normalized = [max(1, min(int(size), max_batch_size)) for size in batch_sizes if int(size) > 0]
        if sum(normalized) != total_jobs:
            return cls.split_into_fixed_size_batches(total_jobs, max_batch_size)
        return normalized

    @abstractmethod
    def build_schedule(
        self,
        *,
        state: SchedulerState,
        queued_jobs: list[Job],
        hard_limit: int,
        created_at: float,
    ) -> Schedule:
        raise NotImplementedError
