from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from .models import Job, LatencyEstimate, Schedule, ScheduleStats
from .policy import BasePolicy

if TYPE_CHECKING:
    from .state import SchedulerState


def swap_jobs(jobs: list[Job], rng: random.Random) -> list[Job]:
    swapped = list(jobs)
    left, right = sorted(rng.sample(range(len(swapped)), 2))
    swapped[left], swapped[right] = swapped[right], swapped[left]
    return swapped


def mutate_schedule(
    schedule: Schedule,
    max_batch_size: int,
    rng: random.Random,
) -> tuple[list[Job], list[int], str]:
    jobs = list(schedule.ordered_jobs)
    batch_sizes = list(schedule.batch_sizes)
    batch_ranges: list[tuple[int, int]] = []
    start = 0
    for size in batch_sizes:
        end = start + size
        batch_ranges.append((start, end))
        start = end

    def compact_batch_sizes() -> list[int]:
        return [size for size in batch_sizes if size > 0]

    squeeze_move_candidates = [
        index
        for index, (start, end) in enumerate(batch_ranges)
        if index > 0 and (end - start) > 1 and batch_sizes[index - 1] < max_batch_size
    ]
    delay_move_candidates = [
        index
        for index, (start, end) in enumerate(batch_ranges)
        if index + 1 < len(batch_sizes) and (end - start) > 1 and batch_sizes[index + 1] < max_batch_size
    ]

    # we want uniform move types, otherwise we would always end up with swaps
    valid_moves: list[str] = []
    if len(jobs) >= 2:
        valid_moves.append("swap")
    if squeeze_move_candidates:
        valid_moves.append("squeeze")
    if delay_move_candidates:
        valid_moves.append("delay")
    if not valid_moves:
        return jobs, batch_sizes, "none"

    move = valid_moves[rng.randrange(len(valid_moves))]
    if move == "swap":
        return swap_jobs(jobs, rng), batch_sizes, move
    if move == "squeeze":
        source_batch_index = squeeze_move_candidates[rng.randrange(len(squeeze_move_candidates))]
        source_start, source_end = batch_ranges[source_batch_index]

        # Pick a random job from the later batch and move it to the earlier one
        moved_job_index = rng.randrange(source_start, source_end)
        moved_job = jobs.pop(moved_job_index)

        target_insert_at = batch_ranges[source_batch_index - 1][1]
        if moved_job_index < target_insert_at:
            target_insert_at -= 1

        jobs.insert(target_insert_at, moved_job)
        batch_sizes[source_batch_index - 1] += 1
        batch_sizes[source_batch_index] -= 1
        return jobs, compact_batch_sizes(), move

    source_batch_index = delay_move_candidates[rng.randrange(len(delay_move_candidates))]
    source_start, source_end = batch_ranges[source_batch_index]

    # Pick a random job from the earlier batch and move it to the later one
    moved_job_index = rng.randrange(source_start, source_end)
    moved_job = jobs.pop(moved_job_index)

    target_insert_at = batch_ranges[source_batch_index + 1][1] - 1
    jobs.insert(target_insert_at, moved_job)
    batch_sizes[source_batch_index] -= 1
    batch_sizes[source_batch_index + 1] += 1
    return jobs, compact_batch_sizes(), move


def anneal_seed(base_seed: int, initial_schedule: Schedule, created_at: float) -> int:
    return (
        base_seed
        + int(created_at * 1000.0)
        + sum(job.job_id for job in initial_schedule.ordered_jobs)
        + (len(initial_schedule.ordered_jobs) * 17)
    )


def should_accept_move(delta: float, temperature: float, rng: random.Random) -> bool:
    if delta >= 0.0:
        return True
    threshold = math.exp(delta / max(temperature, 1e-9))
    return rng.random() < threshold


class AnnealingPolicy(BasePolicy):
    ANNEAL_MOVE_BUDGET = 256
    ANNEAL_INITIAL_TEMPERATURE = 15000.0
    ANNEAL_COOLING = 0.985
    ANNEAL_SEED = 7

    def __init__(self) -> None:
        self.anneal_move_budget = self.ANNEAL_MOVE_BUDGET
        self.anneal_initial_temperature = self.ANNEAL_INITIAL_TEMPERATURE
        self.anneal_cooling = self.ANNEAL_COOLING
        self.anneal_seed = self.ANNEAL_SEED

    @staticmethod
    def total_ttft_ms(estimate: LatencyEstimate) -> float:
        return float(estimate.queue_wait_ms) + float(estimate.ttft_ms)

    @staticmethod
    def normalized_slack(value_ms: float, slo_ms: float | None) -> float | None:
        if not isinstance(slo_ms, (int, float)) or float(slo_ms) <= 0.0:
            return None
        return (float(slo_ms) - float(value_ms)) / float(slo_ms)

    @classmethod
    def request_margin(cls, job: Job, estimate: LatencyEstimate | None) -> float:
        if estimate is None:
            return -10.0
        slacks: list[float] = []
        ttft_slack = cls.normalized_slack(float(cls.total_ttft_ms(estimate)), job.metadata.ttft_slo_ms)
        e2e_slack = cls.normalized_slack(float(estimate.total_ms), job.metadata.e2e_slo_ms)
        if ttft_slack is not None:
            slacks.append(float(ttft_slack))
        if e2e_slack is not None:
            slacks.append(float(e2e_slack))
        if not slacks:
            return 0.0
        return min(slacks)

    @classmethod
    def request_expected_to_meet_slo(cls, job: Job, estimate: LatencyEstimate | None) -> bool:
        if estimate is None:
            return False
        total_ttft_ms = cls.total_ttft_ms(estimate)
        if isinstance(job.metadata.ttft_slo_ms, (int, float)):
            if total_ttft_ms > float(job.metadata.ttft_slo_ms):
                return False
        if isinstance(job.metadata.e2e_slo_ms, (int, float)):
            if float(estimate.total_ms) > float(job.metadata.e2e_slo_ms):
                return False
        return True

    @classmethod
    def request_priority_key(cls, job: Job, estimate: LatencyEstimate | None) -> tuple[float, float, float, float]:
        """
        Order for sorting requests initially (before annealing):
        1. requests expected to meet SLO come before requests expected to miss SLO
        2. requests with tighter SLO margin come first
        3. requests with lower estimated total latency come first
        4. requests that were enqueued earlier come first
        """
        expected_to_meet_slo = cls.request_expected_to_meet_slo(job, estimate)
        margin = cls.request_margin(job, estimate)
        estimated_total_ms = estimate.total_ms if estimate is not None else float("inf")
        urgency = float(margin) if expected_to_meet_slo else -float(margin)
        return (1.0 - float(expected_to_meet_slo), urgency, estimated_total_ms, float(job.enqueued_at))

    def initial_latency_order(self, state: SchedulerState, jobs: list[Job]) -> list[Job]:
        dispatch_started_at = state.now()
        ranked_jobs = [
            (
                self.request_priority_key(
                    job,
                    state.estimate_job(job=job, batch_size=1, dispatch_started_at=dispatch_started_at),
                ),
                job,
            )
            for job in jobs
        ]
        ranked_jobs.sort(key=lambda item: item[0])
        return [job for _, job in ranked_jobs]

    def evaluate_schedule(
        self,
        *,
        state: SchedulerState,
        ordered_jobs: list[Job],
        batch_sizes: list[int],
        max_batch_size: int,
        created_at: float,
    ) -> Schedule:
        if not ordered_jobs or max_batch_size <= 0:
            return self.empty_schedule(ordered_jobs=ordered_jobs)

        normalized_batches = self.normalized_batches(batch_sizes, len(ordered_jobs), max_batch_size)
        estimates_by_job_id: dict[int, LatencyEstimate] = {}
        met_count = 0
        total_latency_ms = 0.0
        simulated_elapsed_ms = 0.0
        next_index = 0

        for planned_batch_size in normalized_batches:
            chunk_jobs = ordered_jobs[next_index : next_index + planned_batch_size]
            if not chunk_jobs:
                break
            dispatch_started_at = created_at + (simulated_elapsed_ms / 1000.0)
            batch_estimates, batch_met_count, batch_total_latency_ms, batch_duration_ms = self.evaluate_batch(
                state=state,
                jobs=chunk_jobs,
                dispatch_started_at=dispatch_started_at,
            )
            estimates_by_job_id.update(batch_estimates)
            met_count += batch_met_count
            total_latency_ms += batch_total_latency_ms
            simulated_elapsed_ms += batch_duration_ms
            next_index += len(chunk_jobs)

        objective_g = float(met_count) / float(total_latency_ms) if total_latency_ms > 0.0 else 0.0
        return Schedule(
            ordered_jobs=list(ordered_jobs),
            batch_sizes=normalized_batches,
            dispatch_limit=normalized_batches[0] if normalized_batches else 0,
            stats=ScheduleStats(
                score=objective_g,
                objective_g=objective_g,
                met_count=met_count,
                total_latency_ms=total_latency_ms,
            ),
            estimates_by_job_id=estimates_by_job_id,
        )

    def evaluate_batch(
        self,
        *,
        state: SchedulerState,
        jobs: list[Job],
        dispatch_started_at: float,
    ) -> tuple[dict[int, LatencyEstimate], int, float, float]:
        estimates_by_job_id: dict[int, LatencyEstimate] = {}
        met_count = 0
        total_latency_ms = 0.0
        batch_duration_ms = 0.0
        batch_size = len(jobs)
        for job in jobs:
            estimate = state.estimate_job(
                job=job,
                batch_size=batch_size,
                dispatch_started_at=dispatch_started_at,
            )
            if estimate is None:
                continue
            expected_to_meet_slo = self.request_expected_to_meet_slo(job, estimate)
            estimates_by_job_id[job.job_id] = estimate
            total_latency_ms += estimate.total_ms
            batch_duration_ms = max(batch_duration_ms, estimate.e2e_ms)
            if expected_to_meet_slo:
                met_count += 1
        return estimates_by_job_id, met_count, total_latency_ms, batch_duration_ms

    @classmethod
    def anneal_score(cls, schedule: Schedule) -> float:
        met_count = float(schedule.met_count)
        objective_g = float(schedule.objective_g)
        negative_total_latency = -float(schedule.total_latency_ms)
        return (
            (met_count * 1_000_000.0)
            + (objective_g * 1_000_000.0)
            + (negative_total_latency * 0.001)
        )

    def build_schedule(
        self,
        *,
        state: SchedulerState,
        queued_jobs: list[Job],
        hard_limit: int,
        created_at: float,
    ) -> Schedule:
        if not queued_jobs or hard_limit <= 0:
            return self.empty_schedule(ordered_jobs=list(queued_jobs))

        arrival_schedule = self.evaluate_schedule(
            state=state,
            ordered_jobs=list(queued_jobs),
            batch_sizes=self.split_into_fixed_size_batches(len(queued_jobs), hard_limit),
            max_batch_size=hard_limit,
            created_at=created_at,
        )
        initial_schedule = self.evaluate_schedule(
            state=state,
            ordered_jobs=self.initial_latency_order(state, queued_jobs),
            batch_sizes=self.split_into_fixed_size_batches(len(queued_jobs), hard_limit),
            max_batch_size=hard_limit,
            created_at=created_at,
        )

        # if not all jobs expected to meet slo start with the initial schedule that maximizes met_count > g > - total latency
        for job in initial_schedule.ordered_jobs:
            if not self.request_expected_to_meet_slo(job, initial_schedule.estimates_by_job_id.get(job.job_id)):
                initial_schedule = max(
                    (arrival_schedule, initial_schedule),
                    key=lambda schedule: (
                        float(schedule.met_count),
                        float(schedule.objective_g),
                        -float(schedule.total_latency_ms),
                    ),
                )
                break
        if len(queued_jobs) <= 1:
            return initial_schedule

        current_schedule = initial_schedule
        best_schedule = initial_schedule
        temperature = self.anneal_initial_temperature
        seed = anneal_seed(self.anneal_seed, initial_schedule, created_at)
        rng = random.Random(seed)

        for _ in range(self.anneal_move_budget):
            mutated_jobs, mutated_batches, move_name = mutate_schedule(current_schedule, hard_limit, rng)
            if move_name == "none":
                continue
            candidate_schedule = self.evaluate_schedule(
                state=state,
                ordered_jobs=mutated_jobs,
                batch_sizes=mutated_batches,
                max_batch_size=hard_limit,
                created_at=created_at,
            )

            # accept the current schedule with a certain probability, the higher the delta, the higher the chance it gets accepted
            # and the lower the temperature, the higher the chance it gets accepted (hot = random, cool = deterministic)
            delta = self.anneal_score(candidate_schedule) - self.anneal_score(current_schedule)
            if should_accept_move(delta, temperature, rng):
                current_schedule = candidate_schedule
                if (
                    float(current_schedule.met_count),
                    float(current_schedule.objective_g),
                    -float(current_schedule.total_latency_ms),
                ) > (
                    float(best_schedule.met_count),
                    float(best_schedule.objective_g),
                    -float(best_schedule.total_latency_ms),
                ):
                    best_schedule = current_schedule
            temperature *= self.anneal_cooling

        return best_schedule
