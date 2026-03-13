from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING

from .models import Schedule, ScheduleStats
from .policy import BasePolicy

if TYPE_CHECKING:
    from .models import Job
    from .state import SchedulerState


class AIMDPolicy(BasePolicy):
    BETA = 0.7
    ADD = 4
    WINDOW_MIN = 1
    WINDOW_MAX = 64
    INITIAL_WINDOW = 8
    MIN_SAMPLES = 1
    MIN_REQUEST_COUNT = 1
    IDLE_TIMEOUT_S = 5.0
    RESTART_WINDOW = 8
    CONTROL_INTERVAL_S = 1.0
    MAX_INCREASE_MULTIPLIER = 3
    MAX_VIOLATION_STREAKS = 3
    DECREASE_COOLDOWN_S = 2.0
    TTFT_TARGET_HIGH_MS = 450.0
    TTFT_TARGET_LOW_MS = 427.5
    TTFT_TARGET_FAR_MS = 900.0
    QUEUE_AGE_GUARD_MS = 1000.0
    MAX_CONCURRENCY = WINDOW_MAX

    def __init__(self) -> None:
        self.window = self.INITIAL_WINDOW
        self.last_control_at = monotonic()
        self.last_total_completed_requests_since_init = 0
        self.last_backend_ttft_count = 0
        self.violation_streak = 0
        self.last_decrease_at = 0.0

    def update_window(self, *, state: "SchedulerState", now: float) -> None:
        window_max = max(self.WINDOW_MIN, int(self.MAX_CONCURRENCY))
        current_window = max(self.WINDOW_MIN, min(window_max, int(self.window)))
        in_flight = int(state.queue.in_flight)
        total_requests_completed_since_init = int(state.request_metrics.completed_requests)
        ttft_values = list(state.request_metrics.backend_ttft_ms)
        ttft_count = len(ttft_values)

        def apply_decrease(next_window: int, *, reset_streak: bool = True) -> None:
            self.window = max(self.WINDOW_MIN, min(window_max, int(next_window)))
            if reset_streak:
                self.violation_streak = 0
            self.last_decrease_at = now

        # if you haven't had any completed requests in a while, reset the ttft counts
        if in_flight <= 0 and (now - state.queue.last_activity_at) > self.IDLE_TIMEOUT_S:
            self.window = self.RESTART_WINDOW
            self.last_control_at = now
            self.last_total_completed_requests_since_init = total_requests_completed_since_init
            self.last_backend_ttft_count = ttft_count
            self.violation_streak = 0
            return

        # don't update too often
        if self.last_control_at > 0.0 and (now - self.last_control_at) < self.CONTROL_INTERVAL_S:
            return

        requests_completed_since_last_cycle = max(0, total_requests_completed_since_init - self.last_total_completed_requests_since_init)
        new_ttft_count = max(0, ttft_count - self.last_backend_ttft_count)
        control_ttft_values: list[float] = []
        if ttft_values and new_ttft_count > 0:
            control_sample_count = min(len(ttft_values), max(self.MIN_SAMPLES, new_ttft_count))
            control_ttft_values = ttft_values[-control_sample_count:]

        self.last_control_at = now
        self.last_total_completed_requests_since_init = total_requests_completed_since_init
        self.last_backend_ttft_count = ttft_count

        # if there's no new completed requests since the last AIMD cycle, do nothing.
        if requests_completed_since_last_cycle <= 0:
            return

        kv_cache = state.metrics.get("vllm:kv_cache_usage_perc")
        kv_congested = isinstance(kv_cache, (int, float)) and float(kv_cache) >= state.max_kv_cache_usage
        oldest_pending_age_ms = 0.0
        if state.queue.pending_jobs:
            oldest_pending_age_ms = max(0.0, (now - state.queue.pending_jobs[0].enqueued_at) * 1000.0)
        ttft_p95 = state.estimator.percentile(control_ttft_values, 0.95)
        cooldown_active = (now - self.last_decrease_at) < self.DECREASE_COOLDOWN_S

        if kv_congested:
            apply_decrease(int(current_window * self.BETA))
            return

        if oldest_pending_age_ms >= self.QUEUE_AGE_GUARD_MS and not cooldown_active:
            apply_decrease(int(current_window * self.BETA))
            return

        if not isinstance(ttft_p95, (int, float)):
            self.violation_streak = 0
            return

        ttft_p95_value = float(ttft_p95)

        # if ttft is too far we apply the whole beta reduction, otherwise apply proportionately to how far you are
        # ttft can spike a lot, so we add a guard, if you have more then 3 strikes we reduce
        if ttft_p95_value > self.TTFT_TARGET_FAR_MS:
            self.violation_streak += 1
            if cooldown_active or self.violation_streak < self.MAX_VIOLATION_STREAKS:
                return
            apply_decrease(int(current_window * self.BETA))
            return

        if ttft_p95_value > self.TTFT_TARGET_HIGH_MS:
            self.violation_streak += 1
            if cooldown_active or self.violation_streak < self.MAX_VIOLATION_STREAKS:
                return
            reduction_factor = max(
                self.BETA,
                min(0.95, self.TTFT_TARGET_HIGH_MS / ttft_p95_value),
            )
            apply_decrease(int(current_window * reduction_factor))
            return

        self.violation_streak = 0
        if (
            requests_completed_since_last_cycle < self.MIN_REQUEST_COUNT
            or in_flight < max(0, current_window - 1)
            or ttft_p95_value >= self.TTFT_TARGET_LOW_MS
        ):
            return

        # if you're very far from the threshold, increase the window proportionately
        # this is not "AIMD" anymore, but we kept the name, the multiplier helps reaching a stable window faster 
        # on steady load
        increase_multiplier = max(
            1,
            min(
                self.MAX_INCREASE_MULTIPLIER,
                int(self.TTFT_TARGET_HIGH_MS / max(1.0, ttft_p95_value)),
            ),
        )
        self.window = min(window_max, current_window + (self.ADD * increase_multiplier))

    def build_schedule(
        self,
        *,
        state: "SchedulerState",
        queued_jobs: list["Job"],
        hard_limit: int,
        created_at: float,
    ) -> Schedule:
        self.update_window(state=state, now=created_at)
        if not queued_jobs or hard_limit <= 0:
            return self.empty_schedule(ordered_jobs=list(queued_jobs))

        available_window_slots = max(0, int(self.window) - int(state.queue.in_flight))
        dispatch_limit = min(int(hard_limit), available_window_slots, len(queued_jobs))
        if dispatch_limit <= 0:
            return self.empty_schedule(ordered_jobs=list(queued_jobs))

        return Schedule(
            ordered_jobs=list(queued_jobs),
            batch_sizes=self.split_into_fixed_size_batches(len(queued_jobs), max(1, int(self.window))),
            dispatch_limit=dispatch_limit,
            stats=ScheduleStats(
                score=float(dispatch_limit),
                objective_g=0.0,
                met_count=0,
                total_latency_ms=0.0,
            ),
            estimates_by_job_id={},
        )
