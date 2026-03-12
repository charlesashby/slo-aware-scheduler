from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from importlib import resources

from .models import Job, LatencyEstimate

LATENCY_MODEL_FEATURES = (
    "batch_x_prompt_tokens",
    "batch_x_text_prompt_tokens",
    "batch_x_image_prompt_tokens",
    "batch_x_completion_tokens",
    "batch_x_accumulated_tokens",
    "batch_size",
    "prompt_tokens",
    "text_prompt_tokens",
    "image_prompt_tokens",
    "completion_tokens",
    "accumulated_tokens",
    "prompt_x_completion_tokens",
    "text_x_completion_tokens",
    "image_x_completion_tokens",
    "log_prompt_tokens",
    "log_text_prompt_tokens",
    "log_image_prompt_tokens",
    "log_completion_tokens",
    "output_tokens",
    "backend_num_requests_running",
    "backend_num_requests_waiting",
    "backend_kv_cache_usage",
    "backend_gpu_utilization",
    "backend_recent_ttft_ms",
    "backend_recent_tpot_ms",
    "backend_recent_e2e_ms",
    "bias",
)


@dataclass(frozen=True)
class LinearLatencyModel:
    coefficients: dict[str, float]

    def predict(self, feature_values: dict[str, float]) -> float:
        total = 0.0
        for feature in LATENCY_MODEL_FEATURES:
            total += self.coefficients.get(feature, 0.0) * feature_values.get(feature, 0.0)
        return total


@dataclass(frozen=True)
class RequestShape:
    task_kind: str
    batch_size: int
    prompt_tokens: int
    text_prompt_tokens: int
    image_prompt_tokens: int
    output_tokens: int

    @property
    def completion_tokens(self) -> int:
        return max(1, int(self.output_tokens))

    @property
    def accumulated_tokens(self) -> int:
        return max(1, int(self.prompt_tokens) + self.completion_tokens)

    @property
    def decode_steps(self) -> int:
        return max(0, int(self.output_tokens) - 1)


class LatencyPredictor:
    def __init__(self) -> None:
        self.model_bundles = load_model_bundles()

    @staticmethod
    def mean(values: deque[float]) -> float | None:
        if not values:
            return None
        return float(sum(values) / float(len(values)))

    @staticmethod
    def percentile(values: list[float], p: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        return ordered[int((len(ordered) - 1) * p)]

    @staticmethod
    def metric_float(metrics: dict[str, float | int | None], key: str) -> float:
        value = metrics.get(key)
        return float(value) if isinstance(value, (int, float)) else 0.0

    @staticmethod
    def cache_usage(metrics: dict[str, float | int | None]) -> float:
        value = metrics.get("vllm:kv_cache_usage_perc")
        if not isinstance(value, (int, float)):
            value = metrics.get("vllm:gpu_cache_usage_perc")
        return float(value or 0.0)

    @staticmethod
    def task_kind(metadata_task_kind: str | None) -> str:
        if isinstance(metadata_task_kind, str) and metadata_task_kind.strip():
            return str(metadata_task_kind).strip().lower()
        return "default"

    @classmethod
    def request_shape(cls, job: Job, batch_size: int) -> RequestShape | None:
        prompt_tokens = job.metadata.prompt_tokens
        text_prompt_tokens = job.metadata.text_prompt_tokens
        image_prompt_tokens = job.metadata.image_prompt_tokens
        output_tokens = job.metadata.expected_output_tokens or job.metadata.max_tokens
        if not isinstance(prompt_tokens, int) or prompt_tokens <= 0:
            return None
        if not isinstance(text_prompt_tokens, int) or text_prompt_tokens < 0:
            text_prompt_tokens = prompt_tokens
        if not isinstance(image_prompt_tokens, int) or image_prompt_tokens < 0:
            image_prompt_tokens = max(0, prompt_tokens - text_prompt_tokens)
        if not isinstance(output_tokens, int) or output_tokens <= 0:
            return None
        return RequestShape(
            task_kind=cls.task_kind(job.metadata.task_kind),
            batch_size=max(1, int(batch_size)),
            prompt_tokens=prompt_tokens,
            text_prompt_tokens=text_prompt_tokens,
            image_prompt_tokens=image_prompt_tokens,
            output_tokens=output_tokens,
        )

    def recent_signal(self, values: deque[float], percentile: float = 0.50) -> float | None:
        return self.percentile(list(values), percentile)

    def model_bundle(self, task_kind: str) -> dict[str, LinearLatencyModel]:
        return self.model_bundles.get(task_kind, self.model_bundles["default"])

    def feature_values(
        self,
        *,
        metrics: dict[str, float | int | None],
        recent_ttft: deque[float],
        recent_tpot: deque[float],
        recent_e2e: deque[float],
        request_shape: RequestShape,
    ) -> dict[str, float]:
        batch_size = request_shape.batch_size
        prompt_tokens = request_shape.prompt_tokens
        text_prompt_tokens = request_shape.text_prompt_tokens
        image_prompt_tokens = request_shape.image_prompt_tokens
        completion_tokens = request_shape.completion_tokens
        accumulated_tokens = request_shape.accumulated_tokens
        return {
            "batch_x_prompt_tokens": float(batch_size * prompt_tokens),
            "batch_x_text_prompt_tokens": float(batch_size * text_prompt_tokens),
            "batch_x_image_prompt_tokens": float(batch_size * image_prompt_tokens),
            "batch_x_completion_tokens": float(batch_size * completion_tokens),
            "batch_x_accumulated_tokens": float(batch_size * accumulated_tokens),
            "batch_size": float(batch_size),
            "prompt_tokens": float(prompt_tokens),
            "text_prompt_tokens": float(text_prompt_tokens),
            "image_prompt_tokens": float(image_prompt_tokens),
            "completion_tokens": float(completion_tokens),
            "accumulated_tokens": float(accumulated_tokens),
            "prompt_x_completion_tokens": float(prompt_tokens * completion_tokens),
            "text_x_completion_tokens": float(text_prompt_tokens * completion_tokens),
            "image_x_completion_tokens": float(image_prompt_tokens * completion_tokens),
            "log_prompt_tokens": float(math.log1p(max(0, prompt_tokens))),
            "log_text_prompt_tokens": float(math.log1p(max(0, text_prompt_tokens))),
            "log_image_prompt_tokens": float(math.log1p(max(0, image_prompt_tokens))),
            "log_completion_tokens": float(math.log1p(max(0, completion_tokens))),
            "output_tokens": float(request_shape.output_tokens),
            "backend_num_requests_running": self.metric_float(metrics, "vllm:num_requests_running"),
            "backend_num_requests_waiting": self.metric_float(metrics, "vllm:num_requests_waiting"),
            "backend_kv_cache_usage": self.cache_usage(metrics),
            "backend_gpu_utilization": self.metric_float(metrics, "router:gpu_utilization"),
            "backend_recent_ttft_ms": float(self.mean(recent_ttft) or 0.0),
            "backend_recent_tpot_ms": float(self.mean(recent_tpot) or 0.0),
            "backend_recent_e2e_ms": float(self.mean(recent_e2e) or 0.0),
            "bias": 1.0,
        }

    def predicted_service_times(
        self,
        *,
        models: dict[str, LinearLatencyModel],
        features: dict[str, float],
        recent_backend_ttft: deque[float],
        recent_tpot: deque[float],
    ) -> tuple[float, float]:
        predicted_ttft = max(0.0, models["ttft_ms"].predict(features))
        predicted_tpot = max(0.0, models["tpot_ms"].predict(features))
        recent_backend_ttft_p50 = self.recent_signal(recent_backend_ttft)
        recent_tpot_p50 = self.recent_signal(recent_tpot)
        if isinstance(recent_backend_ttft_p50, (int, float)) and recent_backend_ttft_p50 > 0.0:
            predicted_ttft = max(predicted_ttft, float(recent_backend_ttft_p50))
        if isinstance(recent_tpot_p50, (int, float)) and recent_tpot_p50 > 0.0:
            predicted_tpot = max(predicted_tpot, float(recent_tpot_p50))
        return predicted_ttft, predicted_tpot

    def estimate(
        self,
        *,
        job: Job,
        metrics: dict[str, float | int | None],
        recent_ttft: deque[float],
        recent_backend_ttft: deque[float],
        recent_tpot: deque[float],
        recent_e2e: deque[float],
        batch_size: int,
        dispatch_started_at: float,
    ) -> LatencyEstimate | None:
        request_shape = self.request_shape(job, batch_size)
        if request_shape is None:
            return None
        models = self.model_bundle(request_shape.task_kind)
        features = self.feature_values(
            metrics=metrics,
            recent_ttft=recent_ttft,
            recent_tpot=recent_tpot,
            recent_e2e=recent_e2e,
            request_shape=request_shape,
        )
        predicted_ttft, predicted_tpot = self.predicted_service_times(
            models=models,
            features=features,
            recent_backend_ttft=recent_backend_ttft,
            recent_tpot=recent_tpot,
        )
        predicted_e2e = max(
            predicted_ttft,
            predicted_ttft + (predicted_tpot * float(request_shape.decode_steps)),
        )
        queue_wait_ms = max(0.0, (dispatch_started_at - job.enqueued_at) * 1000.0)
        return LatencyEstimate(
            ttft_ms=predicted_ttft,
            tpot_ms=predicted_tpot,
            e2e_ms=predicted_e2e,
            total_ms=queue_wait_ms + predicted_e2e,
            queue_wait_ms=queue_wait_ms,
            batch_size=request_shape.batch_size,
        )


def load_model_bundles() -> dict[str, dict[str, LinearLatencyModel]]:
    with resources.files("slo_aware_scheduler").joinpath("latency_model_defaults.json").open("r") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Invalid latency_model_defaults.json")

    bundles: dict[str, dict[str, LinearLatencyModel]] = {}
    for task_kind, raw_models in payload.items():
        if not isinstance(raw_models, dict):
            continue
        ttft_coefficients = raw_models.get("ttft_ms")
        decode_variants = raw_models.get("decode_variants")
        if not isinstance(ttft_coefficients, dict) or not isinstance(decode_variants, dict):
            continue
        tpot_coefficients = decode_variants.get("rich")
        if not isinstance(tpot_coefficients, dict):
            raise ValueError(f"Missing rich decode variant for task kind {task_kind}")
        bundles[str(task_kind)] = {
            "ttft_ms": LinearLatencyModel(coefficients=dict(ttft_coefficients)),
            "tpot_ms": LinearLatencyModel(coefficients=dict(tpot_coefficients)),
        }
    if "default" not in bundles:
        raise ValueError("Latency model defaults must include a default model")
    return bundles
