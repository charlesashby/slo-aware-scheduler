from __future__ import annotations

import random


def require_positive_int(value: int, name: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{name} must be > 0")
    return parsed


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[int((len(ordered) - 1) * p)]


def build_request_arrivals(
    *,
    request_count: int,
    request_rate: float,
    burstiness: float,
    seed: int,
) -> tuple[list[float], dict[str, float | int | str]]:
    if request_count <= 0:
        return [], {"source": "synthetic", "request_rate": request_rate, "burstiness": burstiness, "seed": seed}
    if request_rate <= 0.0:
        raise ValueError("request_rate must be > 0")
    if burstiness <= 0.0:
        raise ValueError("burstiness must be > 0")

    rng = random.Random(seed)
    scale_s = 1.0 / (request_rate * burstiness)
    arrivals = [0.0]
    current_time_s = 0.0

    for _ in range(1, request_count):
        current_time_s += rng.gammavariate(burstiness, scale_s)
        arrivals.append(current_time_s)

    return arrivals, {
        "source": "synthetic",
        "request_rate": request_rate,
        "burstiness": burstiness,
        "seed": seed,
    }
