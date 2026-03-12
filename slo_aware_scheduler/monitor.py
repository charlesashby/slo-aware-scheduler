from __future__ import annotations

import shutil
import subprocess

PROMETHEUS_WANTED_METRICS = {
    "vllm:kv_cache_usage_perc",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:gpu_cache_usage_perc",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
}


def parse_prometheus_metrics(text: str) -> dict[str, float | int | None]:
    result: dict[str, float | int | None] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        metric_name = parts[0].split("{", 1)[0]
        if metric_name not in PROMETHEUS_WANTED_METRICS:
            continue
        try:
            result[metric_name] = float(parts[-1])
        except ValueError:
            continue
    return result


def read_gpu_utilization_fraction() -> float | None:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    try:
        proc = subprocess.run(
            [nvidia_smi, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            check=True,
            text=True,
            timeout=2.0,
        )
    except Exception:
        return None
    values: list[float] = []
    for raw_line in proc.stdout.splitlines():
        text = raw_line.strip()
        if not text:
            continue
        try:
            values.append(float(text) / 100.0)
        except ValueError:
            continue
    if not values:
        return None
    return float(sum(values) / float(len(values)))
