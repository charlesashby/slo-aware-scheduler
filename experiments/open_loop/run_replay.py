from __future__ import annotations

import argparse
import asyncio
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import Any

from aiohttp import ClientSession, ClientTimeout

from experiments.open_loop.utils import build_request_arrivals, percentile, require_positive_int
from slo_aware_scheduler.headers import HEADER_E2E_SLO_MS, HEADER_TTFT_SLO_MS, event_has_token_text

CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
DEFAULT_TOKENIZER = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEFAULT_MODEL = "TinyLlama-1.1B-Chat-v1.0"
REQUEST_TIMEOUT_S = 120.0


@dataclass(frozen=True)
class ReplayRequest:
    request_id: str
    arrival_s: float
    model: str
    prompt: str
    expected_output_tokens: int
    ttft_slo_ms: float
    e2e_slo_ms: float


@dataclass(frozen=True)
class ReplayResult:
    request_id: str
    started_at_s: float | None
    first_token_at_s: float | None
    completed_at_s: float | None
    client_ttft_ms: float | None
    client_e2e_ms: float | None
    status: int | None
    success: bool
    body_bytes: int
    error: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a deterministic open-loop replay against the scheduler.")
    parser.add_argument("--scheduler-url", required=True, help="Scheduler base URL, for example http://127.0.0.1:8000")
    parser.add_argument("--output-json", default=None, help="Optional path for the result JSON.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Served model name sent to the scheduler.")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help="Tokenizer used to synthesize prompt text.")
    parser.add_argument("--num-prompts", type=int, default=100)
    parser.add_argument("--prompt-tokens", type=int, default=320)
    parser.add_argument("--expected-output-tokens", type=int, default=320)
    parser.add_argument("--ttft-slo-min-ms", type=float, default=400.0)
    parser.add_argument("--ttft-slo-max-ms", type=float, default=800.0)
    parser.add_argument("--e2e-slo-min-ms", type=float, default=4000.0)
    parser.add_argument("--e2e-slo-max-ms", type=float, default=10000.0)
    parser.add_argument("--request-rate", type=float, required=True, help="Mean request rate in requests per second.")
    parser.add_argument("--burstiness", type=float, default=1.0, help="Arrival burstiness. 1.0 is Poisson, smaller is burstier, larger is smoother.")
    parser.add_argument("--seed", type=int, default=7, help="Seed for prompt generation, SLO sampling, and arrival generation.")
    return parser.parse_args()


def load_tokenizer(tokenizer_name_or_path: str) -> Any:
    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Replay generation requires transformers. Run it with a Python environment that has transformers installed."
        ) from exc
    return AutoTokenizer.from_pretrained(tokenizer_name_or_path, use_fast=True)


def build_prompts(
    *,
    tokenizer: Any,
    prompt_count: int,
    prompt_tokens: int,
    seed: int,
) -> list[str]:
    if prompt_count <= 0:
        raise ValueError("num-prompts must be > 0")
    if prompt_tokens <= 0:
        raise ValueError("prompt-tokens must be > 0")

    rng = random.Random(seed)
    special_ids = set(int(value) for value in getattr(tokenizer, "all_special_ids", []) or [])
    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or 0)
    token_ids = [token_id for token_id in range(vocab_size) if token_id not in special_ids]
    if not token_ids:
        raise RuntimeError("Tokenizer has no non-special token ids to sample from")

    def synthesize_prompt() -> str:
        """
        This function decodes random token IDs into real text, then re-encodes that text to make sure the actual prompt we send tokenizes 
        to exactly the requested number of tokens.
        """
        for _ in range(32):
            sampled_ids = [token_ids[rng.randrange(len(token_ids))] for _ in range(prompt_tokens * 2)]
            canonical_ids = tokenizer.encode(
                tokenizer.decode(sampled_ids, clean_up_tokenization_spaces=False),
                add_special_tokens=False,
            )
            if len(canonical_ids) < prompt_tokens:
                continue
            prompt_text = tokenizer.decode(canonical_ids[:prompt_tokens], clean_up_tokenization_spaces=False)
            if len(tokenizer.encode(prompt_text, add_special_tokens=False)) == prompt_tokens:
                return prompt_text
        raise RuntimeError(f"Failed to synthesize a prompt with exactly {prompt_tokens} tokens")

    return [synthesize_prompt() for _ in range(prompt_count)]


def sample_uniform(count: int, minimum: float, maximum: float, seed: int) -> list[float]:
    if count <= 0:
        return []
    if minimum > maximum:
        raise ValueError("minimum must be <= maximum")
    rng = random.Random(seed)
    return [rng.uniform(minimum, maximum) for _ in range(count)]


def generate_prompts(args: argparse.Namespace) -> tuple[list[str], str, int, int]:
    prompt_count = require_positive_int(int(args.num_prompts), "num-prompts")
    prompt_tokens = require_positive_int(int(args.prompt_tokens), "prompt-tokens")
    tokenizer_name = str(args.tokenizer)
    prompts = build_prompts(
        tokenizer=load_tokenizer(tokenizer_name),
        prompt_count=prompt_count,
        prompt_tokens=prompt_tokens,
        seed=int(args.seed),
    )
    return prompts, tokenizer_name, prompt_count, prompt_tokens


def sample_request_slos(args: argparse.Namespace, prompt_count: int, seed: int) -> tuple[list[float], list[float]]:
    return (
        sample_uniform(
            prompt_count,
            float(args.ttft_slo_min_ms),
            float(args.ttft_slo_max_ms),
            seed + 1,
        ),
        sample_uniform(
            prompt_count,
            float(args.e2e_slo_min_ms),
            float(args.e2e_slo_max_ms),
            seed + 2,
        ),
    )


def build_request_generation_metadata(
    args: argparse.Namespace,
    *,
    tokenizer_name: str,
    prompt_count: int,
    prompt_tokens: int,
    expected_output_tokens: int,
    seed: int,
) -> dict[str, Any]:
    return {
        "model": str(args.model),
        "tokenizer": tokenizer_name,
        "num_prompts": prompt_count,
        "prompt_tokens": prompt_tokens,
        "expected_output_tokens": expected_output_tokens,
        "ttft_slo_min_ms": float(args.ttft_slo_min_ms),
        "ttft_slo_max_ms": float(args.ttft_slo_max_ms),
        "e2e_slo_min_ms": float(args.e2e_slo_min_ms),
        "e2e_slo_max_ms": float(args.e2e_slo_max_ms),
        "seed": seed,
    }


def build_requests(args: argparse.Namespace) -> tuple[list[ReplayRequest], dict[str, Any], dict[str, Any]]:
    seed = int(args.seed)
    expected_output_tokens = require_positive_int(int(args.expected_output_tokens), "expected-output-tokens")
    prompts, tokenizer_name, prompt_count, prompt_tokens = generate_prompts(args)
    ttft_slos_ms, e2e_slos_ms = sample_request_slos(args, prompt_count, seed)

    arrivals, arrival_schedule_metadata = build_request_arrivals(
        request_count=prompt_count,
        request_rate=float(args.request_rate),
        burstiness=float(args.burstiness),
        seed=seed + 3,
    )
    requests = [
        ReplayRequest(
            request_id=f"request-{index + 1}",
            arrival_s=arrival_s,
            model=str(args.model),
            prompt=prompt,
            expected_output_tokens=expected_output_tokens,
            ttft_slo_ms=ttft_slo_ms,
            e2e_slo_ms=e2e_slo_ms,
        )
        for index, (prompt, ttft_slo_ms, e2e_slo_ms, arrival_s) in enumerate(
            zip(prompts, ttft_slos_ms, e2e_slos_ms, arrivals, strict=True)
        )
    ]
    return (
        requests,
        build_request_generation_metadata(
            args,
            tokenizer_name=tokenizer_name,
            prompt_count=prompt_count,
            prompt_tokens=prompt_tokens,
            expected_output_tokens=expected_output_tokens,
            seed=seed,
        ),
        arrival_schedule_metadata,
    )


def request_headers(request: ReplayRequest) -> dict[str, str]:
    return {
        "content-type": "application/json",
        HEADER_TTFT_SLO_MS: f"{request.ttft_slo_ms:.6f}",
        HEADER_E2E_SLO_MS: f"{request.e2e_slo_ms:.6f}",
    }


def request_body(request: ReplayRequest) -> dict[str, Any]:
    return {
        "model": request.model,
        "stream": True,
        "messages": [{"role": "user", "content": request.prompt}],
        "max_tokens": request.expected_output_tokens,
    }


async def read_stream(response: Any) -> tuple[float | None, int]:
    first_token_at: float | None = None
    body_bytes = 0
    buffered = ""
    async for chunk in response.content.iter_any():
        if not chunk:
            continue
        body_bytes += len(chunk)
        buffered += chunk.decode("utf-8", errors="replace")
        while "\n\n" in buffered:
            event_text, buffered = buffered.split("\n\n", 1)
            if first_token_at is None and event_has_token_text(event_text):
                first_token_at = monotonic()
    if first_token_at is None and buffered and event_has_token_text(buffered):
        first_token_at = monotonic()
    return first_token_at, body_bytes


async def run_request(
    *,
    session: ClientSession,
    scheduler_url: str,
    request: ReplayRequest,
    replay_started_at: float,
) -> ReplayResult:
    started_at = monotonic()
    status: int | None = None
    completed_at: float | None = None
    first_token_at: float | None = None
    body_bytes = 0
    error: str | None = None

    try:
        async with session.post(
            f"{scheduler_url.rstrip('/')}{CHAT_COMPLETIONS_PATH}",
            headers=request_headers(request),
            json=request_body(request),
        ) as response:
            status = response.status
            first_token_at, body_bytes = await read_stream(response)
            completed_at = monotonic()
    except asyncio.TimeoutError:
        completed_at = monotonic()
        error = f"timed out after {REQUEST_TIMEOUT_S:.1f}s"
    except Exception as exc:
        completed_at = monotonic()
        error = str(exc)

    client_ttft_ms = None
    if isinstance(first_token_at, float):
        client_ttft_ms = max(0.0, (first_token_at - started_at) * 1000.0)
    client_e2e_ms = None
    if isinstance(completed_at, float):
        client_e2e_ms = max(0.0, (completed_at - started_at) * 1000.0)

    return ReplayResult(
        request_id=request.request_id,
        started_at_s=max(0.0, started_at - replay_started_at),
        first_token_at_s=max(0.0, first_token_at - replay_started_at) if isinstance(first_token_at, float) else None,
        completed_at_s=max(0.0, completed_at - replay_started_at) if isinstance(completed_at, float) else None,
        client_ttft_ms=client_ttft_ms,
        client_e2e_ms=client_e2e_ms,
        status=status,
        success=error is None and isinstance(status, int) and 200 <= status < 300,
        body_bytes=body_bytes,
        error=error,
    )


def request_timed_out(result: ReplayResult) -> bool:
    return result.error == f"timed out after {REQUEST_TIMEOUT_S:.1f}s"


def observed_slo_met(request: ReplayRequest, result: ReplayResult) -> bool:
    if not result.success:
        return False
    if not isinstance(result.client_ttft_ms, float) or not isinstance(result.client_e2e_ms, float):
        return False
    return result.client_ttft_ms <= request.ttft_slo_ms and result.client_e2e_ms <= request.e2e_slo_ms


def build_summary(
    *,
    requests: list[ReplayRequest],
    results: list[ReplayResult],
    replay_failure: dict[str, Any] | None,
) -> dict[str, Any]:
    results_by_id = {result.request_id: result for result in results}
    attempted_requests = [request for request in requests if request.request_id in results_by_id]
    observed_slo_values = [observed_slo_met(request, results_by_id[request.request_id]) for request in attempted_requests]
    ttft_values = [result.client_ttft_ms for result in results if isinstance(result.client_ttft_ms, float)]
    e2e_values = [result.client_e2e_ms for result in results if isinstance(result.client_e2e_ms, float)]
    return {
        "request_count": len(requests),
        "attempted_count": len(results),
        "not_started_count": len(requests) - len(results),
        "completed_count": sum(1 for result in results if result.success),
        "failed_count": sum(1 for result in results if not result.success),
        "client_ttft_p50_ms": percentile(ttft_values, 0.50),
        "client_ttft_p95_ms": percentile(ttft_values, 0.95),
        "client_e2e_p50_ms": percentile(e2e_values, 0.50),
        "client_e2e_p95_ms": percentile(e2e_values, 0.95),
        "observed_slo_met_count": sum(1 for value in observed_slo_values if value),
        "observed_slo_checked_count": len(observed_slo_values),
        "aborted": replay_failure is not None,
        "failure_reason": replay_failure["reason"] if replay_failure else None,
    }


def build_request_record(request: ReplayRequest, result: ReplayResult) -> dict[str, Any]:
    return {
        "request_id": request.request_id,
        "arrival_s": request.arrival_s,
        "ttft_slo_ms": request.ttft_slo_ms,
        "e2e_slo_ms": request.e2e_slo_ms,
        "model": request.model,
        "expected_output_tokens": request.expected_output_tokens,
        "prompt_chars": len(request.prompt),
        "prompt_preview": request.prompt[:96],
        "result": asdict(result),
        "observed_slo_met": observed_slo_met(request, result),
    }


async def produce_request_tasks(
    *,
    session: ClientSession,
    scheduler_url: str,
    requests: list[ReplayRequest],
) -> tuple[list[ReplayResult], dict[str, Any] | None]:
    def collect_completed_results(
        active_tasks: set[asyncio.Task[ReplayResult]],
        done_tasks: set[asyncio.Task[ReplayResult]],
        results: list[ReplayResult],
    ) -> ReplayResult | None:
        timed_out_result: ReplayResult | None = None
        for task in done_tasks:
            active_tasks.discard(task)
            result = task.result()
            results.append(result)
            if timed_out_result is None and request_timed_out(result):
                timed_out_result = result
        return timed_out_result

    replay_started_at = monotonic()
    results: list[ReplayResult] = []
    active_tasks: set[asyncio.Task[ReplayResult]] = set()
    next_request_index = 0
    while next_request_index < len(requests) or active_tasks:
        if next_request_index < len(requests):
            request = requests[next_request_index]
            delay_s = max(0.0, (replay_started_at + request.arrival_s) - monotonic())
            if active_tasks:
                done_tasks, _ = await asyncio.wait(active_tasks, timeout=delay_s, return_when=asyncio.FIRST_COMPLETED)
                if done_tasks:
                    timed_out_result = collect_completed_results(active_tasks, done_tasks, results)
                    if timed_out_result is not None:
                        break
                    continue
            elif delay_s > 0.0:
                await asyncio.sleep(delay_s)

            active_tasks.add(
                asyncio.create_task(
                    run_request(
                        session=session,
                        scheduler_url=scheduler_url,
                        request=request,
                        replay_started_at=replay_started_at,
                    )
                )
            )
            next_request_index += 1
            continue

        done_tasks, _ = await asyncio.wait(active_tasks, return_when=asyncio.FIRST_COMPLETED)
        timed_out_result = collect_completed_results(active_tasks, done_tasks, results)
        if timed_out_result is not None:
            break

    replay_failure: dict[str, Any] | None = None
    if active_tasks:
        for task in active_tasks:
            task.cancel()
        await asyncio.gather(*active_tasks, return_exceptions=True)

    timeout_results = [result for result in results if request_timed_out(result)]
    if timeout_results:
        replay_failure = {
            "reason": "request timed out",
            "timeout_s": REQUEST_TIMEOUT_S,
            "failed_request_id": timeout_results[0].request_id,
            "failed_after_attempted_count": len(results),
            "not_started_count": len(requests) - len(results),
        }

    return results, replay_failure


async def run_replay(args: argparse.Namespace) -> dict[str, Any]:
    requests, request_generation, arrival_schedule = build_requests(args)
    timeout = ClientTimeout(total=REQUEST_TIMEOUT_S)
    results: list[ReplayResult]
    async with ClientSession(timeout=timeout) as session:
        results, replay_failure = await produce_request_tasks(
            session=session,
            scheduler_url=args.scheduler_url,
            requests=requests,
        )
    results_by_id = {result.request_id: result for result in results}
    return {
        "scheduler_url": args.scheduler_url,
        "request_generation": request_generation,
        "arrival_schedule": arrival_schedule,
        "replay_failure": replay_failure,
        "summary": build_summary(
            requests=requests,
            results=results,
            replay_failure=replay_failure,
        ),
        "requests": [
            build_request_record(request, results_by_id[request.request_id])
            for request in requests
            if request.request_id in results_by_id
        ],
    }


def main() -> None:
    args = parse_args()
    payload = asyncio.run(run_replay(args))
    encoded = json.dumps(payload, indent=2, sort_keys=True)
    if args.output_json:
        output_path = Path(args.output_json).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
