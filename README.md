# SLO-Aware Scheduler

## Install

In a fresh virtual env.:

```bash
source .venv/bin/activate
pip install -e .
```

## Run vLLM

```bash
vllm serve TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --host 127.0.0.1 \
  --port 8001 \
  --served-model-name TinyLlama-1.1B-Chat-v1.0 \
  --gpu-memory-utilization 0.6 \
  --max-model-len 1024 \
  --enforce-eager
```

## Run Annealing Policy

```bash
slo-aware-scheduler \
  --backend-url http://127.0.0.1:8001 \
  --port 8000 \
  --policy anneal
```

## Run AIMD Policy

```bash
slo-aware-scheduler \
  --backend-url http://127.0.0.1:8001 \
  --port 8000 \
  --policy aimd
```

## Run Replay

```bash
slo-aware-scheduler-replay \
  --scheduler-url http://127.0.0.1:8000 \
  --num-prompts 500 \
  --prompt-tokens 320 \
  --expected-output-tokens 320 \
  --request-rate 6 \
  --burstiness 1.0 \
  --output-json experiments/.out/replay_result.json
```
