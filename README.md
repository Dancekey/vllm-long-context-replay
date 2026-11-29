# vLLM long-context replay

A Python 3.10+ load generator for comparing inference serving configurations with a fixed synthetic long-context workload. It uses the standard library and can generate a full send schedule offline.

## Workload

The bundled manifest fixes the order and input lengths of **5,492 requests**. It has a mean input length of about **59.8K tokens**, a P90 of **143.5K tokens**, and **22 requests above 500K tokens**. The longest input is 593,344 tokens. Every request asks for one output token, which makes this a prefill-oriented workload. The manifest stores lengths and seeds, and the runner generates token IDs as it sends each request.

All inputs, output limits, cache prefix patterns, and send schedules in this repository are synthetic. The prefix pattern and arrival schedule can be changed independently while keeping each request's length and position fixed.

| Option | Behavior |
| --- | --- |
| `--prefix-mode cold` | Each request starts with a different token ID |
| `--prefix-mode hot` / `rotate` | Share prefixes in 4 or 128 groups by default. Use `--prefix-groups`, `--prefix-ratio`, and `--prefix-cap` to override group count, fraction, and token cap |
| `--qps` | Required synthetic request rate in requests per second |
| `--pacing fixed` / `poisson` | Use fixed or exponentially distributed interarrival intervals. Set `--arrival-seed` to repeat a Poisson schedule |

The default shared prefix is capped at 70% of the prompt and 65,536 tokens, rounded down to a 512-token boundary. Prefix sharing controls the tokens sent by the client. Actual cache hits depend on server state and configuration.

## Generate a plan offline

Run from the repository root. Pass a new output directory for each run. The QPS values below are examples.

```bash
python -B replay.py --qps 2 --pacing fixed --prefix-mode cold --out-dir runs/cold-plan
python -B replay.py --qps 2 --pacing fixed --prefix-mode rotate --out-dir runs/rotate-plan
```

The runner writes `plan.json` and `schedule.jsonl`. These commands work without a server or accelerator.

## Send requests

Supply the full `/v1/completions` URL and the served model name. The endpoint needs to accept integer prompt token IDs and return a streaming completion with usage counters. The model must support token IDs 4,000–11,999 and a context of at least 593,345 tokens for the full manifest. If the endpoint requires authentication, set `REPLAY_API_KEY` in the client environment.

```bash
python -B replay.py --run \
  --endpoint http://localhost:8000/v1/completions --model your-served-model \
  --qps 2 --pacing fixed --prefix-mode rotate --max-in-flight 32 \
  --out-dir runs/rotate-live
```

Live runs also write `requests.jsonl` and `summary.json`. The client checks reported token counts and records HTTP errors or interrupted streams. A failed request produces a nonzero exit code after the run. TTFT is measured from the start of the HTTP request to the first nonempty response text. `client_delay_ms` tracks the difference between the scheduled time and the HTTP start, including local prompt preparation and any wait for a worker thread.
