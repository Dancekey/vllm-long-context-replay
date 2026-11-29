"""Replay a fixed 5,492-request synthetic long-context workload against vLLM."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
import math
import os
from pathlib import Path
import random
import threading
import time
from urllib.parse import urlsplit

from workload import VOCAB_HIGH, VOCAB_LOW, materialize, shared_prefix_length


MANIFEST = Path(__file__).resolve().parent / "workloads" / "long-context-5492.json"
REQUEST_COUNT = 5492


def prepare_replay(manifest, args):
    mode = args.prefix_mode
    ratio = args.prefix_ratio if args.prefix_ratio is not None else manifest["synthetic_shared_prefix_ratio"]
    cap = args.prefix_cap if args.prefix_cap is not None else manifest["synthetic_prefix_cap_tokens"]
    groups = args.prefix_groups or manifest["prefix_groups"][mode]
    if mode == "cold":
        groups, ratio, cap = None, 0.0, 0

    arrival_rng = random.Random(args.arrival_seed)
    offset = 0.0
    requests = []
    schedule = []
    for index, original in enumerate(manifest["requests"]):
        prefix_len = shared_prefix_length(original["prompt_len"], ratio, cap)
        prefix_id = index % groups if groups and prefix_len else None
        row = {**original, "shared_prefix_tokens": prefix_len}
        if prefix_id is not None:
            row[f"{mode}_prefix_id"] = prefix_id
        requests.append(row)
        schedule.append({
            "request_id": row["request_id"],
            "prompt_len": row["prompt_len"],
            "output_len": row["output_len"],
            "prefix_id": prefix_id,
            "shared_prefix_tokens": prefix_len,
            "planned_offset_s": offset,
        })
        if args.pacing == "poisson":
            offset += arrival_rng.expovariate(args.qps)
        else:
            offset = (index + 1) / args.qps

    settings = {
        "workload": MANIFEST.name,
        "synthetic": {
            "input_lengths": manifest["synthetic_summary"],
            "input_tail_cap_tokens": manifest["synthetic_tail_cap_tokens"],
            "token_ids_and_order_seed": manifest["seed"],
            "prefix_mode": mode,
            "prefix_groups": groups,
            "prefix_ratio_cap": ratio,
            "prefix_token_cap": cap,
            "prefix_alignment_tokens": 512,
            "pacing": args.pacing,
            "target_qps": args.qps,
            "arrival_seed": args.arrival_seed if args.pacing == "poisson" else None,
            "client_generation": {"temperature": 0.0, "ignore_eos": True},
        },
        "planned_last_offset_s": schedule[-1]["planned_offset_s"],
    }
    return {**manifest, "requests": requests}, schedule, settings


def send_completion(plan, index, scheduled, args, endpoint, started, api_key):
    payload = materialize(plan, index, args.prefix_mode)
    payload.update(model=args.model, temperature=0.0, stream=True, ignore_eos=True,
                   stream_options={"include_usage": True})
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Connection": "close",
        "X-Request-Id": scheduled["request_id"],
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    connect = HTTPSConnection if endpoint.scheme == "https" else HTTPConnection
    connection = connect(endpoint.hostname, endpoint.port, timeout=args.timeout)
    sent = time.monotonic()
    first_token = None
    status = None
    prompt_tokens = generated_tokens = None
    done = False
    error = None
    try:
        connection.request("POST", endpoint.path, body=body, headers=headers)
        with connection.getresponse() as response:
            status = response.status
            if status != 200:
                details = response.read(400).decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {status}: {details}")
            for raw_line in response:
                if not raw_line.startswith(b"data:"):
                    continue
                data = raw_line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if not isinstance(event, dict):
                    raise ValueError("unexpected streaming event")
                if event.get("error"):
                    raise RuntimeError(str(event["error"])[:400])
                choices = event.get("choices") or []
                if first_token is None and any(choice.get("text") for choice in choices):
                    first_token = time.monotonic()
                usage = event.get("usage")
                if usage:
                    prompt_tokens = usage.get("prompt_tokens")
                    generated_tokens = usage.get("completion_tokens")
        if not done:
            raise RuntimeError("stream ended before [DONE]")
        if prompt_tokens != scheduled["prompt_len"] or generated_tokens != scheduled["output_len"]:
            raise RuntimeError(f"unexpected or missing token usage: input={prompt_tokens}, output={generated_tokens}")
    except (OSError, HTTPException, ValueError, RuntimeError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        connection.close()

    actual_offset = sent - started
    return {
        **scheduled,
        "http_start_offset_s": actual_offset,
        "client_delay_ms": (actual_offset - scheduled["planned_offset_s"]) * 1000,
        "status_code": status,
        "reported_prompt_tokens": prompt_tokens,
        "reported_output_tokens": generated_tokens,
        "ttft_ms": (first_token - sent) * 1000 if first_token is not None else None,
        "e2e_ms": (time.monotonic() - sent) * 1000,
        "success": error is None,
        "error": error,
    }


def run_load(plan, schedule, args, endpoint, output):
    api_key = os.environ.get("REPLAY_API_KEY")
    lock = threading.Lock()
    started = time.monotonic()

    def send_and_save(index, scheduled):
        result = send_completion(plan, index, scheduled, args, endpoint, started, api_key)
        with lock:
            output.write(json.dumps(result, separators=(",", ":")) + "\n")
        return result

    executor = ThreadPoolExecutor(max_workers=args.max_in_flight)
    try:
        futures = []
        for index, scheduled in enumerate(schedule):
            delay = started + scheduled["planned_offset_s"] - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            futures.append(executor.submit(send_and_save, index, scheduled))
        results = [future.result() for future in futures]
    finally:
        executor.shutdown(cancel_futures=True)

    successes = [row for row in results if row["success"]]
    ttfts = sorted(row["ttft_ms"] for row in successes if row["ttft_ms"] is not None)
    delays = sorted(row["client_delay_ms"] for row in results)
    elapsed = time.monotonic() - started
    return {
        "succeeded": len(successes),
        "failed": len(results) - len(successes),
        "wall_s": elapsed,
        "completed_success_rps": len(successes) / elapsed,
        "ttft_samples": len(ttfts),
        "ttft_p90_ms": ttfts[math.ceil(0.9 * len(ttfts)) - 1] if ttfts else None,
        "client_delay_p90_ms": delays[math.ceil(0.9 * len(delays)) - 1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="A new directory for the plan and results.")
    parser.add_argument("--qps", type=float, required=True, help="Synthetic target requests per second.")
    parser.add_argument("--pacing", choices=("fixed", "poisson"), default="fixed")
    parser.add_argument("--arrival-seed", type=int, default=20261120)
    parser.add_argument("--prefix-mode", choices=("cold", "hot", "rotate"), default="cold")
    parser.add_argument("--prefix-groups", type=int, help="Override the group count for hot or rotate.")
    parser.add_argument("--prefix-ratio", type=float, help="Upper fraction of prompt shared in hot or rotate.")
    parser.add_argument("--prefix-cap", type=int, help="Maximum shared tokens in hot or rotate.")
    parser.add_argument("--run", action="store_true", help="Actually send requests. Default only writes the plan.")
    parser.add_argument("--endpoint", help="Full HTTP(S) /v1/completions URL for --run.")
    parser.add_argument("--model", help="Served model name for --run.")
    parser.add_argument("--max-in-flight", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=180, help="Socket I/O timeout in seconds.")
    args = parser.parse_args()

    if not math.isfinite(args.qps) or args.qps <= 0:
        parser.error("--qps must be finite and positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.max_in_flight < 1:
        parser.error("--timeout and --max-in-flight must be positive, and --timeout must be finite")
    overrides = (args.prefix_groups, args.prefix_ratio, args.prefix_cap)
    if args.prefix_mode == "cold" and any(value is not None for value in overrides):
        parser.error("prefix options apply to hot and rotate only")
    if args.prefix_groups is not None and not 1 <= args.prefix_groups <= VOCAB_HIGH - VOCAB_LOW + 1:
        parser.error("--prefix-groups is outside the synthetic vocabulary range")
    if args.prefix_ratio is not None and not 0 <= args.prefix_ratio < 1:
        parser.error("--prefix-ratio must be in [0, 1)")
    if args.prefix_cap is not None and args.prefix_cap < 0:
        parser.error("--prefix-cap must be nonnegative")

    try:
        endpoint = urlsplit(args.endpoint or "")
        port = endpoint.port
    except ValueError as exc:
        parser.error(f"invalid --endpoint: {exc}")
    if args.run and (
        not args.model or endpoint.scheme not in ("http", "https") or not endpoint.hostname
        or not endpoint.path.endswith("/v1/completions") or endpoint.username is not None
        or port == 0 or endpoint.query or endpoint.fragment
    ):
        parser.error("--run requires --model and an HTTP(S) --endpoint ending in /v1/completions")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if len(manifest["requests"]) != REQUEST_COUNT:
        parser.error(f"the fixed manifest must have {REQUEST_COUNT} requests")
    plan, schedule, settings = prepare_replay(manifest, args)
    settings["mode"] = "send" if args.run else "offline"
    settings["requests"] = len(schedule)
    if args.run:
        settings.update(endpoint=args.endpoint, model=args.model, max_in_flight=args.max_in_flight,
                        io_timeout_s=args.timeout)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / "plan.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    with (args.out_dir / "schedule.jsonl").open("w", encoding="utf-8") as output:
        for row in schedule:
            output.write(json.dumps(row, separators=(",", ":")) + "\n")

    if not args.run:
        print(f"Offline plan: {len(schedule)} requests in {args.out_dir}")
        return 0
    with (args.out_dir / "requests.jsonl").open("w", encoding="utf-8", buffering=1) as output:
        summary = run_load(plan, schedule, args, endpoint, output)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return int(summary["failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
