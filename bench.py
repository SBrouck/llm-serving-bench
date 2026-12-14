"""Measure an OpenAI-compatible streaming endpoint at a fixed offered rate."""
import argparse
import concurrent.futures
import json
import math
import random
import time
import urllib.request


def request(url, model, rng_seed, scheduled, words, timeout):
    rng = random.Random(rng_seed)
    prompt = "Continue this fictional log in the same style:\n" + "\n".join(
        f"Event {i}: station {rng.randrange(10000)} reported {rng.randrange(1000)} units."
        for i in range(words)
    )
    body = dict(model=model, prompt=prompt, max_tokens=64, temperature=0,
                stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    first = usage = error = None
    finished = False
    try:
        remaining = scheduled + timeout - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("request expired before dispatch")
        with urllib.request.urlopen(req, timeout=remaining) as stream:
            for line in stream:
                now = time.monotonic()
                if now > scheduled + timeout:
                    raise TimeoutError("request exceeded deadline")
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    finished = True
                    break
                chunk = json.loads(payload)
                if chunk.get("error"):
                    raise ValueError("stream reported an error")
                usage = chunk.get("usage") or usage
                if first is None and any(choice.get("text") for choice in chunk["choices"]):
                    first = now - scheduled
        if not finished or first is None or not usage or usage.get("completion_tokens", 0) <= 0:
            raise ValueError("incomplete stream or missing token usage")
    except (OSError, ValueError, KeyError) as exc:
        error = type(exc).__name__
        usage = None
    return dict(seed=rng_seed, workload="long" if words > 8 else "short",
                ttft_s=first, latency_s=time.monotonic() - scheduled, usage=usage, error=error)


def p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1] if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--rps", type=float, required=True)
    parser.add_argument("--requests", type=int, default=128)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--ttft-slo", type=float, default=1)
    parser.add_argument("--latency-slo", type=float, default=6)
    parser.add_argument("--hourly-usd", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--simulated", action="store_true")
    args = parser.parse_args()
    for name in ("rps", "requests", "workers", "timeout", "ttft_slo", "latency_slo"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if args.hourly_usd is not None and (not math.isfinite(args.hourly_usd) or args.hourly_usd < 0):
        parser.error("--hourly-usd must be finite and nonnegative")

    warmup = request(args.url, args.model, -1, time.monotonic(), 8, args.timeout)
    if warmup["error"]:
        parser.error(f"warmup failed: {warmup['error']}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        start = time.monotonic()
        futures = []
        for i in range(args.requests):
            scheduled = start + i / args.rps
            time.sleep(max(0, scheduled - time.monotonic()))
            futures.append(pool.submit(request, args.url, args.model, args.seed + i,
                                       scheduled, 96 if i % 4 == 0 else 8, args.timeout))
        rows = [future.result() for future in futures]
        elapsed = max(args.requests / args.rps, time.monotonic() - start)

    ok = [row for row in rows if row["error"] is None]
    good = [row for row in ok if row["ttft_s"] <= args.ttft_slo
            and row["latency_s"] <= args.latency_slo]
    tokens = sum(row["usage"]["completion_tokens"] for row in ok)
    print(json.dumps(dict(config=vars(args), elapsed_s=elapsed, errors=len(rows) - len(ok),
                          slo_misses=len(rows) - len(good), goodput_rps=len(good) / elapsed,
                          output_tokens_per_s=tokens / elapsed,
                          ttft_p95_s=p95([row["ttft_s"] for row in ok]),
                          latency_p95_s=p95([row["latency_s"] for row in ok]),
                          estimated_usd_per_million_output_tokens=(
                              args.hourly_usd * elapsed / 3600 * 1e6 / tokens
                              if tokens and args.hourly_usd is not None else None),
                          requests=rows), indent=2))
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
