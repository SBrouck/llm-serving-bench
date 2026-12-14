# LLM serving on a single H200

For Qwen3-0.6B on one H200, a 2,048-token scheduler budget sustained **192 offered requests/s** in all five one-minute confirmation runs. All 57,600 requests at that setting met both objectives. At 256 requests/s, two of five runs passed. With a 512-token budget, all five runs passed at 128 requests/s and none passed at 192.

| Scheduler token budget | Offered req/s | Passing runs | First visible text p95 | End-to-end p95 |
|---:|---:|---:|---:|---:|
| 512 | 128 | 5/5 | 27 ms | 254 ms |
| 512 | 192 | 0/5 | 3,474 ms | 3,768 ms |
| 2,048 | 192 | 5/5 | 35 ms | 690 ms |
| 2,048 | 256 | 2/5 | 1,662 ms | 2,506 ms |

Each latency entry is the median of five run-level p95s. A run passed when at least 95% of requests received text within one second and finished within six seconds, with p99 client dispatch delay below 50 ms. Errors count as misses. At 192 req/s with the larger budget, median output throughput was 12,238 tokens/s, equivalent to $0.113 per million output tokens during the measurement window at $5/hour.

![H200 goodput and client dispatch delay versus offered request rate](results/h200-capacity.png)

Circles show exploratory measurements, and crosses show confirmation runs. The 512-token sweep at 256 req/s exceeded the client-delay limit. The comparison at 192 req/s passed the client-delay check in every confirmation run.

The sweep and midpoint search used fixed arrivals and one long prompt for every three short prompts. Confirmation used five paired prompt seeds, alternating server order. Results cover these one-minute windows on a single allocation. The fixed prompt mix cannot isolate how much delay long requests cause for short requests. Production bursts, longer runs and rates between the tested points remain unmeasured.

Run `python3 capacity/gpu.py` in the H200 image described below to repeat the campaign. It requires aiohttp and emits one JSON summary prefixed with `CAPACITY` per measurement. [Measurement summaries](results/h200-capacity.json) · [Hugging Face job](https://huggingface.co/jobs/sachabrouck/6b1feca483f78225c4a69991)

## Initial pilot

At 4 requests per second, both vLLM batching configurations served every request within the latency objectives. The workload used Qwen3-0.6B, 128 requests per configuration, a fixed arrival schedule, and three short prompts for each long prompt. Each request generated 64 tokens. Both configurations delivered 256 output tokens/s.

| Token budget per batch | First visible text p95 | End-to-end p95 | Requests/s within objectives |
|---:|---:|---:|---:|
| 512 | 18.4 ms | 188.0 ms | 4.0 |
| 2048 | 17.9 ms | 182.8 ms | 4.0 |

Requests met both objectives when the first text arrived within one second and the full response within six seconds of scheduled arrival. The client includes local queueing in both measurements. The per-request records include token counts, prompt class and timing. [Pilot results](results/h200-pilot.json)

This pilot measured one offered rate and one seed, with the 512-token budget first. The latency difference needs repeated measurements. The capacity sweep above extends this pilot.

## Reproduction

Run the protocol check with `python3 smoke.py`. To repeat the GPU pilot, use one NVIDIA H200 and the amd64 image `vllm/vllm-openai@sha256:df2607b26bdda2875de4832f4d08da0055b4b6e3570347f3a849bcc652771dd6` (vLLM 0.10.2). From the repository directory inside the container, run:

```sh
GPU_HOURLY_USD=4.99998 python3 gpu.py > pilot.log
```

The runner pins the model revision, disables prefix caching, starts each configuration on loopback and sends a warm-up before measurement. Lines beginning with `SERVING_ROW` hold individual request records and `SERVING_RESULT` holds each summary. Cost estimates cover only the measurement window. The synthetic workload requires no API key.
