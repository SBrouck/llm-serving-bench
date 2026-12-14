# LLM serving on a single H200

At 4 requests per second, both vLLM batching configurations served every request within the latency objectives. The workload used Qwen3-0.6B, 128 requests per configuration, a fixed arrival schedule, and three short prompts for each long prompt. Each request generated 64 tokens. Both configurations delivered 256 output tokens/s.

| Token budget per batch | First visible text p95 | End-to-end p95 | Requests/s within objectives |
|---:|---:|---:|---:|
| 512 | 18.4 ms | 188.0 ms | 4.0 |
| 2048 | 17.9 ms | 182.8 ms | 4.0 |

Requests met both objectives when the first text arrived within one second and the full response within six seconds of scheduled arrival. The client includes local queueing in both measurements. The per-request records include token counts, prompt class and timing. [Pilot results](results/h200-pilot.json)

This pilot measured one offered rate and one seed, with the 512-token budget first. The latency difference needs repeated measurements. Finding the maximum sustainable rate and quantifying interference between short and long requests require further experiments.

## Reproduction

Run the protocol check with `python3 smoke.py`. To repeat the GPU pilot, use one NVIDIA H200 and the amd64 image `vllm/vllm-openai@sha256:df2607b26bdda2875de4832f4d08da0055b4b6e3570347f3a849bcc652771dd6` (vLLM 0.10.2). From the repository directory inside the container, run:

```sh
GPU_HOURLY_USD=4.99998 python3 gpu.py > pilot.log
```

The runner pins the model revision, disables prefix caching, starts each configuration on loopback and sends a warm-up before measurement. Lines beginning with `SERVING_ROW` hold individual request records and `SERVING_RESULT` holds each summary. Cost estimates cover only the measurement window. The synthetic workload requires no API key.
