import asyncio
import json
import math
import random
import time

import aiohttp


def percentile(values, q=.95):
    return sorted(values)[math.ceil(len(values)*q)-1] if values else None


async def point(rate, seed, seconds=60):
    rows = []
    loop = asyncio.get_running_loop()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=15)) as session:
        async def send(index, scheduled):
            rng = random.Random(seed + index)
            long = index % 4 == 0
            prompt = "Continue this fictional log in the same style:\n" + "\n".join(
                f"Event {i}: station {rng.randrange(10000)} reported {rng.randrange(1000)} units."
                for i in range(96 if long else 8))
            body = dict(model="Qwen/Qwen3-0.6B", prompt=prompt, max_tokens=64, temperature=0,
                        stream=True, stream_options={"include_usage": True})
            first = None
            tokens = 0
            done = False
            lag = loop.time() - scheduled
            try:
                async with session.post("http://127.0.0.1:18347/v1/completions", json=body) as response:
                    response.raise_for_status()
                    async for line in response.content:
                        if not line.startswith(b"data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == b"[DONE]":
                            done = True
                            break
                        event = json.loads(payload)
                        if event.get("usage"):
                            tokens = event["usage"]["completion_tokens"]
                        if first is None and any(c.get("text") for c in event["choices"]):
                            first = loop.time() - scheduled
            except (aiohttp.ClientError, TimeoutError):
                pass
            rows.append((long, lag, first, loop.time()-scheduled, tokens, done and first is not None and tokens > 0))

        await send(0, loop.time())
        assert rows.pop()[-1], "warmup failed"
        start = loop.time()
        tasks = []
        for i in range(rate*seconds):
            scheduled = start + i/rate
            await asyncio.sleep(max(0, scheduled-loop.time()))
            tasks.append(asyncio.create_task(send(i, scheduled)))
        await asyncio.gather(*tasks)
        elapsed = max(seconds, loop.time()-start)
    ok = [r for r in rows if r[-1]]
    good = sum(r[2] <= 1 and r[3] <= 6 for r in ok)
    return dict(rate=rate, seed=seed, n=len(rows), errors=len(rows)-len(ok), elapsed=elapsed,
                good=good, goodput=good/elapsed, tokens_s=sum(r[4] for r in ok)/elapsed,
                lag95=percentile([r[1] for r in rows]), lag99=percentile([r[1] for r in rows],.99),
                ttft95=percentile([r[2] for r in ok]), latency95=percentile([r[3] for r in ok]),
                short_ttft95=percentile([r[2] for r in ok if not r[0]]),
                long_ttft95=percentile([r[2] for r in ok if r[0]]))
