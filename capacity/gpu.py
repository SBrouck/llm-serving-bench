import asyncio
import json
from contextlib import contextmanager
from load import point
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

from vllm import __version__

model = "Qwen/Qwen3-0.6B"
revision = "c1899de289a04d12100db370d81485cdf75e47ca"
port = "18347"
url = f"http://127.0.0.1:{port}"
print("SERVING_GPU " + subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
    text=True).strip(), flush=True)
@contextmanager
def serve(budget):
    command = ["vllm", "serve", model, "--revision", revision, "--host", "127.0.0.1",
               "--port", port, "--disable-log-requests", "--max-model-len", "4096", "--no-enable-prefix-caching",
               "--max-num-batched-tokens", str(budget)]
    with subprocess.Popen(command) as server:
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError(f"server exited: {server.returncode}")
                try:
                    with urlopen(f"{url}/health", timeout=1):
                        break
                except OSError:
                    time.sleep(2)
            else:
                raise TimeoutError("vLLM startup deadline exceeded")
            yield
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()

def measure(budget, rate, seed, phase):
    result = asyncio.run(point(rate, seed))
    result.update(budget=budget, phase=phase)
    print("CAPACITY " + json.dumps(result), flush=True)
    return result["good"] >= .95 * result["n"] and result["lag99"] < .05

bounds = {}
for budget in (512, 2048):
    low = 4
    with serve(budget):
        for high in (8, 16, 32, 64, 128, 256):
            if not measure(budget, high, 42, "sweep"):
                mid = (high + low) // 2
                if measure(budget, mid, 42, "refine"):
                    low = mid
                else:
                    high = mid
                break
            low = high
        bounds[budget] = (low, high)

for index in range(5):
    for budget in ((2048, 512) if index % 2 == 0 else (512, 2048)):
        with serve(budget):
            for rate in sorted(set(bounds[budget])):
                measure(budget, rate, 100000 * (index + 1), "confirm")
