import json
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
for budget in (512, 2048):
    command = ["vllm", "serve", model, "--revision", revision, "--host", "127.0.0.1",
               "--port", port, "--max-model-len", "4096", "--no-enable-prefix-caching",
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
            report = subprocess.check_output([
                sys.executable, str(Path(__file__).with_name("bench.py")),
                "--url", f"{url}/v1/completions", "--rps", "4", "--requests", "128",
                "--hourly-usd", os.environ["GPU_HOURLY_USD"],
            ], timeout=90, text=True)
            data = json.loads(report)
            data.update(model_revision=revision, batching_tokens=budget, vllm_version=__version__)
            rows = data.pop("requests")
            for row in rows:
                print(f"SERVING_ROW {budget} " + json.dumps(row, separators=(",", ":")), flush=True)
            print("SERVING_RESULT " + json.dumps(data, separators=(",", ":")), flush=True)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
