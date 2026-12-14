"""Exercise the streaming protocol and metrics against a local test endpoint."""
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["stream_options"]["include_usage"] and self.path == "/v1/completions"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b'data: {"choices":[{"text":"event"}]}\n\n')
        if self.server.fail_long and len(body["prompt"]) > 1000:
            return
        self.wfile.write(b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\n'
                         b'data: [DONE]\n\n')

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            server.fail_long = False
            cmd = [sys.executable, str(Path(__file__).with_name("bench.py")),
                   "--url", f"http://127.0.0.1:{server.server_port}/v1/completions",
                   "--rps", "20", "--requests", "8", "--hourly-usd", "1", "--simulated"]
            first = json.loads(subprocess.check_output(cmd, timeout=10))
            assert first["errors"] == first["slo_misses"] == 0
            assert 0 < first["ttft_p95_s"] <= first["latency_p95_s"]
            assert first["estimated_usd_per_million_output_tokens"] > 0
            server.fail_long = True
            second = json.loads(subprocess.check_output(cmd, timeout=10))
            assert second["errors"] == second["slo_misses"] == 2
            assert {row["workload"] for row in second["requests"] if row["error"]} == {"long"}
            print("PASS: complete streams, truncated streams, latency, goodput and cost")
        finally:
            server.shutdown()
            thread.join()
