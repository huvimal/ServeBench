"""Start and stop llama-server, and talk to it. Standard library only."""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


class Server:
    """with Server("model.gguf", slots=4) as s: s.ask("...")"""

    def __init__(self, model, slots=1, context=2048, port=8099, binary=None, threads=None):
        self.url = f"http://127.0.0.1:{port}"
        self.command = [binary or os.environ.get("LLAMA_SERVER", "llama-server"), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-np", str(slots),
                        "-c", str(context * slots), "-t", str(threads or os.cpu_count())]
        self.log, self.process = Path(f"llama-server-{port}.log"), None

    def __enter__(self):
        started = time.perf_counter()
        with self.log.open("w") as log:
            self.process = subprocess.Popen(self.command, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                if self.process.poll() is not None:
                    raise RuntimeError("llama-server stopped:\n" + self.log.read_text(errors="replace")[-2000:])
                try:
                    with urllib.request.urlopen(self.url + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:  # 503 while the model loads
                    pass
                if time.perf_counter() - started > 180:
                    raise RuntimeError("llama-server did not become ready")
                time.sleep(0.2)
        except BaseException:
            self.__exit__()
            raise
        self.load_seconds = time.perf_counter() - started
        return self

    def __exit__(self, *_):
        self.process.terminate()
        try:
            self.process.wait(15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def peak_memory(self) -> float:
        """Highest resident memory so far in MiB (Linux). Includes the model file pages that were read."""
        for line in Path(f"/proc/{self.process.pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
        return float("nan")

    def ask(self, text, system="", tokens=64, cache=True, fixed_length=False) -> dict:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
        body = {"messages": messages, "temperature": 0, "max_tokens": tokens, "cache_prompt": cache, "ignore_eos": fixed_length}
        request = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=900) as response:
            answer = json.loads(response.read())
        return {"text": answer["choices"][0]["message"]["content"] or "", "seconds": time.perf_counter() - started, **answer["timings"]}
