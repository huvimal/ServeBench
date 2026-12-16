"""Stands in for llama-server in the tests: same options, same answer format, no model."""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

options = dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
if "broken" in options["-m"]:
    sys.exit("cannot load model")
slots, cached = threading.Semaphore(int(options["-np"])), [""]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.send({"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        system = body["messages"][0]["content"]
        with slots:
            time.sleep(0.02)
        known = body["cache_prompt"] and cached[0] == system
        cached[0] = system
        self.send({"choices": [{"message": {"content": "Weather: hôm nay"}}], "timings": {"prompt_n": 10 if known else 300, "prompt_per_second": 100.0, "predicted_n": body["max_tokens"], "predicted_per_second": 20.0}})


ThreadingHTTPServer((options["--host"], int(options["--port"])), Handler).serve_forever()
