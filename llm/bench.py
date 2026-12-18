"""Three questions about serving a language model on a CPU.

python -m llm.bench quantisation model-q8.gguf model-q4.gguf ...   smaller weights: how much faster, how much worse?
python -m llm.bench prefix model.gguf                              reusing a shared prompt: how much waiting does it save?
python -m llm.bench parallel model.gguf                            answering several requests together: what does it cost each one?
"""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .server import Server

DATA = Path(__file__).with_name("data")
WRITE = ["Giải thích vì sao bầu trời có màu xanh.", "Viết email xin nghỉ phép hai ngày.", "Kể ba cách tiết kiệm điện trong gia đình.", "So sánh xe máy và xe buýt khi đi làm.",
         "Hướng dẫn nấu canh chua cá.", "Vì sao cần sao lưu dữ liệu?", "Giới thiệu thành phố Huế cho khách du lịch.", "Lập kế hoạch học Python trong một tháng."]


def intents():
    rows = [json.loads(line) for line in (DATA / "intent.jsonl").read_text(encoding="utf-8").splitlines()]
    prompt = (DATA / "intent.txt").read_text(encoding="utf-8").strip()
    return prompt, [(r["input"], r["checks"]["equals"]) for r in rows], set(re.findall(r"^- (\w+)", prompt, re.M))


def label(text: str, allowed: set[str]) -> str | None:
    """The first word of the answer that is one of the classes."""
    return next((w for w in re.findall(r"[a-z]+", text.lower()) if w in allowed), None)


def percentile(values, q: float) -> float:
    """Nearest-rank percentile: always a value that was really measured."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * q / 100) - 1)]


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1), *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def quantisation(files, start=Server):
    """Every file answers the same requests. The first file is the reference for agreement."""
    prompt, rows, allowed = intents()
    out, reference = [], None
    for file in files:
        with start(file) as server:
            server.ask(WRITE[0], tokens=8)
            runs = [server.ask(t, tokens=96, cache=False, fixed_length=True) for t in WRITE]
            reading = [server.ask(text, system=prompt, tokens=1, cache=False) for text, _ in rows[:8]]
            answers = [label(server.ask(text, system=prompt, tokens=8)["text"], allowed) for text, _ in rows]
            memory = server.peak_memory()
        reference = reference or answers
        right = sum(a == gold for a, (_, gold) in zip(answers, rows, strict=True))
        same = sum(a == b for a, b in zip(answers, reference, strict=True))
        lost = sum(b == g != a for a, b, (_, g) in zip(answers, reference, rows, strict=True))
        gained = sum(a == g != b for a, b, (_, g) in zip(answers, reference, rows, strict=True))
        out.append([Path(file).stem, f"{Path(file).stat().st_size / 2**20:.0f} MiB", f"{memory:.0f} MiB", f"{statistics.median(r['prompt_per_second'] for r in reading):.0f}",
                    f"{statistics.median(r['predicted_per_second'] for r in runs):.1f}", f"{right / len(rows):.1%}", f"{same / len(rows):.1%}", f"{lost} / {gained}"])
        print(json.dumps({"file": Path(file).stem, "speeds": [r["predicted_per_second"] for r in runs], "answers": answers}), file=sys.stderr, flush=True)
    return table(["Model file", "Size", "Peak memory", "Reading, tokens/s", "Writing, tokens/s", "Accuracy", "Same answer as the first", "Became wrong / right"], out)


def prefix(file, start=Server):
    """The same instructions in front of 30 different requests, with and without reuse of the computed prompt."""
    prompt, rows, _ = intents()
    out = []
    with start(file) as server:
        for name, cache in (("Computed again every time", False), ("Reused", True)):
            server.ask(rows[-1][0], system=prompt, tokens=1, cache=cache)
            runs = [server.ask(text, system=prompt, tokens=1, cache=cache) for text, _ in rows[:30]]
            waits = [r["seconds"] for r in runs]
            out.append([name, f"{statistics.median(r['prompt_n'] for r in runs):.0f}", f"{1000 * statistics.median(waits):.0f} ms", f"{1000 * percentile(waits, 95):.0f} ms"])
    return table(["Shared prompt", "Tokens computed per request", "Median wait for the first token", "p95"], out)


def parallel(file, start=Server, clients=8, requests=32, tokens=64):
    """Eight clients ask at the same time. Only the number of requests that the server works on together changes."""
    out = []
    for slots in (1, 2, 4, 8):
        with start(file, slots=slots, context=512) as server:
            server.ask(WRITE[0], tokens=8)
            jobs = [f"{WRITE[i % len(WRITE)]} (yêu cầu {i})" for i in range(requests)]
            started = time.perf_counter()
            with ThreadPoolExecutor(clients) as pool:
                runs = list(pool.map(lambda text, s=server: s.ask(text, tokens=tokens, cache=False, fixed_length=True), jobs))
            elapsed = time.perf_counter() - started
        waits = [r["seconds"] for r in runs]
        out.append([slots, f"{sum(r['predicted_n'] for r in runs) / elapsed:.1f}", f"{statistics.median(waits):.1f} s", f"{percentile(waits, 95):.1f} s", f"{statistics.median(r['predicted_per_second'] for r in runs):.1f}"])
    return table(["Requests together", "Total tokens/s", "Median time", "p95 time", "Tokens/s seen by one request"], out)


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("quantisation", "prefix", "parallel"):
        raise SystemExit(__doc__)
    kind, files = sys.argv[1], sys.argv[2:]
    print(quantisation(files) if kind == "quantisation" else {"prefix": prefix, "parallel": parallel}[kind](files[0]))


if __name__ == "__main__":
    main()
