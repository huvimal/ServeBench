import contextlib
import io
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm.bench import intents, label, parallel, percentile, prefix, quantisation
from llm.server import Server


class BenchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        program = self.folder / "llama-server"
        program.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{Path(__file__).with_name("fake_llama.py").resolve()}" "$@"\n')
        program.chmod(program.stat().st_mode | stat.S_IEXEC)
        self.model = self.folder / "small.gguf"
        self.model.write_bytes(b"x" * 2**20)
        here = os.getcwd()
        os.chdir(self.folder)
        self.addCleanup(os.chdir, here)
        change = patch.dict(os.environ, {"LLAMA_SERVER": str(program)})
        change.start()
        self.addCleanup(change.stop)

    def test_helpers(self):
        self.assertEqual(percentile(range(1, 21), 95), 19)
        self.assertEqual(percentile([5], 95), 5)
        self.assertEqual((label("Weather: x", {"weather"}), label("không", {"weather"})), ("weather", None))
        prompt, rows, allowed = intents()
        self.assertEqual((len(rows), len(allowed)), (300, 18))
        self.assertTrue({gold for _, gold in rows} <= allowed)

    def test_server_measures_memory_and_stops(self):
        with Server(self.model) as server:
            self.assertGreater(server.peak_memory(), 1)
            process = server.process
        self.assertIsNotNone(process.returncode)

    def test_a_model_that_does_not_load_is_reported_with_its_log(self):
        with self.assertRaisesRegex(RuntimeError, "cannot load model"):
            Server(self.folder / "broken.gguf").__enter__()

    def test_tables(self):
        with contextlib.redirect_stderr(io.StringIO()):
            text = quantisation([self.model, self.model])
        weather = sum(gold == "weather" for _, gold in intents()[1]) / 300
        self.assertIn("| small | 1 MiB |", text)
        self.assertIn(f"| {weather:.1%} | 100.0% | 0 / 0 |", text)
        lines = prefix(self.model).splitlines()
        self.assertIn("| 300 |", lines[2])
        self.assertIn("| 10 |", lines[3])

    def test_more_slots_raise_throughput(self):
        rows = [line.split("|") for line in parallel(self.model, requests=16).splitlines()[2:]]
        self.assertGreater(float(rows[-1][2]), float(rows[0][2]) * 2)


if __name__ == "__main__":
    unittest.main()
