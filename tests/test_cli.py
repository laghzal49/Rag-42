"""Exercise the documented offline index/search entry points."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_lexical_corpus_round_trip(self) -> None:
        env = dict(os.environ)
        paths = [str(ROOT)]
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(paths)
        with tempfile.TemporaryDirectory() as cwd:
            subprocess.run(
                [sys.executable, "-m", "src", "index",
                 "--data_path", str(ROOT / "mini_corpus"), "--lexical"],
                cwd=cwd, env=env, capture_output=True, check=True, timeout=15,
            )
            result = subprocess.run(
                [sys.executable, "-m", "src", "search", "python", "--k", "1"],
                cwd=cwd, env=env, capture_output=True, check=True, timeout=15,
                text=True,
            )
        self.assertIn("1. doc1.txt", result.stdout)
        self.assertIn("Characters: 0-65", result.stdout)
