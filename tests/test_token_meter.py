#!/usr/bin/env python3
"""Unit tests for the zero-dependency Antigravity native token_meter CLI."""

from __future__ import annotations

import ast
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import token_meter as meter


def _write_transcript(brain_dir: Path, session_id: str, records: list[dict]) -> Path:
    logs_dir = brain_dir / session_id / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / "transcript.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


class TestTokenMeter(unittest.TestCase):
    def test_pure_stdlib_only(self) -> None:
        src_path = REPO_ROOT / "token_meter.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        stdlib_mods = getattr(sys, "stdlib_module_names", set())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if stdlib_mods:
                        self.assertIn(top, stdlib_mods, f"Non-stdlib import: {top}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if stdlib_mods:
                    self.assertIn(top, stdlib_mods, f"Non-stdlib import: {top}")

    def test_native_metering_and_null_model(self) -> None:
        now = datetime.now(timezone.utc)
        ts1 = (now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        ts2 = (now - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with tempfile.TemporaryDirectory() as tmp:
            brain = Path(tmp)
            _write_transcript(
                brain,
                "11111111-aaaa-bbbb-cccc-000000000001",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": "<USER_REQUEST>\nSample task title\n</USER_REQUEST>",
                        "created_at": ts1,
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "source": "MODEL",
                        "model": "gemini-4-neon-high",
                        "input_tokens": 1000,
                        "cache_read_tokens": 9000,
                        "output_tokens": 250,
                        "tool_calls": [{"name": "read_file"}, {"name": "invoke_subagent"}],
                        "created_at": ts1,
                    },
                    {
                        "step_index": 2,
                        "type": "PLANNER_RESPONSE",
                        "source": "MODEL",
                        "model": None,
                        "input_tokens": 500,
                        "cache_read_tokens": 0,
                        "output_tokens": 100,
                        "tool_calls": [{"name": "run_command"}],
                        "created_at": ts2,
                    },
                ],
            )
            res = meter.analyze_session(brain / "11111111-aaaa-bbbb-cccc-000000000001")
            self.assertEqual(res["title"], "Sample task title")
            self.assertEqual(res["metered_steps"], 2)
            self.assertEqual(res["unmetered_steps"], 1)
            self.assertEqual(res["input_tokens"], 1500)
            self.assertEqual(res["cache_read_tokens"], 9000)
            self.assertEqual(res["output_tokens"], 350)
            self.assertAlmostEqual(res["cache_hit_pct"], 85.7, places=1)
            self.assertEqual(res["subagent_calls"], 1)
            self.assertIn("gemini-4-neon-high", res["models"])
            self.assertIn("unknown", res["models"])

    def test_legacy_unmetered_session_does_not_pollute_exact_sums(self) -> None:
        old_ts = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with tempfile.TemporaryDirectory() as tmp:
            brain = Path(tmp)
            _write_transcript(
                brain,
                "22222222-aaaa-bbbb-cccc-000000000002",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": "Legacy prompt body " * 10,
                        "created_at": old_ts,
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "source": "MODEL",
                        "content": "Legacy answer body " * 20,
                        "created_at": old_ts,
                    },
                ],
            )
            res = meter.analyze_session(brain / "22222222-aaaa-bbbb-cccc-000000000002")
            self.assertEqual(res["metered_steps"], 0)
            self.assertEqual(res["input_tokens"], 0)
            self.assertEqual(res["output_tokens"], 0)
            self.assertGreater(res["estimated_tokens_approx"], 0)

    def test_cli_days_all_prefix_and_no_titles(self) -> None:
        now = datetime.now(timezone.utc)
        recent_ts = (now - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        old_ts = (now - timedelta(days=20)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with tempfile.TemporaryDirectory() as tmp:
            brain = Path(tmp)
            _write_transcript(
                brain,
                "aaaa1111-0000-0000-0000-000000000001",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": "<USER_REQUEST>\nSecret Recent Prompt\n</USER_REQUEST>",
                        "created_at": recent_ts,
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "source": "MODEL",
                        "model": "gemini-4-hydrogen",
                        "input_tokens": 200,
                        "cache_read_tokens": 800,
                        "output_tokens": 50,
                        "created_at": recent_ts,
                    },
                ],
            )
            _write_transcript(
                brain,
                "bbbb2222-0000-0000-0000-000000000002",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": "<USER_REQUEST>\nOlder Prompt\n</USER_REQUEST>",
                        "created_at": old_ts,
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "source": "MODEL",
                        "model": "gemini-4-carbon-medium",
                        "input_tokens": 900,
                        "cache_read_tokens": 100,
                        "output_tokens": 300,
                        "created_at": old_ts,
                    },
                ],
            )

            buf_7 = io.StringIO()
            with redirect_stdout(buf_7):
                rc_7 = meter.main(["--dir", str(brain), "--days", "7", "--no-titles", "--json"])
            self.assertEqual(rc_7, 0)
            p7 = json.loads(buf_7.getvalue())
            self.assertEqual(p7["sessions_scanned"], 1)
            self.assertEqual(p7["input_tokens"], 200)
            self.assertEqual(p7["sessions"][0]["title"], "")

            buf_all = io.StringIO()
            with redirect_stdout(buf_all):
                rc_all = meter.main(["--dir", str(brain), "--all", "--json"])
            self.assertEqual(rc_all, 0)
            pall = json.loads(buf_all.getvalue())
            self.assertEqual(pall["sessions_scanned"], 2)
            self.assertEqual(pall["input_tokens"], 1100)

            buf_sess = io.StringIO()
            with redirect_stdout(buf_sess):
                rc_sess = meter.main(["--dir", str(brain), "--session", "aaaa1111", "--json"])
            self.assertEqual(rc_sess, 0)
            psess = json.loads(buf_sess.getvalue())
            self.assertEqual(psess["output_tokens"], 50)


if __name__ == "__main__":
    unittest.main()
