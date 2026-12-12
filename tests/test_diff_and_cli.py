import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from traceval.cli import main
from traceval.diff import RegressionThresholds, compare_reports, render_markdown_diff


class DiffAndCliTests(unittest.TestCase):
    def test_compare_detects_pass_rate_and_latency_regressions(self):
        base = {
            "suite": "router",
            "model": "v1",
            "summary": {"pass_rate": 1.0, "p95_latency_ms": 200.0, "total_cost_usd": 0.01},
            "results": [
                {"case_id": "a", "passed": True},
                {"case_id": "b", "passed": True},
            ],
        }
        cand = {
            "suite": "router",
            "model": "v2",
            "summary": {"pass_rate": 0.5, "p95_latency_ms": 320.0, "total_cost_usd": 0.011},
            "results": [
                {"case_id": "a", "passed": True},
                {"case_id": "b", "passed": False},
            ],
        }
        diff = compare_reports(base, cand, RegressionThresholds(max_pass_rate_drop=0.0, max_p95_latency_increase_pct=20.0))
        self.assertFalse(diff.passed_gate)
        self.assertEqual(diff.regressions, ("b",))
        self.assertEqual(len(diff.policy_violations), 2)
        md = render_markdown_diff(diff)
        self.assertIn("**FAIL**", md)
        self.assertIn("`b`", md)

    def test_cli_demo_and_compare_exit_codes(self):
        with redirect_stdout(io.StringIO()) as out:
            code = main(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("PASS", out.getvalue())

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            b = root / "base.json"
            c = root / "cand.json"
            b.write_text(
                json.dumps(
                    {
                        "suite": "s",
                        "model": "v1",
                        "summary": {"pass_rate": 1.0, "p95_latency_ms": 100.0, "total_cost_usd": 0.01},
                        "results": [{"case_id": "c1", "passed": True}],
                    }
                ),
                encoding="utf-8",
            )
            c.write_text(
                json.dumps(
                    {
                        "suite": "s",
                        "model": "v2",
                        "summary": {"pass_rate": 0.0, "p95_latency_ms": 100.0, "total_cost_usd": 0.01},
                        "results": [{"case_id": "c1", "passed": False}],
                    }
                ),
                encoding="utf-8",
            )
            with redirect_stdout(io.StringIO()):
                code = main(["compare", str(b), str(c), "--fail-on-regression"])
            self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
