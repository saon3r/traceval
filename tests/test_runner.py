import unittest
from pathlib import Path

from traceval.providers import ReplayProvider
from traceval.runner import load_suite, run_suite

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


class RunnerTests(unittest.TestCase):
    def test_load_and_run_example_suite(self):
        suite = load_suite(EXAMPLES / "incident_suite.json")
        provider = ReplayProvider.from_file(EXAMPLES / "replay_fixture.json")
        report = run_suite(suite, provider, concurrency=2)
        self.assertEqual(report.total_cases, 2)
        self.assertEqual(report.passed_cases, 2)
        self.assertEqual(report.pass_rate, 1.0)
        self.assertGreater(report.p95_latency_ms, 0)

    def test_tag_filter_and_budget_failure(self):
        suite = load_suite(EXAMPLES / "incident_suite.json")
        slow = ReplayProvider(
            {
                "extract-sev1": {
                    "output": '{"service":"checkout","region":"eu-west-1","severity":"sev1"}',
                    "latency_ms": 950.0,
                    "cost_usd": 0.001,
                }
            }
        )
        report = run_suite(suite, slow, tag_filter="critical")
        self.assertEqual(report.total_cases, 1)
        self.assertFalse(report.results[0].passed)
        self.assertTrue(any(c.kind == "latency_budget" and not c.passed for c in report.results[0].checks))


if __name__ == "__main__":
    unittest.main()
