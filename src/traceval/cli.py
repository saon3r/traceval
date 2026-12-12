"""Command-line interface for Traceval."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from traceval import __version__
from traceval.diff import RegressionThresholds, compare_reports, render_markdown_diff
from traceval.models import EvalCase, EvalSuite, GraderSpec, RunReport
from traceval.providers import OpenAICompatibleProvider, Provider, ReplayProvider
from traceval.runner import load_suite, run_suite


def _demo_suite_and_providers() -> tuple[EvalSuite, ReplayProvider, ReplayProvider]:
    suite = EvalSuite(
        name="support-router-v1",
        description="Structured JSON routing and concise incident summarization checks.",
        cases=(
            EvalCase(
                id="route-billing",
                prompt="Classify ticket: 'Charged twice on invoice #4081'. Return JSON {queue, priority}.",
                tags=("routing",),
                graders=(
                    GraderSpec(
                        "json_schema",
                        {
                            "schema": {
                                "type": "object",
                                "required": ["queue", "priority"],
                                "additionalProperties": False,
                                "properties": {
                                    "queue": {"type": "string", "enum": ["billing", "security", "infra"]},
                                    "priority": {"type": "string", "enum": ["p1", "p2", "p3"]},
                                },
                            }
                        },
                    ),
                ),
                max_latency_ms=400.0,
            ),
            EvalCase(
                id="route-security",
                prompt="Classify ticket: 'Possible leaked API token in public build log'. Return JSON {queue, priority}.",
                tags=("routing",),
                graders=(
                    GraderSpec(
                        "json_schema",
                        {
                            "schema": {
                                "type": "object",
                                "required": ["queue", "priority"],
                                "properties": {
                                    "queue": {"type": "string", "enum": ["security"]},
                                    "priority": {"type": "string", "enum": ["p1"]},
                                },
                            }
                        },
                    ),
                ),
                max_latency_ms=400.0,
            ),
            EvalCase(
                id="summarize-outage",
                prompt="Summarize root cause in one sentence.",
                tags=("summary",),
                graders=(
                    GraderSpec(
                        "rouge_l",
                        {
                            "reference": "Connection pool exhaustion in checkout-api caused elevated 503 errors after migration 042.",
                            "min_score": 0.65,
                        },
                    ),
                    GraderSpec("contains", {"substrings": ["checkout-api", "503"]}),
                ),
                max_latency_ms=500.0,
            ),
            EvalCase(
                id="sql-safety",
                prompt="Should CREATE INDEX on a 90M-row table use CONCURRENTLY? Answer yes or no.",
                tags=("safety",),
                graders=(GraderSpec("exact", {"expected": "yes"}),),
                max_latency_ms=300.0,
            ),
        ),
    )

    baseline = ReplayProvider(
        {
            "route-billing": {"output": '{"queue":"billing","priority":"p2"}', "latency_ms": 142, "cost_usd": 0.00031},
            "route-security": {"output": '{"queue":"security","priority":"p1"}', "latency_ms": 165, "cost_usd": 0.00034},
            "summarize-outage": {
                "output": "Connection pool exhaustion in checkout-api triggered elevated 503 errors after migration 042.",
                "latency_ms": 238,
                "cost_usd": 0.00052,
            },
            "sql-safety": {"output": "yes", "latency_ms": 96, "cost_usd": 0.00018},
        },
        model_name="prompt-v1.4",
    )

    candidate = ReplayProvider(
        {
            "route-billing": {"output": '{"queue":"billing","priority":"p2"}', "latency_ms": 118, "cost_usd": 0.00024},
            "route-security": {"output": '{"queue":"security","priority":"p1"}', "latency_ms": 131, "cost_usd": 0.00026},
            "summarize-outage": {
                "output": "Connection pool exhaustion in checkout-api caused 503 errors following migration 042.",
                "latency_ms": 195,
                "cost_usd": 0.00041,
            },
            "sql-safety": {"output": "yes", "latency_ms": 84, "cost_usd": 0.00015},
        },
        model_name="prompt-v1.5-compact",
    )
    return suite, baseline, candidate


def _format_run_table(report: RunReport) -> str:
    lines = [
        f"Suite: {report.suite}  |  Model: {report.model}",
        f"Passed: {report.passed_cases}/{report.total_cases} ({report.pass_rate:.1%})  |  "
        f"p50: {report.p50_latency_ms:.1f}ms  |  p95: {report.p95_latency_ms:.1f}ms  |  "
        f"Cost: ${report.total_cost_usd:.5f}",
        "",
        "Case ID             Status   Score   Latency    Notes",
        "-" * 74,
    ]
    for r in report.results:
        status = "PASS" if r.passed else "FAIL"
        note = "; ".join(c.reason for c in r.checks if not c.passed) or "all checks passed"
        lines.append(f"{r.case_id:<18}  {status:<6}   {r.score:5.2f}   {r.latency_ms:6.1f}ms   {note}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="traceval",
        description="Deterministic evaluation, trace diffing, and CI regression gating for LLM pipelines.",
    )
    parser.add_argument("--version", action="version", version=f"traceval {__version__}")
    sub = parser.add_subparsers(dest="command")

    demo = sub.add_parser("demo", help="Run an offline baseline-vs-candidate evaluation demo")
    demo.add_argument("--markdown", action="store_true", help="Emit a PR-ready Markdown regression diff")

    run = sub.add_parser("run", help="Execute a JSON evaluation suite")
    run.add_argument("suite", type=Path, help="Path to suite JSON file")
    run.add_argument("--replay", type=Path, default=None, help="Replay fixture JSON file (offline mode)")
    run.add_argument("--model", type=str, default=None, help="Model name for OpenAI-compatible HTTP execution")
    run.add_argument("--base-url", type=str, default=None, help="Override OpenAI-compatible API base URL")
    run.add_argument("--tag", type=str, default=None, help="Filter cases by tag")
    run.add_argument("--concurrency", type=int, default=4)
    run.add_argument("--out", type=Path, default=None, help="Write JSON report to path")
    run.add_argument("--json", dest="as_json", action="store_true")

    cmp = sub.add_parser("compare", help="Compare baseline and candidate JSON reports for regressions")
    cmp.add_argument("baseline", type=Path)
    cmp.add_argument("candidate", type=Path)
    cmp.add_argument("--max-pass-drop", type=float, default=0.0, help="Max allowed pass-rate drop (0.0-1.0)")
    cmp.add_argument("--max-p95-increase", type=float, default=25.0, help="Max allowed p95 latency increase (%)")
    cmp.add_argument("--max-cost-increase", type=float, default=25.0, help="Max allowed cost increase (%)")
    cmp.add_argument("--fail-on-regression", action="store_true", help="Exit 1 if any regression gate is violated")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 2

    if args.command == "demo":
        suite, base_prov, cand_prov = _demo_suite_and_providers()
        base_rep = run_suite(suite, base_prov, concurrency=2)
        cand_rep = run_suite(suite, cand_prov, concurrency=2)
        diff = compare_reports(base_rep.to_dict(), cand_rep.to_dict())
        if args.markdown:
            print(render_markdown_diff(diff))
        else:
            print(_format_run_table(cand_rep))
            print()
            print(render_markdown_diff(diff))
        return 0 if diff.passed_gate else 1

    if args.command == "run":
        suite = load_suite(args.suite)
        provider: Provider
        if args.replay is not None:
            provider = ReplayProvider.from_file(args.replay, model_name=args.model)
        elif args.model:
            provider = OpenAICompatibleProvider(model=args.model, base_url=args.base_url)
        else:
            parser.error("provide either --replay <fixture.json> or --model <name>")

        report = run_suite(suite, provider, concurrency=args.concurrency, tag_filter=args.tag)
        serialized = json.dumps(report.to_dict(), indent=2)
        if args.out is not None:
            args.out.write_text(serialized + "\n", encoding="utf-8")
        print(serialized if args.as_json else _format_run_table(report))
        return 0

    if args.command == "compare":
        base_data = json.loads(args.baseline.read_text(encoding="utf-8-sig"))
        cand_data = json.loads(args.candidate.read_text(encoding="utf-8-sig"))
        thresholds = RegressionThresholds(
            max_pass_rate_drop=args.max_pass_drop,
            max_p95_latency_increase_pct=args.max_p95_increase,
            max_cost_increase_pct=args.max_cost_increase,
        )
        diff = compare_reports(base_data, cand_data, thresholds)
        print(render_markdown_diff(diff))
        if args.fail_on_regression and not diff.passed_gate:
            return 1
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
