"""Concurrent suite runner and JSON suite loader."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from traceval.graders import grade_output
from traceval.models import CaseResult, EvalCase, EvalSuite, GraderCheck, GraderSpec, RunReport
from traceval.providers import Provider


def load_suite(path: Path) -> EvalSuite:
    """Load an evaluation suite from a UTF-8 JSON file."""
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8-sig"))
    cases: list[EvalCase] = []
    for item in raw.get("cases", []):
        graders = tuple(
            GraderSpec(kind=str(g["kind"]), params={k: v for k, v in g.items() if k != "kind"})
            for g in item.get("graders", [])
        )
        cases.append(
            EvalCase(
                id=str(item["id"]),
                prompt=str(item["prompt"]),
                system=str(item.get("system", "")),
                tags=tuple(str(t) for t in item.get("tags", ())),
                graders=graders,
                max_latency_ms=float(item["max_latency_ms"]) if item.get("max_latency_ms") is not None else None,
                max_cost_usd=float(item["max_cost_usd"]) if item.get("max_cost_usd") is not None else None,
            )
        )
    if not cases:
        raise ValueError("evaluation suite must contain at least one case")
    return EvalSuite(
        name=str(raw.get("name", path.stem)),
        description=str(raw.get("description", "")),
        cases=tuple(cases),
    )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = math.ceil((pct / 100.0) * len(ordered)) - 1
    idx = max(0, min(idx, len(ordered) - 1))
    return ordered[idx]


def _evaluate_case(case: EvalCase, provider: Provider) -> CaseResult:
    response = provider.complete(case)
    checks: list[GraderCheck] = [grade_output(response, spec) for spec in case.graders]

    if case.max_latency_ms is not None:
        ok = response.latency_ms <= case.max_latency_ms
        checks.append(
            GraderCheck(
                kind="latency_budget",
                passed=ok,
                score=1.0 if ok else 0.0,
                reason=f"{response.latency_ms:.1f}ms <= {case.max_latency_ms:.1f}ms"
                if ok
                else f"latency {response.latency_ms:.1f}ms exceeded budget {case.max_latency_ms:.1f}ms",
            )
        )

    if case.max_cost_usd is not None:
        ok = response.cost_usd <= case.max_cost_usd
        checks.append(
            GraderCheck(
                kind="cost_budget",
                passed=ok,
                score=1.0 if ok else 0.0,
                reason=f"${response.cost_usd:.5f} <= ${case.max_cost_usd:.5f}"
                if ok
                else f"cost ${response.cost_usd:.5f} exceeded budget ${case.max_cost_usd:.5f}",
            )
        )

    passed = all(c.passed for c in checks) if checks else True
    mean_score = sum(c.score for c in checks) / len(checks) if checks else 1.0
    return CaseResult(
        case_id=case.id,
        passed=passed,
        score=mean_score,
        latency_ms=response.latency_ms,
        cost_usd=response.cost_usd,
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        output=response.output,
        checks=tuple(checks),
    )


def run_suite(
    suite: EvalSuite,
    provider: Provider,
    *,
    concurrency: int = 4,
    tag_filter: str | None = None,
) -> RunReport:
    """Execute *suite* concurrently and compute aggregate pass-rate, latency, and cost metrics."""
    selected = (
        tuple(c for c in suite.cases if tag_filter in c.tags)
        if tag_filter
        else suite.cases
    )
    if not selected:
        raise ValueError(f"no evaluation cases matched tag '{tag_filter}'")

    workers = max(1, min(concurrency, len(selected)))
    if workers == 1:
        results = tuple(_evaluate_case(case, provider) for case in selected)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = tuple(pool.map(lambda c: _evaluate_case(c, provider), selected))

    passed_count = sum(1 for r in results if r.passed)
    latencies = [r.latency_ms for r in results]
    return RunReport(
        suite=suite.name,
        model=provider.model_name,
        total_cases=len(results),
        passed_cases=passed_count,
        pass_rate=passed_count / len(results),
        mean_score=sum(r.score for r in results) / len(results),
        p50_latency_ms=_percentile(latencies, 50.0),
        p95_latency_ms=_percentile(latencies, 95.0),
        total_cost_usd=sum(r.cost_usd for r in results),
        results=results,
    )
