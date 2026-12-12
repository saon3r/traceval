"""Baseline vs. candidate report diffing and CI regression gating."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RegressionThresholds:
    """Policy thresholds controlling when `traceval compare` fails CI."""

    max_pass_rate_drop: float = 0.0
    max_p95_latency_increase_pct: float = 25.0
    max_cost_increase_pct: float = 25.0


@dataclass(frozen=True, slots=True)
class DiffSummary:
    """Structured comparison between a baseline report and a candidate report."""

    suite: str
    baseline_model: str
    candidate_model: str
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    baseline_p95_ms: float
    candidate_p95_ms: float
    p95_delta_pct: float
    baseline_cost_usd: float
    candidate_cost_usd: float
    cost_delta_pct: float
    regressions: tuple[str, ...]
    improvements: tuple[str, ...]
    policy_violations: tuple[str, ...]

    @property
    def passed_gate(self) -> bool:
        return len(self.policy_violations) == 0


def _pct_delta(base: float, cand: float) -> float:
    if base <= 0.0:
        return 0.0 if cand <= 0.0 else 100.0
    return ((cand - base) / base) * 100.0


def compare_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    thresholds: RegressionThresholds | None = None,
) -> DiffSummary:
    """Compare two serialized RunReport dicts and enforce regression policy thresholds."""
    policy = thresholds or RegressionThresholds()
    b_sum = baseline["summary"]
    c_sum = candidate["summary"]

    b_cases = {r["case_id"]: r for r in baseline["results"]}
    c_cases = {r["case_id"]: r for r in candidate["results"]}

    regressions: list[str] = []
    improvements: list[str] = []
    for cid in sorted(set(b_cases) & set(c_cases)):
        was_ok = bool(b_cases[cid]["passed"])
        now_ok = bool(c_cases[cid]["passed"])
        if was_ok and not now_ok:
            regressions.append(cid)
        elif not was_ok and now_ok:
            improvements.append(cid)

    b_pass = float(b_sum["pass_rate"])
    c_pass = float(c_sum["pass_rate"])
    pass_delta = c_pass - b_pass

    b_p95 = float(b_sum["p95_latency_ms"])
    c_p95 = float(c_sum["p95_latency_ms"])
    p95_pct = _pct_delta(b_p95, c_p95)

    b_cost = float(b_sum["total_cost_usd"])
    c_cost = float(c_sum["total_cost_usd"])
    cost_pct = _pct_delta(b_cost, c_cost)

    violations: list[str] = []
    if -pass_delta > policy.max_pass_rate_drop + 1e-9:
        violations.append(
            f"pass rate dropped by {-pass_delta:.1%} (limit: {policy.max_pass_rate_drop:.1%})"
        )
    if p95_pct > policy.max_p95_latency_increase_pct + 1e-9:
        violations.append(
            f"p95 latency increased by {p95_pct:+.1f}% (limit: +{policy.max_p95_latency_increase_pct:.1f}%)"
        )
    if cost_pct > policy.max_cost_increase_pct + 1e-9:
        violations.append(
            f"total cost increased by {cost_pct:+.1f}% (limit: +{policy.max_cost_increase_pct:.1f}%)"
        )

    return DiffSummary(
        suite=str(candidate.get("suite", baseline.get("suite", "unknown"))),
        baseline_model=str(baseline.get("model", "baseline")),
        candidate_model=str(candidate.get("model", "candidate")),
        baseline_pass_rate=b_pass,
        candidate_pass_rate=c_pass,
        pass_rate_delta=pass_delta,
        baseline_p95_ms=b_p95,
        candidate_p95_ms=c_p95,
        p95_delta_pct=p95_pct,
        baseline_cost_usd=b_cost,
        candidate_cost_usd=c_cost,
        cost_delta_pct=cost_pct,
        regressions=tuple(regressions),
        improvements=tuple(improvements),
        policy_violations=tuple(violations),
    )


def render_markdown_diff(diff: DiffSummary) -> str:
    """Render a clean Markdown summary table suitable for GitHub Pull Request comments."""
    status = "PASS" if diff.passed_gate else "FAIL"
    lines = [
        f"### Traceval Regression Check — **{status}** (`{diff.suite}`)",
        "",
        f"Comparing `{diff.baseline_model}` -> `{diff.candidate_model}`",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| :--- | ---: | ---: | ---: |",
        f"| Pass rate | {diff.baseline_pass_rate:.1%} | {diff.candidate_pass_rate:.1%} | {diff.pass_rate_delta:+.1%} |",
        f"| p95 latency | {diff.baseline_p95_ms:.1f} ms | {diff.candidate_p95_ms:.1f} ms | {diff.p95_delta_pct:+.1f}% |",
        f"| Total cost | ${diff.baseline_cost_usd:.5f} | ${diff.candidate_cost_usd:.5f} | {diff.cost_delta_pct:+.1f}% |",
    ]

    if diff.regressions:
        lines.append("")
        lines.append("**Regressed cases:** " + ", ".join(f"`{c}`" for c in diff.regressions))
    if diff.improvements:
        lines.append("")
        lines.append("**Improved cases:** " + ", ".join(f"`{c}`" for c in diff.improvements))
    if diff.policy_violations:
        lines.append("")
        lines.append("**Gate violations:**")
        for v in diff.policy_violations:
            lines.append(f"- {v}")
    return "\n".join(lines)
