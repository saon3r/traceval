"""Domain models for evaluation suites, grader results, and run reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class GraderSpec:
    """Declarative assertion attached to an evaluation case."""

    kind: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EvalCase:
    """Single prompt-and-assertions test case."""

    id: str
    prompt: str
    system: str = ""
    tags: tuple[str, ...] = ()
    graders: tuple[GraderSpec, ...] = ()
    max_latency_ms: float | None = None
    max_cost_usd: float | None = None


@dataclass(frozen=True, slots=True)
class EvalSuite:
    """Named collection of evaluation cases."""

    name: str
    description: str
    cases: tuple[EvalCase, ...]


@dataclass(frozen=True, slots=True)
class ProviderResponse:
    """Normalized model output with operational telemetry."""

    output: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    model: str = "unknown"


@dataclass(frozen=True, slots=True)
class GraderCheck:
    """Outcome of a single grader assertion."""

    kind: str
    passed: bool
    score: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "passed": self.passed,
            "score": round(self.score, 4),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class CaseResult:
    """Execution and grading result for one EvalCase."""

    case_id: str
    passed: bool
    score: float
    latency_ms: float
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    output: str
    checks: tuple[GraderCheck, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "score": round(self.score, 4),
            "latency_ms": round(self.latency_ms, 2),
            "cost_usd": round(self.cost_usd, 6),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "output": self.output,
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass(frozen=True, slots=True)
class RunReport:
    """Aggregate report emitted by a suite evaluation run."""

    suite: str
    model: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    mean_score: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_cost_usd: float
    results: tuple[CaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "model": self.model,
            "summary": {
                "total_cases": self.total_cases,
                "passed_cases": self.passed_cases,
                "pass_rate": round(self.pass_rate, 4),
                "mean_score": round(self.mean_score, 4),
                "p50_latency_ms": round(self.p50_latency_ms, 2),
                "p95_latency_ms": round(self.p95_latency_ms, 2),
                "total_cost_usd": round(self.total_cost_usd, 6),
            },
            "results": [r.to_dict() for r in self.results],
        }
