"""Traceval: deterministic evaluation and CI regression gating for LLM pipelines."""

from traceval.diff import DiffSummary, RegressionThresholds, compare_reports, render_markdown_diff
from traceval.graders import grade_output
from traceval.models import CaseResult, EvalCase, EvalSuite, GraderCheck, ProviderResponse, RunReport
from traceval.providers import OpenAICompatibleProvider, Provider, ReplayProvider
from traceval.runner import load_suite, run_suite

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "CaseResult",
    "DiffSummary",
    "EvalCase",
    "EvalSuite",
    "GraderCheck",
    "OpenAICompatibleProvider",
    "Provider",
    "ProviderResponse",
    "RegressionThresholds",
    "ReplayProvider",
    "RunReport",
    "compare_reports",
    "grade_output",
    "load_suite",
    "render_markdown_diff",
    "run_suite",
]
