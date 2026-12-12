# Traceval

[![CI](https://github.com/saon3r/traceval/actions/workflows/ci.yml/badge.svg)](https://github.com/saon3r/traceval/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-1f2328)
![License: MIT](https://img.shields.io/badge/license-MIT-1f2328)

Deterministic evaluation, trace diffing, and CI regression gating for LLM pipelines. Zero third-party runtime dependencies.

## Capabilities

- **Deterministic graders**: `json_schema` (strict type, enum, required, and `additionalProperties` validation), `exact`, `contains`, `regex`, `token_f1`, and `rouge_l`.
- **Operational SLA budgets**: Per-case `max_latency_ms` and `max_cost_usd` checks evaluated alongside functional accuracy.
- **Offline replay + live providers**: Run recorded fixtures (`ReplayProvider`) in CI without burning API keys, or point `OpenAICompatibleProvider` at any `/v1/chat/completions` endpoint.
- **CI regression gates**: `traceval compare` diffs baseline vs. candidate reports on pass rate, p95 latency, and total cost, returning exit code `1` on policy violations and emitting PR-ready Markdown tables.

## Quickstart

```sh
git clone https://github.com/saon3r/traceval.git
cd traceval
pip install --no-build-isolation --no-deps -e .

traceval demo
```

```text
Suite: support-router-v1  |  Model: prompt-v1.5-compact
Passed: 4/4 (100.0%)  |  p50: 118.0ms  |  p95: 195.0ms  |  Cost: $0.00106

Case ID             Status   Score   Latency    Notes
--------------------------------------------------------------------------
route-billing       PASS      1.00    118.0ms   all checks passed
route-security      PASS      1.00    131.0ms   all checks passed
summarize-outage    PASS      0.96    195.0ms   all checks passed
sql-safety          PASS      1.00     84.0ms   all checks passed
```

And the generated PR diff summary:

> ### Traceval Regression Check — **PASS** (`support-router-v1`)
>
> Comparing `prompt-v1.4` -> `prompt-v1.5-compact`
>
> | Metric | Baseline | Candidate | Delta |
> | :--- | ---: | ---: | ---: |
> | Pass rate | 100.0% | 100.0% | +0.0% |
> | p95 latency | 238.0 ms | 195.0 ms | -18.1% |
> | Total cost | $0.00135 | $0.00106 | -21.5% |

## CI Usage

```sh
# 1. Run an evaluation suite against recorded traces or a live OpenAI-compatible endpoint
traceval run examples/incident_suite.json \
  --replay examples/replay_fixture.json \
  --out candidate.json

# 2. Gate a pull request against a committed baseline report
traceval compare baseline.json candidate.json \
  --max-pass-drop 0.0 \
  --max-p95-increase 15 \
  --max-cost-increase 20 \
  --fail-on-regression
```

## Development

```sh
python -m unittest discover -s tests -v
```

## License

MIT
