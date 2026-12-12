"""Model provider interfaces: deterministic ReplayProvider and OpenAI-compatible HTTP client."""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from traceval.models import EvalCase, ProviderResponse


class Provider(ABC):
    """Minimal provider protocol for executing an evaluation case."""

    model_name: str

    @abstractmethod
    def complete(self, case: EvalCase) -> ProviderResponse:
        """Produce a completion and operational metrics for *case*."""


class ReplayProvider(Provider):
    """Deterministic offline provider backed by recorded fixtures (ideal for CI & unit tests)."""

    def __init__(self, responses: dict[str, dict[str, Any]], model_name: str = "replay-fixture") -> None:
        self._responses = responses
        self.model_name = model_name

    @classmethod
    def from_file(cls, path: Path, model_name: str | None = None) -> ReplayProvider:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        name = model_name or str(raw.get("model", path.stem))
        return cls(raw["cases"], model_name=name)

    def complete(self, case: EvalCase) -> ProviderResponse:
        entry = self._responses.get(case.id)
        if entry is None:
            raise KeyError(f"no replay response recorded for case '{case.id}'")
        return ProviderResponse(
            output=str(entry["output"]),
            latency_ms=float(entry.get("latency_ms", 120.0)),
            prompt_tokens=int(entry.get("prompt_tokens", 120)),
            completion_tokens=int(entry.get("completion_tokens", 45)),
            cost_usd=float(entry.get("cost_usd", 0.0004)),
            model=self.model_name,
        )


class OpenAICompatibleProvider(Provider):
    """Stdlib HTTP client for any OpenAI-compatible `/v1/chat/completions` endpoint."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout_s: float = 30.0,
        input_cost_per_1k: float = 0.0,
        output_cost_per_1k: float = 0.0,
    ) -> None:
        self.model_name = model
        self._base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self._api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self._temperature = temperature
        self._timeout_s = timeout_s
        self._input_cost_per_1k = input_cost_per_1k
        self._output_cost_per_1k = output_cost_per_1k

    def complete(self, case: EvalCase) -> ProviderResponse:
        messages = []
        if case.system:
            messages.append({"role": "system", "content": case.system})
        messages.append({"role": "user", "content": case.prompt})

        body = json.dumps(
            {
                "model": self.model_name,
                "temperature": self._temperature,
                "messages": messages,
            }
        ).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        req = Request(f"{self._base_url}/chat/completions", data=body, headers=headers, method="POST")
        t0 = time.perf_counter()
        with urlopen(req, timeout=self._timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        content = payload["choices"][0]["message"]["content"]
        usage = payload.get("usage", {})
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        cost = (pt / 1000.0) * self._input_cost_per_1k + (ct / 1000.0) * self._output_cost_per_1k

        return ProviderResponse(
            output=str(content),
            latency_ms=elapsed_ms,
            prompt_tokens=pt,
            completion_tokens=ct,
            cost_usd=cost,
            model=self.model_name,
        )
