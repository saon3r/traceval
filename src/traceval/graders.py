"""Deterministic graders for LLM outputs (structure, lexical overlap, regex, budgets)."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from traceval.models import GraderCheck, GraderSpec, ProviderResponse

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _token_f1(prediction: str, reference: str) -> float:
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def _rouge_l(prediction: str, reference: str) -> float:
    a = _tokenize(prediction)
    b = _tokenize(reference)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    # Space-optimized LCS length
    prev = [0] * (len(b) + 1)
    for tok in a:
        curr = [0] * (len(b) + 1)
        for j, ref_tok in enumerate(b, start=1):
            if tok == ref_tok:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p = lcs / len(a)
    r = lcs / len(b)
    return 2.0 * p * r / (p + r)


def _validate_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate a JSON value against a practical subset of JSON Schema."""
    errors: list[str] = []
    expected_type = schema.get("type")
    type_map: dict[str, tuple[type, ...]] = {
        "object": (dict,),
        "array": (list,),
        "string": (str,),
        "integer": (int,),
        "number": (int, float),
        "boolean": (bool,),
        "null": (type(None),),
    }

    if expected_type is not None:
        if expected_type == "integer" and isinstance(value, bool):
            errors.append(f"{path}: expected integer, got boolean")
            return errors
        if expected_type == "number" and isinstance(value, bool):
            errors.append(f"{path}: expected number, got boolean")
            return errors
        allowed = type_map.get(expected_type)
        if allowed is not None and not isinstance(value, allowed):
            errors.append(f"{path}: expected {expected_type}, got {type(value).__name__}")
            return errors

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} not in allowed enum {schema['enum']!r}")

    if isinstance(value, dict):
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required property '{req}'")
        props = schema.get("properties", {})
        for key, subschema in props.items():
            if key in value:
                errors.extend(_validate_schema(value[key], subschema, f"{path}.{key}"))
        if schema.get("additionalProperties") is False:
            extra = set(value) - set(props)
            for key in sorted(extra):
                errors.append(f"{path}: unexpected additional property '{key}'")

    if isinstance(value, list):
        min_items = schema.get("minItems")
        if min_items is not None and len(value) < min_items:
            errors.append(f"{path}: expected at least {min_items} items, got {len(value)}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                errors.extend(_validate_schema(item, item_schema, f"{path}[{idx}]"))

    return errors


def grade_output(response: ProviderResponse, spec: GraderSpec) -> GraderCheck:
    """Evaluate a single deterministic grader specification against a response."""
    kind = spec.kind
    params = spec.params
    output = response.output

    if kind == "exact":
        expected = str(params["expected"])
        case_sensitive = bool(params.get("case_sensitive", False))
        actual_cmp = output.strip() if case_sensitive else output.strip().lower()
        exp_cmp = expected.strip() if case_sensitive else expected.strip().lower()
        ok = actual_cmp == exp_cmp
        return GraderCheck(kind, ok, 1.0 if ok else 0.0, "exact match" if ok else f"expected {expected!r}")

    if kind == "contains":
        substrings = params.get("substrings")
        if substrings is None:
            substrings = [params["expected"]]
        lower = output.lower()
        missing = [s for s in substrings if str(s).lower() not in lower]
        score = (len(substrings) - len(missing)) / max(len(substrings), 1)
        ok = len(missing) == 0
        reason = "all substrings present" if ok else f"missing: {', '.join(map(str, missing))}"
        return GraderCheck(kind, ok, score, reason)

    if kind == "regex":
        pattern = str(params["pattern"])
        flags = re.IGNORECASE if params.get("ignore_case", True) else 0
        matched = re.search(pattern, output, flags) is not None
        return GraderCheck(kind, matched, 1.0 if matched else 0.0, f"matched /{pattern}/" if matched else f"did not match /{pattern}/")

    if kind == "json_schema":
        try:
            payload = json.loads(output)
        except json.JSONDecodeError as exc:
            return GraderCheck(kind, False, 0.0, f"invalid JSON: {exc.msg}")
        errors = _validate_schema(payload, params["schema"])
        if not errors:
            return GraderCheck(kind, True, 1.0, "valid JSON matching schema")
        return GraderCheck(kind, False, 0.0, "; ".join(errors[:3]))

    if kind == "token_f1":
        threshold = float(params.get("min_score", 0.7))
        score = _token_f1(output, str(params["reference"]))
        ok = score >= threshold
        return GraderCheck(kind, ok, score, f"token F1={score:.3f} (threshold {threshold:.2f})")

    if kind == "rouge_l":
        threshold = float(params.get("min_score", 0.65))
        score = _rouge_l(output, str(params["reference"]))
        ok = score >= threshold
        return GraderCheck(kind, ok, score, f"ROUGE-L={score:.3f} (threshold {threshold:.2f})")

    raise ValueError(f"unsupported grader kind: {kind!r}")
