import unittest

from traceval.graders import grade_output
from traceval.models import GraderSpec, ProviderResponse


def resp(text: str) -> ProviderResponse:
    return ProviderResponse(output=text, latency_ms=100.0)


class GraderTests(unittest.TestCase):
    def test_exact_and_contains_and_regex(self):
        self.assertTrue(grade_output(resp("  YES "), GraderSpec("exact", {"expected": "yes"})).passed)
        self.assertFalse(grade_output(resp("yes"), GraderSpec("exact", {"expected": "YES", "case_sensitive": True})).passed)

        c = grade_output(resp("Checkout API returned 503"), GraderSpec("contains", {"substrings": ["checkout", "503"]}))
        self.assertTrue(c.passed)
        self.assertEqual(c.score, 1.0)

        r = grade_output(resp("Error code E-4021"), GraderSpec("regex", {"pattern": r"E-\d{4}"}))
        self.assertTrue(r.passed)

    def test_json_schema_validation_catches_types_enums_and_extra_keys(self):
        schema = {
            "type": "object",
            "required": ["queue", "priority"],
            "additionalProperties": False,
            "properties": {
                "queue": {"type": "string", "enum": ["billing", "security"]},
                "priority": {"type": "integer"},
            },
        }
        spec = GraderSpec("json_schema", {"schema": schema})
        self.assertTrue(grade_output(resp('{"queue":"billing","priority":1}'), spec).passed)
        self.assertFalse(grade_output(resp('{"queue":"billing","priority":true}'), spec).passed)
        self.assertFalse(grade_output(resp('{"queue":"unknown","priority":1}'), spec).passed)
        self.assertFalse(grade_output(resp('{"queue":"billing","priority":1,"extra":2}'), spec).passed)
        self.assertFalse(grade_output(resp("not json"), spec).passed)

    def test_token_f1_and_rouge_l(self):
        ref = "Connection pool exhaustion caused elevated 503 errors."
        pred = "Connection pool exhaustion triggered elevated 503 errors."
        f1 = grade_output(resp(pred), GraderSpec("token_f1", {"reference": ref, "min_score": 0.8}))
        rl = grade_output(resp(pred), GraderSpec("rouge_l", {"reference": ref, "min_score": 0.8}))
        self.assertTrue(f1.passed)
        self.assertTrue(rl.passed)

        miss = grade_output(resp("completely unrelated output"), GraderSpec("rouge_l", {"reference": ref, "min_score": 0.5}))
        self.assertFalse(miss.passed)


if __name__ == "__main__":
    unittest.main()
