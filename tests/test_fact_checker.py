import json
import unittest

from fact_checker import check_structured_claims, is_stale

LEDGER = {"E1": {"id": "E1", "url": "https://x.gov", "title": "T",
                 "quote": "Jobs grew 2 percent in 2025.", "criterion": "c1",
                 "credibility": "primary", "date": "2020-01-01"}}


class FactCheckerTests(unittest.TestCase):
    def test_two_separate_calls_per_evidenced_claim(self):
        calls = []

        def ask(role, task, language="English", json_mode=False, agent="general"):
            calls.append(role)
            if "relevance pass" in role:
                return json.dumps({"relevance": "relevant", "reason": "same topic"})
            return json.dumps({"entailment": "supported", "reason": "quote establishes it"})

        meta = [{"claim_id": "A1", "claim": "Jobs grew 2 percent in 2025.", "side": "A",
                 "type": "fact", "criterion": "c1", "evidence_ids": ["E1"]}]
        result = check_structured_claims(meta, LEDGER, ask_fn=ask)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result[0]["status"], "supported")
        self.assertTrue(result[0]["stale"])

    def test_no_evidence_means_unsupported_without_llm_calls(self):
        def ask(*a, **k):
            raise AssertionError("LLM must not be called without evidence")

        meta = [{"claim_id": "B1", "claim": "Jobs fell 9 percent.", "side": "B",
                 "type": "fact", "criterion": "c1", "evidence_ids": []}]
        result = check_structured_claims(meta, LEDGER, ask_fn=ask)
        self.assertEqual(result[0]["status"], "unsupported")

    def test_irrelevant_quotes_cannot_support(self):
        def ask(role, task, language="English", json_mode=False, agent="general"):
            if "relevance pass" in role:
                return json.dumps({"relevance": "irrelevant", "reason": "different topic"})
            return json.dumps({"entailment": "supported", "reason": "looks fine"})

        meta = [{"claim_id": "A1", "claim": "Jobs grew 2 percent in 2025.", "side": "A",
                 "type": "fact", "criterion": "c1", "evidence_ids": ["E1"]}]
        self.assertEqual(check_structured_claims(meta, LEDGER, ask_fn=ask)[0]["status"],
                         "unsupported")

    def test_stale_threshold(self):
        from datetime import date
        self.assertTrue(is_stale("2020-01-01", today=date(2026, 12, 16), months=12))
        self.assertFalse(is_stale("2026-06-01", today=date(2026, 12, 16), months=12))
        self.assertFalse(is_stale("", today=date(2026, 12, 16), months=12))


if __name__ == "__main__":
    unittest.main()
