import unittest

from schemas import (AdvocateOutput, adjust_scores, decide_winner,
                     normalize_criteria_detail, parse_advocate_output,
                     parse_model_json, validate_claims, weighted_totals)

LEDGER = {
    "E1": {"id": "E1", "criterion": "c1", "quote": "Jobs grew.", "url": "https://x.gov"},
    "E2": {"id": "E2", "criterion": "c2", "quote": "Pay rose.", "url": "https://y.gov"},
}


def output(claims):
    return AdvocateOutput(claims=claims, no_evidence_notes=[], concessions=[])


def claim(**kw):
    base = {"claim_id": "A1", "criterion": "c1", "type": "fact",
            "statement": "Jobs grew.", "evidence_ids": ["E1"],
            "depends_on": [], "reasoning": "Quote supports it."}
    return {**base, **kw}


class ClaimValidatorTests(unittest.TestCase):
    def test_valid_fact_claim_passes(self):
        valid, errors = validate_claims(output([claim()]), LEDGER, {"c1", "c2"}, side="A")
        self.assertEqual(errors, {})
        self.assertEqual(len(valid), 1)

    def test_fact_without_evidence_rejected(self):
        _, errors = validate_claims(output([claim(evidence_ids=[])]), LEDGER, {"c1"}, side="A")
        self.assertIn("A1", errors)

    def test_unknown_evidence_id_rejected(self):
        _, errors = validate_claims(output([claim(evidence_ids=["E99"])]), LEDGER, {"c1"}, side="A")
        self.assertTrue(any("does not exist" in e for e in errors["A1"]))

    def test_criterion_mismatch_rejected_without_weak_link_reasoning(self):
        _, errors = validate_claims(output([claim(evidence_ids=["E2"])]), LEDGER, {"c1", "c2"}, side="A")
        self.assertTrue(any("Weak link" in e for e in errors["A1"]))

    def test_criterion_mismatch_allowed_with_explicit_weak_link(self):
        valid, errors = validate_claims(
            output([claim(evidence_ids=["E2"], reasoning="Weak link: pay data relates to jobs.")]),
            LEDGER, {"c1", "c2"}, side="A")
        self.assertEqual(errors, {})
        self.assertTrue(valid[0]["weak_link"])

    def test_inference_without_depends_on_rejected(self):
        _, errors = validate_claims(
            output([claim(type="inference", evidence_ids=[])]), LEDGER, {"c1"}, side="A")
        self.assertTrue(any("depends_on" in e for e in errors["A1"]))

    def test_unknown_criterion_rejected(self):
        _, errors = validate_claims(output([claim(criterion="c9")]), LEDGER, {"c1"}, side="A")
        self.assertIn("A1", errors)


class ParsingTests(unittest.TestCase):
    def test_code_fences_stripped(self):
        self.assertEqual(parse_model_json('```json\n{"a": 1}\n```'), {"a": 1})

    def test_malformed_output_raises(self):
        with self.assertRaises(ValueError):
            parse_model_json("not json at all")
        with self.assertRaises(ValueError):
            parse_advocate_output('{"claims": [{"claim_id": 1}]}')


class CriteriaAndScoringTests(unittest.TestCase):
    def test_weights_sum_to_one_and_debate_has_4_to_6(self):
        detail = normalize_criteria_detail(
            [{"name": "Jobs", "weight": 2}, {"name": "Salary", "weight": 1}],
            question_type="comparison", side_a="AI", side_b="SE", debate=True)
        self.assertTrue(4 <= len(detail) <= 6)
        self.assertAlmostEqual(sum(c["weight"] for c in detail), 1.0, places=6)
        self.assertTrue(all(c["search_queries"]["A"] for c in detail))

    def test_weighted_totals_in_code(self):
        criteria = [{"id": "c1", "weight": 0.6}, {"id": "c2", "weight": 0.4}]
        scores = [{"criterion": "c1", "score_a": 10, "score_b": 0},
                  {"criterion": "c2", "score_a": 0, "score_b": 10}]
        self.assertEqual(weighted_totals(scores, criteria), {"A": 6.0, "B": 4.0})

    def test_draw_only_below_threshold(self):
        self.assertEqual(decide_winner({"A": 5.2, "B": 5.0}, 0.5)[0], "draw")
        self.assertEqual(decide_winner({"A": 6.0, "B": 5.0}, 0.5)[0], "A")

    def test_unsupported_zero_and_contradicted_negative(self):
        claims = [{"claim_id": "A1", "side": "A", "criterion": "c1"},
                  {"claim_id": "B1", "side": "B", "criterion": "c1"}]
        checks = [{"claim_id": "A1", "status": "unsupported"},
                  {"claim_id": "B1", "status": "contradicted"}]
        scores = adjust_scores(
            [{"criterion": "c1", "score_a": 9, "score_b": 9}], claims, checks)
        self.assertEqual(scores[0]["score_a"], 0)
        self.assertEqual(scores[0]["score_b"], -2)


if __name__ == "__main__":
    unittest.main()
