import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from run_eval import install_mock_pipeline, run_one  # noqa: E402


class MockedGraphSmokeTests(unittest.TestCase):
    def test_full_debate_pipeline_offline(self):
        install_mock_pipeline()
        state = run_one("AI vs Software Engineering: which should I choose?")
        self.assertTrue(state["evidence_ledger"])
        self.assertTrue(state["structured_claims"])
        ledger = state["evidence_ledger"]
        for claim in state["structured_claims"]:
            if claim["type"] == "fact":
                self.assertTrue(claim["evidence_ids"])
                self.assertTrue(all(e in ledger for e in claim["evidence_ids"]))
        self.assertTrue(state["checks"])
        self.assertTrue(state["rebuttals"])
        self.assertIn(state["judgment"]["winner"], {"A", "B", "draw"})
        self.assertTrue(state["final"])

    def test_explainer_path_offline(self):
        install_mock_pipeline()
        state = run_one("What is AI?")
        self.assertEqual(state["case"]["mode"], "direct")
        self.assertTrue(state["final"])


if __name__ == "__main__":
    unittest.main()
