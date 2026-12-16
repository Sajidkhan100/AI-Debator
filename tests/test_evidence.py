import unittest

from evidence import build_ledger, classify_domain, insufficient_criteria, verify_quote

PAGE = ("Employment grew by 2 percent last year across the technology sector. "
        "Wages rose slowly in the same period for most workers in the region.")


def source(url="https://www.bls.gov/news.htm", criterion="c1"):
    return {"id": "S1", "url": url, "title": "Jobs report", "text": PAGE,
            "query": "jobs growth", "criterion": criterion, "side_relevance": "A",
            "publication_date": "2026-01-01", "text_source": "page"}


class QuoteVerificationTests(unittest.TestCase):
    def test_verbatim_quote_verifies(self):
        self.assertTrue(verify_quote(
            "Employment grew by 2 percent last year across the technology sector.", PAGE))

    def test_punctuation_and_case_differences_verify(self):
        self.assertTrue(verify_quote(
            "employment grew by 2 percent, last year across the technology sector", PAGE))

    def test_invented_quote_rejected(self):
        self.assertFalse(verify_quote(
            "Employment fell by 99 percent yesterday in every country worldwide.", PAGE))

    def test_short_quote_rejected(self):
        self.assertFalse(verify_quote("Jobs grew.", PAGE))


class DomainCredibilityTests(unittest.TestCase):
    def test_official_and_paper_are_primary(self):
        self.assertEqual(classify_domain("https://www.bls.gov/x")["credibility"], "primary")
        self.assertEqual(classify_domain("https://arxiv.org/abs/1")["source_type"], "paper")
        self.assertEqual(classify_domain("https://www.mit.edu/x")["credibility"], "primary")

    def test_blogs_and_forums_are_weak(self):
        self.assertEqual(classify_domain("https://medium.com/x"),
                         {"credibility": "weak", "source_type": "blog"})
        self.assertEqual(classify_domain("https://www.reddit.com/r/x")["source_type"], "forum")

    def test_major_news_is_reputable(self):
        self.assertEqual(classify_domain("https://www.reuters.com/x")["credibility"], "reputable")


class LedgerTests(unittest.TestCase):
    def test_cards_are_verified_and_keyed_by_stable_id(self):
        ledger = build_ledger([source()], [{"id": "c1", "name": "Job growth", "weight": 1}])
        self.assertTrue(ledger)
        for card_id, card in ledger.items():
            self.assertEqual(card["id"], card_id)
            self.assertTrue(verify_quote(card["quote"], PAGE))
            self.assertEqual(card["criterion"], "c1")

    def test_max_two_cards_per_domain_per_criterion(self):
        sources = [source(), {**source(), "id": "S2", "url": "https://www.bls.gov/other.htm"}]
        ledger = build_ledger(sources, [{"id": "c1", "name": "Job growth", "weight": 1}])
        self.assertLessEqual(len(ledger), 2)

    def test_insufficient_criteria_reported(self):
        ledger = build_ledger([source()], [{"id": "c1", "name": "Jobs", "weight": .5},
                                           {"id": "c2", "name": "Salary", "weight": .5}])
        self.assertEqual(insufficient_criteria(
            ledger, [{"id": "c1"}, {"id": "c2"}]), ["c2"])


if __name__ == "__main__":
    unittest.main()
