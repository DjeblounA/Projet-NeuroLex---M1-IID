import unittest
from pathlib import Path

from evaluate_rag import evaluate_response, load_questions


class EvaluateRagTests(unittest.TestCase):
    def test_loads_validation_questions_with_expected_sources(self):
        questions = load_questions()

        self.assertEqual(len(questions), 12)
        self.assertEqual(
            [question["source_id"] for question in questions],
            [
                "S01", "S01", "S02", "S03", "S03", "S11",
                "S12", "S14", "S13", "S19", "S07", "S08",
            ],
        )
        self.assertTrue(all(question["question"] for question in questions))

    def test_checks_expected_source_and_citation_consistency(self):
        question = {"question": "Question de test", "source_id": "S03"}
        payload = {
            "reponse": "La règle est illustrée ici [1].",
            "sources": [{"citation": 1, "id": "S03-000042"}],
        }

        result = evaluate_response(question, payload)

        self.assertTrue(result["source_found"])
        self.assertTrue(result["citation_consistent"])
        self.assertEqual(result["source_ids"], ["S03"])

    def test_reports_missing_expected_source_and_mismatched_citations(self):
        question = {"question": "Question de test", "source_id": "S03"}
        payload = {
            "reponse": "Réponse [2].",
            "sources": [{"citation": 1, "id": "S01-000042"}],
        }

        result = evaluate_response(question, payload)

        self.assertFalse(result["source_found"])
        self.assertFalse(result["citation_consistent"])


if __name__ == "__main__":
    unittest.main()
