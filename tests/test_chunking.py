import unittest

from chunking import pages_for_range, split_text
from vectorize import build_chunks


class SplitTextTests(unittest.TestCase):
    def test_chunks_are_bounded_and_overlap(self):
        text = (
            "Première phrase sur le droit d’auteur. "
            "Deuxième phrase qui poursuit le sujet. "
            "Troisième phrase pour produire plusieurs passages."
        )
        chunks = split_text(text, chunk_size=42, overlap=10)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk["text"]) <= 42 for chunk in chunks))
        for previous, current in zip(chunks, chunks[1:]):
            gap = text[previous["end_char"] : current["start_char"]]
            self.assertFalse(gap.strip())
            self.assertEqual(
                current["text"],
                text[current["start_char"] : current["end_char"]],
            )

    def test_sentence_chunks_start_at_sentence_boundaries(self):
        sentences = [
            "Une première phrase assez courte.",
            "Une deuxième phrase explique le contexte juridique.",
            "Une troisième phrase complète les explications.",
            "Une dernière phrase termine le texte.",
        ]
        text = " ".join(sentences)

        chunks = split_text(text, chunk_size=70, overlap=20)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks[1:]:
            prefix = text[: chunk["start_char"]].rstrip()
            self.assertIn(prefix[-1], ".!?…")

    def test_long_sentence_chunks_prefer_clause_boundaries(self):
        text = (
            "Premier élément, deuxième élément, troisième élément, "
            "quatrième élément."
        )

        chunks = split_text(text, chunk_size=25, overlap=8)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks[1:]:
            prefix = text[: chunk["start_char"]].rstrip()
            self.assertIn(prefix[-1], ".!?…;:,")

    def test_short_text_is_one_chunk_and_empty_text_is_ignored(self):
        self.assertEqual(
            split_text("Un passage court.", chunk_size=50, overlap=5),
            [{"text": "Un passage court.", "start_char": 0, "end_char": 17}],
        )
        self.assertEqual(split_text("   "), [])

    def test_rejects_invalid_size_and_overlap(self):
        with self.assertRaises(ValueError):
            split_text("texte", chunk_size=0, overlap=0)
        with self.assertRaises(ValueError):
            split_text("texte", chunk_size=10, overlap=10)

    def test_maps_chunk_offsets_to_all_overlapping_pdf_pages(self):
        page_spans = [
            {"page": 1, "start_char": 0, "end_char": 10},
            {"page": 2, "start_char": 12, "end_char": 24},
        ]
        self.assertEqual(pages_for_range(8, 15, page_spans), [1, 2])
        self.assertEqual(pages_for_range(12, 20, page_spans), [2])

    def test_build_chunks_includes_pdf_page_metadata(self):
        first_page = "Texte de la première page."
        second_page = "Texte de la seconde page."
        document = {
            "id": "S09",
            "source": "Convention de Berne",
            "type_source": "Traité international",
            "texte": f"{first_page}\n\n{second_page}",
            "pages": [
                {"page": 1, "start_char": 0, "end_char": len(first_page)},
                {
                    "page": 2,
                    "start_char": len(first_page) + 2,
                    "end_char": len(first_page) + 2 + len(second_page),
                },
            ],
        }

        chunks = build_chunks([document], chunk_size=100, overlap=10)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["page"], "1-2")
        self.assertEqual(chunks[0]["page_start"], 1)
        self.assertEqual(chunks[0]["page_end"], 2)
        self.assertEqual(chunks[0]["type_source"], "Traité international")


if __name__ == "__main__":
    unittest.main()
