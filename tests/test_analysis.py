import json
import tempfile
import unittest
from pathlib import Path

from analysis import (
    load_chunk_lengths,
    load_format_counts,
    load_keyword_counts,
)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        root = Path(self.temporary_directory.name)
        self.clean_dir = root / "clean"
        self.clean_dir.mkdir()
        self.chunks_file = root / "chunks.json"

        for source_id, format_name in (
            ("S01", "html"),
            ("S02", "pdf"),
            ("S03", "txt"),
        ):
            (self.clean_dir / f"{source_id}.json").write_text(
                json.dumps({"format": format_name}),
                encoding="utf-8",
            )

        self.chunks_file.write_text(
            json.dumps(
                {
                    "chunks": [
                        {"texte": "droit auteur protection", "nb_caracteres": 23},
                        {"texte": "droit oeuvre musique", "nb_caracteres": 20},
                    ]
                }
            ),
            encoding="utf-8",
        )

    def test_format_counts_cover_clean_corpus(self):
        counts = load_format_counts(self.clean_dir)
        values = dict(zip(counts["Format"], counts["Nombre"]))

        self.assertEqual(values, {"HTML": 1, "PDF": 1, "TXT": 1})

    def test_keyword_counts_are_bounded_and_nonempty(self):
        keywords = load_keyword_counts(self.chunks_file, limit=3)

        self.assertEqual(len(keywords), 3)
        self.assertGreater(keywords["Occurrences"].min(), 0)

    def test_chunk_lengths_are_loaded_for_histogram(self):
        lengths = load_chunk_lengths(self.chunks_file)

        self.assertEqual(lengths["Longueur (caractères)"].tolist(), [23, 20])


if __name__ == "__main__":
    unittest.main()
