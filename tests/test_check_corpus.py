import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import check_corpus


class CorpusCheckTests(unittest.TestCase):
    def test_requires_twenty_local_documents(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_directory = root / "data"
            data_directory.mkdir()
            sources_file = root / "sources.csv"

            def write_sources(count):
                with sources_file.open("w", encoding="utf-8", newline="") as file:
                    writer = csv.DictWriter(
                        file,
                        fieldnames=["id", "url", "fichier_local_cible"],
                        delimiter=";",
                    )
                    writer.writeheader()
                    for index in range(count):
                        target = f"data/S{index:02d}.html"
                        (root / target).write_text("source", encoding="utf-8")
                        writer.writerow(
                            {
                                "id": f"S{index:02d}",
                                "url": "https://example.test",
                                "fichier_local_cible": target,
                            }
                        )

            with (
                patch.object(check_corpus, "ROOT", root),
                patch.object(check_corpus, "SOURCES_FILE", sources_file),
            ):
                write_sources(19)
                self.assertEqual(check_corpus.main(), 1)

                write_sources(20)
                self.assertEqual(check_corpus.main(), 0)

                write_sources(51)
                self.assertEqual(check_corpus.main(), 1)


if __name__ == "__main__":
    unittest.main()
