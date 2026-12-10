import tempfile
import unittest
from pathlib import Path

from docx import Document

from parse import clean_text, extract_text


class CleanTextTests(unittest.TestCase):
    def test_joins_hyphenated_words_and_wrapped_lines(self):
        self.assertEqual(
            clean_text("photo-\ngraphique atteint 20   GW.\n\n12\n"),
            "photographique atteint 20 GW.",
        )

    def test_removes_html_navigation_and_preserves_paragraphs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.html"
            path.write_text(
                "<html><nav>Menu</nav><main><h1>Titre</h1>"
                "<p>Premier paragraphe.</p><p>Second paragraphe.</p></main></html>",
                encoding="utf-8",
            )
            self.assertEqual(
                extract_text(path),
                "Titre\n\nPremier paragraphe.\n\nSecond paragraphe.",
            )

    def test_reads_utf8_text_and_word_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            txt_path = folder / "source.txt"
            txt_path.write_text("Droit d’auteur.\n", encoding="utf-8")
            self.assertEqual(extract_text(txt_path), "Droit d’auteur.")

            docx_path = folder / "source.docx"
            document = Document()
            document.add_paragraph("Création originale.")
            document.save(docx_path)
            self.assertEqual(extract_text(docx_path), "Création originale.")


if __name__ == "__main__":
    unittest.main()
