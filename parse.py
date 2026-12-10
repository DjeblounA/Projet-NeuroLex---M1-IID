import csv
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup
from docx import Document
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parent
SOURCES_FILE = ROOT / "sources.csv"
OUTPUT_DIR = ROOT / "data" / "clean"
SUPPORTED_FORMATS = {".pdf", ".html", ".docx", ".txt"}
REMOVED_HTML_TAGS = (
    "script",
    "style",
    "nav",
    "footer",
    "header",
    "noscript",
    "svg",
)
HTML_BLOCK_TAGS = (
    "p",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "blockquote",
    "pre",
    "td",
    "th",
)


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u00ad", "")
    text = re.sub(r"(?<=[^\W\d_])-\s*\n\s*(?=[^\W\d_])", "", text)

    paragraphs = []
    current_lines = []
    for raw_line in text.split("\n"):
        line = re.sub(r"[ \t\f\v]+", " ", raw_line).strip()
        if not line:
            if current_lines:
                paragraphs.append(" ".join(current_lines))
                current_lines = []
            continue
        if re.fullmatch(r"\d{1,4}", line):
            continue
        current_lines.append(line)

    if current_lines:
        paragraphs.append(" ".join(current_lines))
    return "\n\n".join(paragraphs).strip()


def read_html(path: Path) -> str:
    soup = BeautifulSoup(path.read_text(encoding="utf-8-sig"), "html.parser")
    for tag in soup.find_all(REMOVED_HTML_TAGS):
        tag.decompose()

    blocks = []
    for tag in soup.find_all(HTML_BLOCK_TAGS):
        if tag.find_parent(HTML_BLOCK_TAGS):
            continue
        block = tag.get_text(" ", strip=True)
        if block:
            blocks.append(block)
    if not blocks:
        blocks = [soup.get_text(" ", strip=True)]
    return clean_text("\n\n".join(blocks))


def read_pdf_with_pages(path: Path) -> tuple[str, list[dict[str, int]]]:
    reader = PdfReader(str(path))
    if not reader.pages:
        raise ValueError("le PDF ne contient aucune page")

    pages = [(page.extract_text() or "").splitlines() for page in reader.pages]
    normalized_lines = [
        {re.sub(r"\s+", " ", line).strip() for line in lines if line.strip()}
        for lines in pages
    ]
    line_counts = Counter(line for lines in normalized_lines for line in lines)
    threshold = max(2, math.ceil(len(pages) / 2))
    repeated_lines = {
        line for line, count in line_counts.items() if count >= threshold
    }

    filtered_pages = []
    for lines in pages:
        filtered_pages.append(
            [
                line
                for line in lines
                if re.sub(r"\s+", " ", line).strip() not in repeated_lines
            ]
        )

    text_parts = []
    page_spans = []
    offset = 0
    for page_number, lines in enumerate(filtered_pages, start=1):
        page_text = clean_text("\n".join(lines))
        if not page_text:
            continue
        if text_parts:
            text_parts.append("\n\n")
            offset += 2
        start = offset
        text_parts.append(page_text)
        offset += len(page_text)
        page_spans.append(
            {"page": page_number, "start_char": start, "end_char": offset}
        )
    return "".join(text_parts), page_spans


def read_pdf(path: Path) -> str:
    return read_pdf_with_pages(path)[0]


def read_docx(path: Path) -> str:
    document = Document(path)
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return clean_text("\n\n".join(parts))


def read_txt(path: Path) -> str:
    return clean_text(path.read_text(encoding="utf-8-sig"))


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    readers = {
        ".html": read_html,
        ".pdf": read_pdf,
        ".docx": read_docx,
        ".txt": read_txt,
    }
    if suffix not in SUPPORTED_FORMATS:
        raise ValueError(f"format non pris en charge : {suffix or '(aucune extension)'}")
    text = readers[suffix](path)
    if not text:
        raise ValueError("aucun texte extractible")
    return text


def main() -> int:
    with SOURCES_FILE.open(encoding="utf-8-sig", newline="") as file:
        sources = list(csv.DictReader(file, delimiter=";"))

    if not sources or not {"id", "fichier_local_cible"} <= set(sources[0]):
        print("ERREUR : sources.csv doit contenir les colonnes id et fichier_local_cible.")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    processed = 0
    errors = []
    unavailable = []

    for source in sources:
        relative_path = source["fichier_local_cible"].strip()
        path = ROOT / Path(relative_path)
        if not path.is_file():
            if (source.get("statut_collecte") or "").strip() == "indisponible_403":
                unavailable.append(source["id"])
            else:
                errors.append(f"{source['id']} : fichier absent ({relative_path})")
            continue

        try:
            if path.suffix.lower() == ".pdf":
                text, page_spans = read_pdf_with_pages(path)
                if not text:
                    raise ValueError("aucun texte extractible")
            else:
                text = extract_text(path)
                page_spans = []
        except (OSError, UnicodeError, ValueError) as error:
            errors.append(f"{source['id']} : {error}")
            continue

        result = {
            "id": source["id"],
            "source": path.name,
            "format": path.suffix.lower().lstrip("."),
            "date_traitement": date.today().isoformat(),
            "nb_caracteres": len(text),
            "titre": source.get("titre", ""),
            "auteur_ou_editeur": source.get("auteur_ou_editeur", ""),
            "annee": source.get("annee", ""),
            "type_source": source.get("type_source", ""),
            "url": source.get("url", ""),
            "statut_collecte": source.get("statut_collecte") or "source_originale",
            "pages": page_spans,
            "texte": text,
        }
        output_path = OUTPUT_DIR / f"{source['id']}.json"
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        processed += 1

    print(f"Documents traités : {processed}")
    print(f"Fichiers JSON créés dans : {OUTPUT_DIR.relative_to(ROOT)}")
    if unavailable:
        print(
            "AVERTISSEMENT : sources non disponibles (HTTP 403 Légifrance) : "
            + ", ".join(unavailable)
        )
    for error in errors:
        print(f"ERREUR : {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
