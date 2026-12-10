import csv
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCES_FILE = ROOT / "sources.csv"
MIN_DOCUMENTS = 20
MAX_DOCUMENTS = 50


def main() -> int:
    with SOURCES_FILE.open(encoding="utf-8-sig", newline="") as file:
        sources = list(csv.DictReader(file, delimiter=";"))

    missing_columns = {
        "id",
        "url",
        "fichier_local_cible",
    } - set(sources[0] if sources else ())
    if missing_columns:
        print(f"Colonnes manquantes dans sources.csv : {', '.join(sorted(missing_columns))}")
        return 1

    missing_files = []
    unavailable_files = []
    converted_files = []
    formats = Counter()
    document_count = 0
    for source in sources:
        target = ROOT / Path(source["fichier_local_cible"])
        status = (source.get("statut_collecte") or "").strip()
        if not target.is_file():
            if status == "indisponible_403":
                unavailable_files.append(source["id"])
            elif status.startswith("converti_depuis_"):
                continue
            else:
                missing_files.append(source["fichier_local_cible"])
            continue
        if status.startswith("converti_depuis_"):
            converted_files.append(source["id"])
            continue
        document_count += 1
        formats[target.suffix.lower()] += 1

    problems = []
    if document_count < MIN_DOCUMENTS:
        problems.append(
            f"{document_count}/{MIN_DOCUMENTS} documents distincts minimum"
        )
    if document_count > MAX_DOCUMENTS:
        problems.append(
            f"{document_count}/{MAX_DOCUMENTS} documents distincts maximum"
        )
    if missing_files:
        problems.append(f"{len(missing_files)} fichier(s) source attendu(s) absent(s)")

    print(f"Sources au registre : {len(sources)}")
    print(f"Documents sources locaux distincts : {document_count}")
    print(
        "Formats des sources : "
        + (
            ", ".join(f"{ext}={count}" for ext, count in sorted(formats.items()))
            or "aucun"
        )
    )
    if converted_files:
        print(
            "Copies de travail converties (hors décompte des documents) : "
            + ", ".join(converted_files)
        )
    if missing_files:
        print(f"Fichiers à télécharger : {len(missing_files)}")
        for path in missing_files:
            print(f"  - {path}")
    if unavailable_files:
        print(
            "Sources indisponibles (HTTP 403 Légifrance, non comptées) : "
            + ", ".join(unavailable_files)
        )
    if problems:
        print("Corpus incomplet : " + "; ".join(problems))
        return 1

    print(
        f"Corpus conforme : de {MIN_DOCUMENTS} à {MAX_DOCUMENTS} "
        "documents sources locaux."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
