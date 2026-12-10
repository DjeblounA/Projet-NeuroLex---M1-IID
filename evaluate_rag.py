import argparse
import re
from pathlib import Path
from typing import Any

import httpx


ROOT = Path(__file__).resolve().parent
QUESTIONS_FILE = ROOT / "questions.md"
NO_ANSWER = "Je ne sais pas d'après les documents."
QUESTION_PATTERN = re.compile(r"(?m)^\d+\.\s+")
EXPECTED_SOURCE_PATTERN = re.compile(r"Source\s*:\s*`(S\d+)`")
CITATION_PATTERN = re.compile(r"\[(\d+)\]")
SOURCE_ID_PATTERN = re.compile(r"^(S\d+)-")


def load_questions(path: Path = QUESTIONS_FILE) -> list[dict[str, str]]:
    content = path.read_text(encoding="utf-8")
    questions = []
    for block in QUESTION_PATTERN.split(content)[1:]:
        question_match = re.search(r"\*\*(.+?)\*\*", block, re.DOTALL)
        source_match = EXPECTED_SOURCE_PATTERN.search(block)
        if question_match and source_match:
            questions.append(
                {
                    "question": question_match.group(1).strip(),
                    "source_id": source_match.group(1),
                }
            )
    if not questions:
        raise ValueError(f"Aucune question de validation trouvée dans {path}")
    return questions


def evaluate_response(
    question: dict[str, str], payload: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("La réponse de l'API doit être un objet JSON.")
    answer = payload.get("reponse")
    sources = payload.get("sources")
    if not isinstance(answer, str) or not isinstance(sources, list):
        raise ValueError("La réponse de l'API doit contenir reponse et sources.")

    source_ids = []
    source_citations = set()
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("L'API a renvoyé une source invalide.")
        source_id = source.get("id")
        citation = source.get("citation")
        if not isinstance(source_id, str) or not isinstance(citation, int):
            raise ValueError("Une source ne contient pas d'identifiant ou de citation.")
        source_match = SOURCE_ID_PATTERN.match(source_id)
        if source_match:
            source_ids.append(source_match.group(1))
        source_citations.add(citation)

    inline_citations = {int(value) for value in CITATION_PATTERN.findall(answer)}
    return {
        "question": question["question"],
        "expected_source_id": question["source_id"],
        "source_ids": sorted(set(source_ids)),
        "source_found": question["source_id"] in source_ids,
        "citation_consistent": inline_citations == source_citations,
        "abstained": answer.strip() == NO_ANSWER,
        "answer": answer,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Teste le RAG local avec les dix questions de questions.md."
    )
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--k", type=int, default=4, choices=range(1, 11))
    parser.add_argument("--timeout", type=float, default=180.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.timeout <= 0:
        raise ValueError("Le délai d'attente doit être supérieur à zéro.")

    results = []
    for index, question in enumerate(load_questions(), start=1):
        response = httpx.post(
            f"{args.api_url.rstrip('/')}/chat",
            json={"question": question["question"], "k": args.k},
            timeout=args.timeout,
        )
        response.raise_for_status()
        result = evaluate_response(question, response.json())
        results.append(result)
        sources = ", ".join(result["source_ids"]) or "aucune"
        print(
            f"[{index:02d}] attendu {result['expected_source_id']} | "
            f"cité(s) {sources} | "
            f"source {'OK' if result['source_found'] else 'ABSENTE'} | "
            f"citations {'OK' if result['citation_consistent'] else 'À VÉRIFIER'}"
        )
        print(f"     {result['answer']}")

    total = len(results)
    print(
        f"\nSource attendue citée : "
        f"{sum(result['source_found'] for result in results)}/{total}"
    )
    print(
        f"Citations cohérentes avec les sources renvoyées : "
        f"{sum(result['citation_consistent'] for result in results)}/{total}"
    )
    print(f"Abstentions : {sum(result['abstained'] for result in results)}/{total}")
    print(
        "Ces indicateurs vérifient le rappel de source et la cohérence des "
        "numéros de citation; ils ne valident pas l'exactitude juridique."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
