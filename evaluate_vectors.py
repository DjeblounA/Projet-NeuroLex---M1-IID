import argparse
import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval import HybridRetriever
from vectorize import MODEL_NAME


ROOT = Path(__file__).resolve().parent
QUESTIONS_FILE = ROOT / "questions.md"
DEFAULT_VECTORS_DIR = ROOT / "data" / "vectors"


def load_questions() -> list[dict[str, str]]:
    content = QUESTIONS_FILE.read_text(encoding="utf-8")
    blocks = re.split(r"(?m)^\d+\.\s+", content)[1:]
    questions = []
    for block in blocks:
        question_match = re.search(r"\*\*(.+?)\*\*", block, re.DOTALL)
        source_match = re.search(r"Source\s*:\s*`(S\d+)`", block)
        if question_match and source_match:
            questions.append(
                {
                    "question": question_match.group(1).strip(),
                    "source_id": source_match.group(1),
                }
            )
    if not questions:
        raise ValueError(f"Aucune question de validation trouvée dans {QUESTIONS_FILE}")
    return questions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare le rappel vectoriel et hybride sur les questions de validation."
        )
    )
    parser.add_argument("--vectors-dir", type=Path, default=DEFAULT_VECTORS_DIR)
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("top-k doit être supérieur à zéro")

    chunks_path = args.vectors_dir / "chunks.json"
    vectors_path = args.vectors_dir / "vectors.npy"
    metadata = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks = metadata["chunks"]
    vectors = np.load(vectors_path, allow_pickle=False)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError(
            f"Les vecteurs {vectors.shape} ne correspondent pas aux "
            f"{len(chunks)} passages"
        )

    questions = load_questions()
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    model.max_seq_length = int(
        metadata.get("longueur_max_tokens", model.max_seq_length)
    )
    query_vectors = model.encode(
        [item["question"] for item in questions],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    if query_vectors.shape[1] != vectors.shape[1]:
        raise ValueError(
            f"Dimension de requête {query_vectors.shape[1]} différente de "
            f"celle des documents {vectors.shape[1]}"
        )

    retriever = HybridRetriever(chunks, vectors)
    vector_hits = 0
    hybrid_hits = 0
    for question, query_vector in zip(questions, query_vectors):
        scores = vectors @ query_vector
        top_indices = np.argsort(-scores)[: args.top_k]
        top_sources = [chunks[index]["source_id"] for index in top_indices]
        expected = question["source_id"]
        vector_hit = expected in top_sources
        vector_hits += int(vector_hit)
        rank_indices = np.flatnonzero(
            np.asarray([chunk["source_id"] == expected for chunk in chunks])[
                np.argsort(-scores)
            ]
        )
        rank = int(rank_indices[0]) + 1 if rank_indices.size else None
        hybrid_results = retriever.search(
            question["question"],
            query_vector,
            args.top_k,
        )
        hybrid_sources = [
            result.chunk["source_id"] for result in hybrid_results
        ]
        hybrid_hit = expected in hybrid_sources
        hybrid_hits += int(hybrid_hit)
        hybrid_rank = next(
            (
                index
                for index, result in enumerate(hybrid_results, start=1)
                if result.chunk["source_id"] == expected
            ),
            None,
        )
        print(
            f"{expected} | rang vectoriel : {rank} | "
            f"rang hybride : {hybrid_rank} | "
            f"top vectoriel : {', '.join(top_sources)} | "
            f"top hybride : {', '.join(hybrid_sources)}"
        )

    print(
        f"Rappel vectoriel au top-{args.top_k} : "
        f"{vector_hits}/{len(questions)}"
    )
    print(
        f"Rappel hybride au top-{args.top_k} : "
        f"{hybrid_hits}/{len(questions)}"
    )
    print(
        f"Configuration évaluée : {metadata['chunk_size']} caractères, "
        f"overlap {metadata['overlap']}"
    )
    return 0


if __name__ == "__main__":
    main()
