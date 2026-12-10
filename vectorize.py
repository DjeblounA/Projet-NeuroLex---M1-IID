import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from chunking import pages_for_range, split_text


ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "data" / "vectors"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MAX_SEQUENCE_LENGTH = 384


def load_documents() -> list[dict]:
    documents = []
    skipped_conversions = 0
    for path in sorted(INPUT_DIR.glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("statut_collecte", "").startswith("converti_depuis_"):
            skipped_conversions += 1
            continue
        if not document.get("texte", "").strip():
            raise ValueError(f"{path.name} ne contient pas de texte")
        documents.append(document)
    if not documents:
        raise ValueError(f"Aucun JSON trouvé dans {INPUT_DIR}")
    if skipped_conversions:
        print(f"Copies converties non indexées : {skipped_conversions}")
    return documents


def build_chunks(
    documents: list[dict], chunk_size: int, overlap: int
) -> list[dict]:
    chunks = []
    for document in documents:
        for index, chunk in enumerate(
            split_text(document["texte"], chunk_size=chunk_size, overlap=overlap)
        ):
            record = {
                "chunk_id": f"{document['id']}-{index:06d}",
                "source_id": document["id"],
                "source": document["source"],
                "titre": document.get("titre", ""),
                "type_source": document.get("type_source", ""),
                "format": document.get("format", ""),
                "url": document.get("url", ""),
                "chunk_index": index,
                "start_char": chunk["start_char"],
                "end_char": chunk["end_char"],
                "nb_caracteres": len(chunk["text"]),
                "texte": chunk["text"],
            }
            page_numbers = pages_for_range(
                chunk["start_char"],
                chunk["end_char"],
                document.get("pages", []),
            )
            if page_numbers:
                record["page"] = (
                    str(page_numbers[0])
                    if len(page_numbers) == 1
                    else f"{page_numbers[0]}-{page_numbers[-1]}"
                )
                record["page_start"] = page_numbers[0]
                record["page_end"] = page_numbers[-1]
            chunks.append(record)
    if not chunks:
        raise ValueError("Aucun passage n'a été produit")
    return chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Découpe le corpus et calcule des embeddings locaux."
    )
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        documents = load_documents()
        chunks = build_chunks(documents, args.chunk_size, args.overlap)
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as error:
        print(f"ERREUR : {error}", file=sys.stderr)
        return 1

    print(
        f"Chargement local du modèle {MODEL_NAME} sur CPU "
        "(le premier lancement peut télécharger ses poids)."
    )
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    model.max_seq_length = MAX_SEQUENCE_LENGTH
    texts = [chunk["texte"] for chunk in chunks]
    token_lengths = [
        len(token_ids)
        for token_ids in model.tokenizer(
            texts,
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )["input_ids"]
    ]
    too_long = sum(length > MAX_SEQUENCE_LENGTH for length in token_lengths)
    if too_long:
        raise ValueError(
            f"{too_long} passages dépassent la limite de "
            f"{MAX_SEQUENCE_LENGTH} tokens; réduisez --chunk-size"
        )
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise RuntimeError(
            f"Forme d'embeddings inattendue : {vectors.shape}; "
            f"{len(chunks)} passages attendus"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    vectors_path = args.output_dir / "vectors.npy"
    chunks_path = args.output_dir / "chunks.json"
    np.save(vectors_path, vectors)
    chunks_data = {
        "date_traitement": date.today().isoformat(),
        "modele": MODEL_NAME,
        "longueur_max_tokens": MAX_SEQUENCE_LENGTH,
        "dimensions": int(vectors.shape[1]),
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "nb_chunks": len(chunks),
        "fichier_vecteurs": vectors_path.name,
        "chunks": chunks,
    }
    chunks_path.write_text(
        json.dumps(chunks_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Documents sources : {len(documents)}")
    print(f"Passages vectorisés : {len(chunks)}")
    print(f"Dimensions : {vectors.shape[1]}")
    print(f"Vecteurs : {vectors_path}")
    print(f"Métadonnées et passages : {chunks_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
