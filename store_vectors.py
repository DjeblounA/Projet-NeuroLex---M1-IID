import json
import sys
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from chromadb.errors import NotFoundError


ROOT = Path(__file__).resolve().parent
VECTORS_DIR = ROOT / "data" / "vectors"
DATABASE_DIR = ROOT / "data" / "chroma"
COLLECTION_NAME = "neurolex"
BATCH_SIZE = 256


def load_index() -> tuple[dict[str, Any], np.ndarray]:
    metadata = json.loads(
        (VECTORS_DIR / "chunks.json").read_text(encoding="utf-8")
    )
    chunks = metadata.get("chunks")
    vectors = np.load(VECTORS_DIR / "vectors.npy", allow_pickle=False)
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("chunks.json ne contient aucun passage")
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError(
            f"{len(chunks)} passages mais matrice de vecteurs {vectors.shape}"
        )
    if vectors.shape[1] != metadata.get("dimensions"):
        raise ValueError("La dimension des vecteurs ne correspond pas aux métadonnées")
    if not np.isfinite(vectors).all():
        raise ValueError("La matrice contient des valeurs non finies")

    ids = [chunk.get("chunk_id") for chunk in chunks]
    if any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in ids):
        raise ValueError("Chaque passage doit avoir un chunk_id non vide")
    if len(set(ids)) != len(ids):
        raise ValueError("Les chunk_id doivent être uniques")
    for chunk in chunks:
        if not chunk.get("texte", "").strip():
            raise ValueError(f"Le passage {chunk['chunk_id']} est vide")
        if not all(chunk.get(field) for field in ("source_id", "source", "format")):
            raise ValueError(
                f"Les métadonnées source/format manquent pour {chunk['chunk_id']}"
            )
    return metadata, vectors


def rebuild_collection(
    chunks: list[dict[str, Any]],
    vectors: np.ndarray,
    client: Any,
    model_name: str,
) -> int:
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError("Le nombre de vecteurs doit correspondre aux passages")
    if not chunks:
        raise ValueError("Impossible de créer une collection vide")
    if not np.isfinite(vectors).all():
        raise ValueError("La matrice contient des valeurs non finies")

    try:
        client.delete_collection(COLLECTION_NAME)
    except NotFoundError:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "modele_embedding": model_name},
    )

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        batch_vectors = vectors[start : start + BATCH_SIZE]
        metadatas = [
            {
                key: value
                for key, value in chunk.items()
                if key not in {"chunk_id", "texte"}
                and isinstance(value, (str, int, float, bool))
            }
            for chunk in batch
        ]
        collection.upsert(
            ids=[chunk["chunk_id"] for chunk in batch],
            embeddings=batch_vectors.tolist(),
            documents=[chunk["texte"] for chunk in batch],
            metadatas=metadatas,
        )
    return collection.count()


def main() -> int:
    try:
        metadata, vectors = load_index()
        client = chromadb.PersistentClient(path=str(DATABASE_DIR))
        count = rebuild_collection(
            metadata["chunks"],
            vectors,
            client,
            metadata["modele"],
        )
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as error:
        print(f"ERREUR : {error}", file=sys.stderr)
        return 1

    print(f"Collection locale : {COLLECTION_NAME}")
    print(f"Passages stockés : {count}")
    print(f"Dimensions : {vectors.shape[1]}")
    print(f"Base persistante : {DATABASE_DIR.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
