import unittest

import chromadb
import numpy as np

from store_vectors import COLLECTION_NAME, rebuild_collection


class RebuildCollectionTests(unittest.TestCase):
    def test_persists_documents_vectors_and_source_metadata(self):
        chunks = [
            {
                "chunk_id": "S01-000000",
                "source_id": "S01",
                "source": "directive.html",
                "format": "html",
                "texte": "Premier passage juridique.",
                "chunk_index": 0,
            },
            {
                "chunk_id": "S02-000000",
                "source_id": "S02",
                "source": "reglement.html",
                "format": "html",
                "texte": "Second passage juridique.",
                "chunk_index": 0,
            },
        ]
        vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

        client = chromadb.EphemeralClient()
        self.assertEqual(
            rebuild_collection(chunks, vectors, client, "test-model"),
            2,
        )
        collection = client.get_collection(COLLECTION_NAME)
        stored = collection.get(
            ids=["S01-000000"],
            include=["documents", "metadatas"],
        )

        self.assertEqual(stored["documents"], ["Premier passage juridique."])
        self.assertEqual(stored["metadatas"][0]["source"], "directive.html")
        self.assertEqual(stored["metadatas"][0]["format"], "html")

    def test_rebuild_replaces_old_collection_contents(self):
        client = chromadb.EphemeralClient()
        rebuild_collection(
            [
                {
                    "chunk_id": "old",
                    "source_id": "S01",
                    "source": "old.html",
                    "format": "html",
                    "texte": "Ancien passage.",
                }
            ],
            np.asarray([[1.0, 0.0]], dtype=np.float32),
            client,
            "test-model",
        )
        count = rebuild_collection(
            [
                {
                    "chunk_id": "new",
                    "source_id": "S02",
                    "source": "new.html",
                    "format": "html",
                    "texte": "Nouveau passage.",
                }
            ],
            np.asarray([[0.0, 1.0]], dtype=np.float32),
            client,
            "test-model",
        )

        collection = client.get_collection(COLLECTION_NAME)
        self.assertEqual(count, 1)
        self.assertEqual(collection.get()["ids"], ["new"])


if __name__ == "__main__":
    unittest.main()
