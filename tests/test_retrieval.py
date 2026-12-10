import unittest

import numpy as np

from retrieval import HybridRetriever


class HybridRetrieverTests(unittest.TestCase):
    def test_exact_legal_terms_can_outweigh_an_unrelated_vector_match(self):
        chunks = [
            {
                "chunk_id": "S01-000000",
                "source_id": "S01",
                "titre": "Directive 2019/790",
                "texte": "Article 3. Fouille de textes et de données.",
            },
            {
                "chunk_id": "S02-000000",
                "source_id": "S02",
                "titre": "Autre texte",
                "texte": "Règles générales sans rapport avec la question.",
            },
        ]
        vectors = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        retriever = HybridRetriever(chunks, vectors)

        result = retriever.search(
            "Article 3 de la directive 2019/790 sur la fouille de textes et de données",
            np.asarray([1.0, 0.0], dtype=np.float32),
            limit=1,
        )

        self.assertEqual(result[0].chunk["chunk_id"], "S01-000000")

    def test_explicit_directive_article_prefers_its_own_provision(self):
        chunks = [
            {
                "chunk_id": "S03-000001",
                "source_id": "S03",
                "titre": "Directive 2001/29/CE sur le droit d'auteur",
                "texte": (
                    "CHAPITRE II\n\nArticle 2\nDroit de reproduction\n"
                    "Les États membres prévoient un droit exclusif."
                ),
            },
            {
                "chunk_id": "S13-000001",
                "source_id": "S13",
                "titre": "Arrêt C-476/17, Pelham",
                "texte": (
                    "L'article 2 de la directive 2001/29/CE est interprété "
                    "dans le cadre du présent arrêt."
                ),
            },
        ]
        vectors = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        retriever = HybridRetriever(chunks, vectors)

        result = retriever.search(
            "Quels actes l'article 2 de la directive 2001/29/CE réserve-t-il ?",
            np.asarray([1.0, 0.0], dtype=np.float32),
            limit=1,
        )

        self.assertEqual(result[0].chunk["chunk_id"], "S03-000001")

    def test_accented_regulation_reference_finds_its_direct_provision(self):
        chunks = [
            {
                "chunk_id": "S02-000000",
                "source_id": "S02",
                "chunk_index": 0,
                "titre": "Règlement (UE) 2024/1689",
                "texte": "Article 53 Obligations des fournisseurs de modèles d’IA.",
            },
            {
                "chunk_id": "S16-000000",
                "source_id": "S16",
                "chunk_index": 0,
                "titre": "Décision sur l’intelligence artificielle",
                "texte": "Obligations de respect du droit d'auteur et d'entraînement.",
            },
        ]
        vectors = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        retriever = HybridRetriever(chunks, vectors)

        result = retriever.search(
            "Quelles obligations impose l'article 53 du règlement (UE) 2024/1689 ?",
            np.asarray([1.0, 0.0], dtype=np.float32),
            limit=1,
        )

        self.assertEqual(result[0].chunk["chunk_id"], "S02-000000")

    def test_code_article_reference_finds_its_direct_provision(self):
        chunks = [
            {
                "chunk_id": "S07-000000",
                "source_id": "S07",
                "chunk_index": 0,
                "titre": "Code de la propriété intellectuelle — sélection d’articles",
                "texte": (
                    "Article L122-5-3\n"
                    "Fouille de textes et de données.\n"
                ),
            },
            {
                "chunk_id": "S07-000001",
                "source_id": "S07",
                "chunk_index": 1,
                "titre": "Code de la propriété intellectuelle — sélection d’articles",
                "texte": (
                    "III.- Des copies ou reproductions numériques d’œuvres "
                    "peuvent être réalisées en vue de fouilles."
                ),
            },
            {
                "chunk_id": "S25-000000",
                "source_id": "S25",
                "titre": "Rapport institutionnel",
                "texte": "La fouille de textes et de données concerne le droit d’auteur.",
            },
        ]
        vectors = np.asarray(
            [[0.0, 1.0], [0.1, 0.9], [1.0, 0.0]],
            dtype=np.float32,
        )
        retriever = HybridRetriever(chunks, vectors)

        direct_indices = retriever._direct_provision_indices(
            "Selon l’article L. 122-5-3 du Code de la propriété intellectuelle, "
            "quelles règles s’appliquent à la fouille ?"
        )
        self.assertIn(0, direct_indices)

        result = retriever.search(
            "Selon l’article L. 122-5-3 du Code de la propriété intellectuelle, "
            "quelles règles s’appliquent à la fouille ?",
            np.asarray([1.0, 0.0], dtype=np.float32),
            limit=1,
        )

        self.assertEqual(result[0].chunk["chunk_id"], "S07-000000")

    def test_code_roman_paragraph_reference_selects_the_requested_provision(self):
        title = "Code de la propriété intellectuelle — sélection d’articles"
        chunks = [
            {
                "chunk_id": "S07-000000",
                "source_id": "S07",
                "chunk_index": 0,
                "titre": title,
                "texte": "Article L122-5-3\nI.- Définition de la fouille.",
            },
            {
                "chunk_id": "S07-000001",
                "source_id": "S07",
                "chunk_index": 1,
                "titre": title,
                "texte": "II.- Fouille à des fins de recherche scientifique.",
            },
            {
                "chunk_id": "S07-000002",
                "source_id": "S07",
                "chunk_index": 2,
                "titre": title,
                "texte": (
                    "III.- Des copies peuvent être réalisées sauf si l'auteur "
                    "s'y est opposé de manière appropriée."
                ),
            },
            {
                "chunk_id": "S07-000003",
                "source_id": "S07",
                "chunk_index": 3,
                "titre": title,
                "texte": "Article L122-5-4\nAutre exception.",
            },
        ]
        vectors = np.asarray(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]],
            dtype=np.float32,
        )
        retriever = HybridRetriever(chunks, vectors)

        result = retriever.search(
            "Que prévoit l'article L. 122-5-3, paragraphe III ?",
            np.asarray([1.0, 0.0], dtype=np.float32),
            limit=1,
        )

        self.assertEqual(result[0].chunk["chunk_id"], "S07-000002")

    def test_article_heading_near_chunk_end_anchors_to_following_text(self):
        chunks = [
            {
                "chunk_id": "S02-000000",
                "source_id": "S02",
                "chunk_index": 0,
                "titre": "Règlement (UE) 2024/1689",
                "texte": (
                    "Ancien contenu sur la désignation. " * 12
                    + "\nArticle 53 Obligations des fournisseurs de modèles d’IA."
                ),
            },
            {
                "chunk_id": "S02-000001",
                "source_id": "S02",
                "chunk_index": 1,
                "titre": "Règlement (UE) 2024/1689",
                "texte": "Obligations de droit d’auteur et résumé des contenus d’entraînement.",
            },
            {
                "chunk_id": "S16-000000",
                "source_id": "S16",
                "chunk_index": 0,
                "titre": "Document sans rapport",
                "texte": "Autre passage.",
            },
        ]
        vectors = np.asarray(
            [[0.0, 1.0], [0.1, 0.9], [1.0, 0.0]],
            dtype=np.float32,
        )
        retriever = HybridRetriever(chunks, vectors)

        result = retriever.search(
            "Quelles obligations l'article 53 du règlement (UE) 2024/1689 "
            "impose-t-il sur le droit d'auteur ?",
            np.asarray([1.0, 0.0], dtype=np.float32),
            limit=1,
        )

        self.assertEqual(result[0].chunk["chunk_id"], "S02-000001")

    def test_explicit_article_reference_covers_chunks_after_its_heading(self):
        chunks = [
            {
                "chunk_id": "S03-000000",
                "source_id": "S03",
                "chunk_index": 0,
                "titre": "Directive 2001/29/CE",
                "texte": "Article 5 Exceptions et limitations.",
            },
            {
                "chunk_id": "S03-000001",
                "source_id": "S03",
                "chunk_index": 1,
                "titre": "Directive 2001/29/CE",
                "texte": "3. Les États membres prévoient une exception dans les cas suivants.",
            },
            {
                "chunk_id": "S03-000002",
                "source_id": "S03",
                "chunk_index": 2,
                "titre": "Directive 2001/29/CE",
                "texte": "a) Critère initial. b) Critère suivant. c) Autre critère.",
            },
            {
                "chunk_id": "S03-000003",
                "source_id": "S03",
                "chunk_index": 3,
                "titre": "Directive 2001/29/CE",
                "texte": "d) Citations à des fins de critique, œuvre licite, source indiquée et bons usages.",
            },
            {
                "chunk_id": "S18-000000",
                "source_id": "S18",
                "chunk_index": 0,
                "titre": "Arrêt C-516/17, Spiegel Online",
                "texte": "Article 5 paragraphe 3 point d citation licite, conditions, critique.",
            },
        ]
        vectors = np.asarray(
            [
                [0.0, 1.0],
                [0.1, 0.9],
                [0.2, 0.8],
                [0.3, 0.7],
                [1.0, 0.0],
            ],
            dtype=np.float32,
        )
        retriever = HybridRetriever(chunks, vectors)

        result = retriever.search(
            "Quelles conditions l'article 5, paragraphe 3, point d), "
            "de la directive 2001/29/CE fixe-t-il à l'exception de citation ?",
            np.asarray([1.0, 0.0], dtype=np.float32),
            limit=1,
        )

        self.assertEqual(result[0].chunk["chunk_id"], "S03-000003")

    def test_following_context_never_crosses_source_documents(self):
        chunks = [
            {
                "chunk_id": "S01-000000",
                "source_id": "S01",
                "chunk_index": 0,
                "texte": "Article 3. Fouille de textes et de données.",
            },
            {
                "chunk_id": "S01-000001",
                "source_id": "S01",
                "chunk_index": 1,
                "texte": "Les copies sont conservées pour la recherche scientifique.",
            },
            {
                "chunk_id": "S02-000001",
                "source_id": "S02",
                "chunk_index": 1,
                "texte": "Passage d'un autre document.",
            },
        ]
        vectors = np.asarray(
            [[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]],
            dtype=np.float32,
        )
        retriever = HybridRetriever(chunks, vectors)
        hits = retriever.search(
            "Article 3 fouille de textes",
            np.asarray([1.0, 0.0], dtype=np.float32),
            limit=1,
        )

        expanded = retriever.expand_with_following_chunks(
            "Article 3 fouille de textes",
            np.asarray([1.0, 0.0], dtype=np.float32),
            hits,
            max_total=3,
        )

        self.assertEqual(
            [passage.chunk["chunk_id"] for passage in expanded],
            ["S01-000000", "S01-000001"],
        )
        self.assertTrue(expanded[1].contextual)

        capped = retriever.expand_with_following_chunks(
            "Article 3 fouille de textes",
            np.asarray([1.0, 0.0], dtype=np.float32),
            hits,
            max_total=1,
        )
        self.assertEqual(len(capped), 1)

    def test_following_context_keeps_text_before_next_article_heading(self):
        chunks = [
            {
                "chunk_id": "S01-000000",
                "source_id": "S01",
                "chunk_index": 0,
                "texte": "Article 4. Exception de fouille de textes.",
            },
            {
                "chunk_id": "S01-000001",
                "source_id": "S01",
                "chunk_index": 1,
                "texte": (
                    "Les droits sont réservés de manière appropriée, notamment "
                    "par des procédés lisibles par machine. "
                    "Article 5. Utilisation dans l’enseignement."
                ),
            },
        ]
        vectors = np.asarray([[1.0, 0.0], [0.9, 0.1]], dtype=np.float32)
        retriever = HybridRetriever(chunks, vectors)
        hits = retriever.search(
            "Que prévoit l'article 4 ?",
            np.asarray([1.0, 0.0], dtype=np.float32),
            limit=1,
        )

        expanded = retriever.expand_with_following_chunks(
            "Que prévoit l'article 4 ?",
            np.asarray([1.0, 0.0], dtype=np.float32),
            hits,
            max_total=3,
        )

        self.assertEqual(len(expanded), 2)
        self.assertIn("droits sont réservés", expanded[1].chunk["texte"])
        self.assertNotIn("Article 5", expanded[1].chunk["texte"])


if __name__ == "__main__":
    unittest.main()
