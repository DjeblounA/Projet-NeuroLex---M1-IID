import unittest
from unittest.mock import patch

import chromadb
import numpy as np
from fastapi.testclient import TestClient

from api import NO_ANSWER, SYSTEM_PROMPT, create_app, expand_retrieval_question
from store_vectors import COLLECTION_NAME
from chromadb.errors import NotFoundError


class FakeTokenizer:
    def __call__(self, texts, **kwargs):
        length = 385 if texts[0] == "question trop longue" else 3
        return {"input_ids": [[1] * length]}


class FakeModel:
    tokenizer = FakeTokenizer()

    def encode(self, texts, **kwargs):
        return np.asarray([[1.0, 0.0]], dtype=np.float32)


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = chromadb.EphemeralClient()
        try:
            self.client.delete_collection(COLLECTION_NAME)
        except NotFoundError:
            pass
        self.app = create_app(self.client, model_loader=FakeModel)
        self.http = TestClient(self.app)

    def index_chunks(self, chunks, vectors):
        metadata = {"chunks": chunks, "modele": "test-model"}
        with patch("api.load_index", return_value=(metadata, vectors)):
            return self.http.post("/index")

    def test_root_redirects_to_api_documentation(self):
        response = self.http.get("/", follow_redirects=False)

        self.assertEqual(response.status_code, 307)
        self.assertEqual(response.headers["location"], "/docs")

    def test_expands_broad_questions_with_copyright_concepts(self):
        output_query = expand_retrieval_question(
            "Ai-je le droit d’auteur sur une image créée entièrement par une IA ?"
        )
        training_query = expand_retrieval_question(
            "Est-ce légal d’entraîner une IA sur des images trouvées en ligne ?"
        )
        similarity_query = expand_retrieval_question(
            "Une image générée qui ressemble à une œuvre existante est-elle une atteinte ?"
        )
        ai_act_query = expand_retrieval_question(
            "Le règlement IA donne-t-il des droits sur un contenu généré ?"
        )
        unrelated_query = "Quelle est la capitale de la France ?"

        self.assertIn("production synthétique", output_query)
        self.assertIn("intervention humaine significative", output_query)
        self.assertIn("fouille de textes et de données", training_query)
        self.assertIn("réserve expresse des droits", training_query)
        self.assertIn("réservation lisible par machine", training_query)
        self.assertIn("reprise d'une œuvre existante", similarity_query)
        self.assertIn("ressemblance visuelle", similarity_query)
        self.assertIn("ressemble à une œuvre existante", similarity_query)
        self.assertIn("article 53", ai_act_query)
        self.assertEqual(expand_retrieval_question(unrelated_query), unrelated_query)

    def test_system_prompt_allows_partial_answers_with_explicit_limits(self):
        self.assertIn("réponse générale mais pas de trancher", SYSTEM_PROMPT)
        self.assertIn("sans ajouter de développements hors sujet", SYSTEM_PROMPT)
        self.assertIn(
            "comme ayant statué sur cette technologie",
            SYSTEM_PROMPT,
        )
        self.assertIn("S27 comme une synthèse interne", SYSTEM_PROMPT)
        self.assertIn("utilise uniquement les numéros présents", SYSTEM_PROMPT)
        self.assertIn("Les obligations du règlement IA ne confèrent pas", SYSTEM_PROMPT)

    def test_chat_defaults_to_multiple_passages_for_broader_questions(self):
        schema = self.http.get("/openapi.json").json()

        self.assertEqual(
            schema["components"]["schemas"]["ChatRequest"]["properties"]["k"][
                "default"
            ],
            4,
        )

    def test_general_chat_context_includes_distinct_relevant_sources(self):
        chunks = [
            {
                "chunk_id": "S24-000000",
                "source_id": "S24",
                "source": "cspla-output.pdf",
                "titre": "Rapport sur les productions IA",
                "type_source": "Rapport institutionnel",
                "format": "pdf",
                "chunk_index": 0,
                "texte": "Originalité d'une création générée avec une IA.",
            },
            {
                "chunk_id": "S24-000001",
                "source_id": "S24",
                "source": "cspla-output.pdf",
                "titre": "Rapport sur les productions IA",
                "type_source": "Rapport institutionnel",
                "format": "pdf",
                "chunk_index": 1,
                "texte": "La production synthétique sans apport humain.",
            },
            {
                "chunk_id": "S02-000000",
                "source_id": "S02",
                "source": "ai-act.html",
                "titre": "Règlement IA",
                "type_source": "Texte législatif UE",
                "format": "html",
                "chunk_index": 0,
                "texte": "Les obligations européennes des fournisseurs d'IA.",
            },
            {
                "chunk_id": "S01-000000",
                "source_id": "S01",
                "source": "directive-tdm.html",
                "titre": "Directive TDM",
                "type_source": "Texte législatif UE",
                "format": "html",
                "chunk_index": 0,
                "texte": "Les réserves de droits pour la fouille de textes.",
            },
            {
                "chunk_id": "S26-000000",
                "source_id": "S26",
                "source": "copyright-code.pdf",
                "titre": "Code de pratique — copyright",
                "type_source": "Code de pratique volontaire",
                "format": "pdf",
                "chunk_index": 0,
                "texte": "La politique copyright des fournisseurs de modèles.",
            },
        ]
        vectors = np.asarray(
            [
                [1.0, 0.0],
                [0.99, 0.1],
                [0.8, 0.6],
                [0.7, 0.7],
                [0.6, 0.8],
            ],
            dtype=np.float32,
        )
        self.assertEqual(self.index_chunks(chunks, vectors).status_code, 200)

        with patch("api.httpx.post") as ollama:
            ollama.return_value.json.return_value = {
                "message": {
                    "content": (
                        '{"answer": "Sources croisées [1] [2] [3] [4].", '
                        '"citations": [1, 2, 3, 4]}'
                    )
                }
            }
            response = self.http.post(
                "/chat",
                json={
                    "question": "Comment s'applique le droit d'auteur aux images IA ?"
                },
            )

        self.assertEqual(response.status_code, 200)
        prompt = ollama.call_args.kwargs["json"]["messages"][1]["content"]
        for source_title in (
            "Rapport sur les productions IA",
            "Règlement IA",
            "Directive TDM",
            "Code de pratique — copyright",
        ):
            self.assertIn(source_title, prompt)
        self.assertIn("nature : Rapport institutionnel", prompt)
        self.assertIn("nature : Code de pratique volontaire", prompt)

    def test_stats_reports_empty_collection_and_search_requires_index(self):
        stats = self.http.get("/stats")
        search = self.http.post("/search", json={"question": "droit d'auteur"})

        self.assertEqual(stats.status_code, 200)
        self.assertEqual(stats.json()["count"], 0)
        self.assertFalse(stats.json()["indexed"])
        self.assertEqual(search.status_code, 409)

    def test_index_stats_and_search_return_cited_passage(self):
        chunks = [
            {
                "chunk_id": "S09-000000",
                "source_id": "S09",
                "source": "Convention de Berne",
                "format": "pdf",
                "texte": "La présente Convention s'applique.",
                "page": "1",
                "page_start": 1,
                "page_end": 1,
            },
            {
                "chunk_id": "S02-000000",
                "source_id": "S02",
                "source": "Règlement européen",
                "format": "html",
                "texte": "Un autre passage.",
            },
        ]
        metadata = {
            "chunks": chunks,
            "modele": "test-model",
        }
        vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

        with patch("api.load_index", return_value=(metadata, vectors)):
            indexed = self.http.post("/index")

        stats = self.http.get("/stats")
        search = self.http.post(
            "/search",
            json={"question": "droit d'auteur", "top_k": 1},
        )

        self.assertEqual(indexed.status_code, 200)
        self.assertEqual(indexed.json()["indexed_chunks"], 2)
        self.assertEqual(stats.json()["count"], 2)
        self.assertEqual(stats.json()["model"], "test-model")
        self.assertEqual(search.status_code, 200)
        result = search.json()["results"][0]
        self.assertEqual(result["chunk_id"], "S09-000000")
        self.assertEqual(result["metadata"]["source"], "Convention de Berne")
        self.assertEqual(result["metadata"]["page"], "1")

    def test_reindex_invalidates_the_cached_hybrid_retriever(self):
        vectors = np.asarray([[1.0, 0.0]], dtype=np.float32)
        first = [
            {
                "chunk_id": "S01-000000",
                "source_id": "S01",
                "source": "first.html",
                "format": "html",
                "texte": "Ancien passage.",
            }
        ]
        second = [
            {
                "chunk_id": "S02-000000",
                "source_id": "S02",
                "source": "second.html",
                "format": "html",
                "texte": "Nouveau passage.",
            }
        ]

        self.assertEqual(self.index_chunks(first, vectors).status_code, 200)
        initial = self.http.post("/search", json={"question": "passage"})
        self.assertEqual(
            initial.json()["results"][0]["chunk_id"],
            "S01-000000",
        )
        self.assertEqual(self.index_chunks(second, vectors).status_code, 200)

        refreshed = self.http.post("/search", json={"question": "passage"})

        self.assertEqual(
            refreshed.json()["results"][0]["chunk_id"],
            "S02-000000",
        )

    def test_rejects_blank_and_overlength_questions(self):
        metadata = {
            "chunks": [
                {
                    "chunk_id": "S09-000000",
                    "source_id": "S09",
                    "source": "Convention de Berne",
                    "format": "pdf",
                    "texte": "Passage de test.",
                }
            ],
            "modele": "test-model",
        }
        vectors = np.asarray([[1.0, 0.0]], dtype=np.float32)
        with patch("api.load_index", return_value=(metadata, vectors)):
            self.http.post("/index")

        blank = self.http.post("/search", json={"question": "   "})
        overlength = self.http.post(
            "/search",
            json={"question": "question trop longue"},
        )

        self.assertEqual(blank.status_code, 422)
        self.assertEqual(overlength.status_code, 422)

    def test_chat_uses_relevant_context_and_returns_validated_sources(self):
        chunks = [
            {
                "chunk_id": "S09-000000",
                "source_id": "S09",
                "source": "Convention de Berne",
                "titre": "Convention de Berne",
                "type_source": "Traité international",
                "format": "pdf",
                "texte": "La présente Convention protège les œuvres.",
                "page": "1",
                "page_start": 1,
                "page_end": 1,
            },
            {
                "chunk_id": "S02-000000",
                "source_id": "S02",
                "source": "reglement.html",
                "format": "html",
                "texte": "Passage sans rapport.",
            },
        ]
        vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        self.assertEqual(self.index_chunks(chunks, vectors).status_code, 200)

        with patch("api.httpx.post") as ollama:
            ollama.return_value.json.return_value = {
                "message": {
                    "content": (
                        '{"answer": "La convention protège ces œuvres.", '
                        '"citations": ["[1]"]}'
                    )
                }
            }
            response = self.http.post(
                "/chat",
                json={"question": "Que protège la convention ?", "k": 2},
            )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["reponse"], "La convention protège ces œuvres. [1]")
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["id"], "S09-000000")
        self.assertEqual(result["sources"][0]["citation"], 1)
        self.assertEqual(result["sources"][0]["metadata"]["page"], "1")
        self.assertEqual(
            ollama.call_args.kwargs["json"]["format"]["type"],
            "object",
        )
        prompt = ollama.call_args.kwargs["json"]["messages"][1]["content"]
        self.assertIn(
            "[1] (Passage pertinent, Convention de Berne — "
            "Convention de Berne, page 1, nature : Traité international)",
            prompt,
        )
        self.assertNotIn("Passage sans rapport.", prompt)

    def test_chat_adds_following_chunks_from_the_same_source_as_context(self):
        chunks = [
            {
                "chunk_id": "S01-000000",
                "source_id": "S01",
                "source": "directive.html",
                "titre": "Directive 2019/790",
                "format": "html",
                "chunk_index": 0,
                "texte": "Article 3. Fouille de textes et de données.",
            },
            {
                "chunk_id": "S01-000001",
                "source_id": "S01",
                "source": "directive.html",
                "titre": "Directive 2019/790",
                "format": "html",
                "chunk_index": 1,
                "texte": "Les copies sont stockées avec un niveau de sécurité approprié.",
            },
            {
                "chunk_id": "S01-000002",
                "source_id": "S01",
                "source": "directive.html",
                "titre": "Directive 2019/790",
                "format": "html",
                "chunk_index": 2,
                "texte": "Elles peuvent être conservées à des fins de recherche.",
            },
            {
                "chunk_id": "S01-000003",
                "source_id": "S01",
                "source": "directive.html",
                "titre": "Directive 2019/790",
                "format": "html",
                "chunk_index": 3,
                "texte": "Article 4. Exception ou limitation pour la fouille de textes.",
            },
            {
                "chunk_id": "S02-000001",
                "source_id": "S02",
                "source": "autre.html",
                "titre": "Autre document",
                "format": "html",
                "chunk_index": 1,
                "texte": "Passage sans rapport de la directive.",
            },
        ]
        vectors = np.asarray(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [0.8, 0.2],
                [0.7, 0.3],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.assertEqual(self.index_chunks(chunks, vectors).status_code, 200)

        with patch("api.httpx.post") as ollama:
            ollama.return_value.json.return_value = {
                "message": {
                    "content": (
                        '{"answer": "Les copies sont conservées [1].", '
                        '"citations": [1]}'
                    )
                }
            }
            response = self.http.post(
                "/chat",
                json={"question": "Que prévoit l'article 3 sur les copies ?", "k": 1},
            )

        self.assertEqual(response.status_code, 200)
        prompt = ollama.call_args.kwargs["json"]["messages"][1]["content"]
        self.assertIn("Les copies sont stockées", prompt)
        self.assertIn("Elles peuvent être conservées", prompt)
        self.assertNotIn("Article 4. Exception", prompt)
        self.assertNotIn("Passage sans rapport de la directive.", prompt)
        self.assertTrue(response.json()["sources"][0]["contextual"] is False)

    def test_chat_adds_ranked_same_source_passages_as_context(self):
        chunks = [
            {
                "chunk_id": "S12-000000",
                "source_id": "S12",
                "source": "Painer",
                "titre": "Arrêt Painer",
                "format": "html",
                "chunk_index": 0,
                "texte": "Le portrait reflète l'originalité de son auteur.",
            },
            {
                "chunk_id": "S12-000010",
                "source_id": "S12",
                "source": "Painer",
                "titre": "Arrêt Painer",
                "format": "html",
                "chunk_index": 10,
                "texte": "Les choix créatifs incluent la pose et l'éclairage.",
            },
            {
                "chunk_id": "S13-000000",
                "source_id": "S13",
                "source": "Pelham",
                "titre": "Arrêt Pelham",
                "format": "html",
                "chunk_index": 0,
                "texte": "Passage sans rapport.",
            },
        ]
        vectors = np.asarray(
            [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
            dtype=np.float32,
        )
        self.assertEqual(self.index_chunks(chunks, vectors).status_code, 200)

        with patch("api.httpx.post") as ollama:
            ollama.return_value.json.return_value = {
                "message": {
                    "content": (
                        '{"answer": "Les choix comprennent la pose [1].", '
                        '"citations": [1]}'
                    )
                }
            }
            response = self.http.post(
                "/chat",
                json={
                    "question": "Quels choix créatifs influencent le portrait ?",
                    "k": 1,
                },
            )

        self.assertEqual(response.status_code, 200)
        prompt = ollama.call_args.kwargs["json"]["messages"][1]["content"]
        self.assertIn("Les choix créatifs incluent la pose", prompt)
        self.assertIn("Contexte voisin", prompt)
        self.assertNotIn("Passage sans rapport.", prompt)

    def test_chat_refuses_when_no_passage_meets_threshold(self):
        chunks = [
            {
                "chunk_id": "S09-000000",
                "source_id": "S09",
                "source": "Convention de Berne",
                "format": "pdf",
                "texte": "Passage éloigné de la question.",
            }
        ]
        vectors = np.asarray([[0.0, 1.0]], dtype=np.float32)
        self.index_chunks(chunks, vectors)

        with patch("api.httpx.post") as ollama:
            response = self.http.post(
                "/chat",
                json={"question": "Que protège la convention ?"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"reponse": NO_ANSWER, "sources": []})
        ollama.assert_not_called()

    def test_chat_refuses_unrecognized_source_citations(self):
        chunks = [
            {
                "chunk_id": "S09-000000",
                "source_id": "S09",
                "source": "Convention de Berne",
                "format": "pdf",
                "texte": "La présente Convention protège les œuvres.",
            }
        ]
        vectors = np.asarray([[1.0, 0.0]], dtype=np.float32)
        self.index_chunks(chunks, vectors)

        with patch("api.httpx.post") as ollama:
            ollama.return_value.json.return_value = {
                "message": {
                    "content": (
                        '{"answer": "La réponse est certaine.", '
                        '"citations": [2]}'
                    )
                }
            }
            response = self.http.post(
                "/chat",
                json={"question": "Que protège la convention ?"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"reponse": NO_ANSWER, "sources": []})


if __name__ == "__main__":
    unittest.main()
