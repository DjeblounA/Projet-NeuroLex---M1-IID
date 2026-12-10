import json
import re
import threading
from dataclasses import replace
from typing import Any, Callable

import chromadb
import httpx
import numpy as np
from chromadb.errors import NotFoundError
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.responses import RedirectResponse
from sentence_transformers import SentenceTransformer

from store_vectors import (
    COLLECTION_NAME,
    DATABASE_DIR,
    load_index,
    rebuild_collection,
)
from retrieval import HybridRetriever
from vectorize import MAX_SEQUENCE_LENGTH, MODEL_NAME


OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:3b"
MIN_SCORE = 0.3
NO_ANSWER = "Je ne sais pas d'après les documents."
SYSTEM_PROMPT = (
    "Réponds en français à la question à partir des passages. Si le contexte permet "
    "une réponse générale mais pas de trancher le cas, indique cette limite. "
    "Réponds directement aux éléments demandés, sans ajouter de développements "
    "hors sujet. Préserve les conditions et réserves présentes dans les sources; "
    "si un détail demandé n'est pas établi par les passages, indique-le au lieu "
    "de le déduire. Ne présente pas une décision antérieure à l'IA générative "
    "comme ayant statué sur cette technologie. "
    "Présente S24 comme un rapport non contraignant et S27 comme une synthèse interne, "
    "pas comme une loi. Les obligations du règlement IA ne confèrent pas à elles seules "
    "de droits sur les sorties. Cite les passages pertinents par [n] et mets les mêmes "
    "numéros dans citations; utilise uniquement les numéros présents dans le contexte. "
    "Retourne uniquement un JSON avec answer et citations."
)
OLLAMA_RESPONSE_FORMAT = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["answer", "citations"],
    "additionalProperties": False,
}
MAX_CHAT_CONTEXT_PASSAGES = 8


def expand_retrieval_question(question: str) -> str:
    normalized = HybridRetriever.normalize_accents(question)
    expansions = []
    if re.search(
        r"\b(entraine\w*|fouille|opt[\s-]?out|oppos\w*|reserve\w*|"
        r"oeuvres?\s+protege\w*)\b",
        normalized,
    ):
        expansions.append(
            "fouille de textes et de données TDM, accès licite, "
            "exception de fouille, réserve expresse des droits, "
            "entraînement des modèles, opt-out, directive (UE) 2019/790 "
            "article 4 paragraphe 3, titulaires de droits, réservation "
            "lisible par machine"
        )
    if re.search(
        r"\b(prompt|auteur\w*|co[\s-]?auteur\w*|cre\w*|"
        r"resultat\w*|sortie\w*|retouch\w*|assembl\w*|"
        r"proteg\w*|copyright|commercial\w*|vend\w*|"
        r"ressembl\w*)\b",
        normalized,
    ):
        expansions.append(
            "production hybride, production synthétique, "
            "intervention humaine significative, direction créative, "
            "choix libres et créatifs, originalité, auteur humain, "
            "droit d'auteur, contribution technique, co-auteur, développeur, "
            "utilisateur, apport personnel et original, coautorat"
        )
    if re.search(
        r"\b(ressembl\w*|copi\w*|contrefa\w*|atteinte\w*|"
        r"violation\w*)\b",
        normalized,
    ):
        expansions.append(
            "ressemblance visuelle, image générée qui ressemble à une œuvre "
            "existante, violation du droit d'auteur, atteinte au droit d'auteur, "
            "reproduction d'éléments protégés, reprise d'une œuvre existante, "
            "contrefaçon, comparaison des œuvres, droit de reproduction, "
            "communication au public"
        )
    if re.search(
        r"\b(reglement\w*|obligation\w*|fournisseur\w*|"
        r"autorise\w*|autorisation\w*|contenu\w*|sortie\w*|"
        r"attribu\w*|donne\w*)\b",
        normalized,
    ):
        expansions.append(
            "règlement (UE) 2024/1689 article 53, fournisseur de modèle "
            "d'IA à usage général, politique de droit d'auteur, résumé des "
            "contenus d'entraînement, code de pratique volontaire S26, "
            "General-Purpose AI Code of Practice Copyright Chapter, "
            "AI Office, voluntary commitments, absence d'attribution de "
            "droits sur les sorties"
        )
    if not expansions:
        return question
    return f"{question} {' '.join(expansions)}"


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=4, ge=1, le=10)


class SearchResult(BaseModel):
    chunk_id: str
    texte: str
    distance: float
    hybrid_score: float
    contextual: bool = False
    metadata: dict[str, str | int | float | bool]


class SearchResponse(BaseModel):
    question: str
    results: list[SearchResult]


class ChatSource(BaseModel):
    citation: int
    id: str
    score: float
    contextual: bool = False
    source: str
    texte: str
    metadata: dict[str, str | int | float | bool]


class ChatResponse(BaseModel):
    reponse: str
    sources: list[ChatSource]


def load_embedding_model() -> SentenceTransformer:
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    model.max_seq_length = MAX_SEQUENCE_LENGTH
    return model


def create_app(
    client: Any | None = None,
    model_loader: Callable[[], Any] = load_embedding_model,
) -> FastAPI:
    app = FastAPI(
        title="NeuroLex RAG API",
        description="Indexation et recherche sémantique dans le corpus NeuroLex.",
        version="1.0.0",
    )
    app.state.chroma_client = (
        client
        if client is not None
        else chromadb.PersistentClient(path=str(DATABASE_DIR))
    )
    app.state.model_loader = model_loader
    app.state.embedding_model = None
    app.state.hybrid_retriever = None
    model_lock = threading.Lock()
    retriever_lock = threading.Lock()

    def get_model() -> Any:
        if app.state.embedding_model is None:
            with model_lock:
                if app.state.embedding_model is None:
                    app.state.embedding_model = app.state.model_loader()
        return app.state.embedding_model

    def get_retriever(collection: Any) -> HybridRetriever:
        if app.state.hybrid_retriever is None:
            with retriever_lock:
                if app.state.hybrid_retriever is None:
                    stored = collection.get(
                        include=["documents", "metadatas", "embeddings"]
                    )
                    documents = stored.get("documents")
                    metadatas = stored.get("metadatas")
                    embeddings = stored.get("embeddings")
                    if (
                        documents is None
                        or metadatas is None
                        or embeddings is None
                        or not (
                            len(stored["ids"])
                            == len(documents)
                            == len(metadatas)
                            == len(embeddings)
                        )
                    ):
                        raise RuntimeError(
                            "L'index Chroma ne contient pas les passages, "
                            "métadonnées et vecteurs attendus."
                        )
                    chunks = [
                        {
                            **metadata,
                            "chunk_id": chunk_id,
                            "texte": document,
                        }
                        for chunk_id, document, metadata in zip(
                            stored["ids"], documents, metadatas
                        )
                    ]
                    app.state.hybrid_retriever = HybridRetriever(
                        chunks,
                        np.asarray(embeddings, dtype=np.float32),
                    )
        return app.state.hybrid_retriever

    def retrieve_passages(
        question: str,
        top_k: int,
        include_context: bool = False,
    ) -> list[SearchResult]:
        try:
            collection = app.state.chroma_client.get_collection(COLLECTION_NAME)
        except NotFoundError as error:
            raise HTTPException(
                status_code=409,
                detail="La collection n'est pas indexée. Appelez POST /index.",
            ) from error

        count = collection.count()
        if count == 0:
            raise HTTPException(
                status_code=409,
                detail="La collection ne contient aucun passage. Appelez POST /index.",
            )

        model = get_model()
        has_article_reference = bool(
            re.search(r"\barticle\s+\d+\b", question, re.I)
        )
        retrieval_question = (
            expand_retrieval_question(question)
            if include_context and not has_article_reference
            else question
        )
        token_ids = model.tokenizer(
            [retrieval_question],
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )["input_ids"][0]
        if len(token_ids) > MAX_SEQUENCE_LENGTH:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"La question dépasse {MAX_SEQUENCE_LENGTH} tokens; "
                    "raccourcissez-la pour éviter la troncature."
                ),
            )

        query_vector = np.asarray(
            model.encode(
                [retrieval_question],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        if query_vector.ndim != 2 or query_vector.shape[0] != 1:
            raise RuntimeError(
                f"Forme d'embedding de requête inattendue : {query_vector.shape}"
            )

        retriever = get_retriever(collection)
        if include_context:
            context_candidates = retriever.search(
                retrieval_question,
                query_vector[0],
                max(top_k, 5)
                if has_article_reference
                else max(top_k * 5, 20),
            )
            relevant_candidates = [
                passage
                for passage in context_candidates
                if passage.similarity >= MIN_SCORE
            ]
            if has_article_reference:
                ranked_passages = relevant_candidates[:top_k]
            else:
                ranked_passages = []
                selected_sources = set()
                for passage in relevant_candidates:
                    source_id = str(passage.chunk.get("source_id", ""))
                    if source_id in selected_sources:
                        continue
                    ranked_passages.append(passage)
                    selected_sources.add(source_id)
                    if len(ranked_passages) == top_k:
                        break
            extra_context = 7 if has_article_reference else 2
            context_limit = max(
                len(ranked_passages),
                min(MAX_CHAT_CONTEXT_PASSAGES, top_k + extra_context),
            )
            if not has_article_reference and ranked_passages:
                primary_source = str(ranked_passages[0].chunk.get("source_id", ""))
                selected_chunk_ids = {
                    passage.chunk["chunk_id"] for passage in ranked_passages
                }
                for passage in relevant_candidates:
                    if (
                        str(passage.chunk.get("source_id", "")) == primary_source
                        and passage.chunk["chunk_id"] not in selected_chunk_ids
                    ):
                        ranked_passages.append(replace(passage, contextual=True))
                        if len(ranked_passages) >= context_limit:
                            break
            ranked_passages = retriever.expand_with_following_chunks(
                question,
                query_vector[0],
                ranked_passages,
                max_total=context_limit,
            )
        else:
            ranked_passages = retriever.search(question, query_vector[0], top_k)
        return [
            SearchResult(
                chunk_id=passage.chunk["chunk_id"],
                texte=passage.chunk["texte"],
                distance=1.0 - passage.similarity,
                hybrid_score=passage.hybrid_score,
                metadata=passage.chunk,
                contextual=passage.contextual,
            )
            for passage in ranked_passages
        ]

    def build_chat_prompt(question: str, sources: list[ChatSource]) -> str:
        contexts = []
        for source in sources:
            page = source.metadata.get("page")
            page_label = f", page {page}" if page is not None else ""
            title = source.metadata.get("titre")
            title_label = f" — {title}" if title else ""
            source_type = source.metadata.get("type_source")
            type_label = f", nature : {source_type}" if source_type else ""
            context_label = (
                "Contexte voisin" if source.contextual else "Passage pertinent"
            )
            contexts.append(
                f"[{source.citation}] ({context_label}, {source.source}"
                f"{title_label}{page_label}{type_label})\n"
                f"{source.texte}"
            )
        return (
            "Contexte :\n"
            + "\n\n".join(contexts)
            + f"\n\nQuestion : {question}"
        )

    @app.get("/", include_in_schema=False)
    def home() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.post("/index")
    def index_corpus() -> dict[str, Any]:
        try:
            metadata, vectors = load_index()
            count = rebuild_collection(
                metadata["chunks"],
                vectors,
                app.state.chroma_client,
                metadata["modele"],
            )
            with retriever_lock:
                app.state.hybrid_retriever = None
        except (OSError, json.JSONDecodeError, KeyError, ValueError) as error:
            raise HTTPException(status_code=500, detail=str(error)) from error
        return {
            "collection": COLLECTION_NAME,
            "indexed_chunks": count,
            "dimensions": int(vectors.shape[1]),
            "model": metadata["modele"],
        }

    @app.get("/stats")
    def get_stats() -> dict[str, Any]:
        try:
            collection = app.state.chroma_client.get_collection(COLLECTION_NAME)
        except NotFoundError:
            return {
                "collection": COLLECTION_NAME,
                "indexed": False,
                "count": 0,
                "model": None,
            }
        return {
            "collection": COLLECTION_NAME,
            "indexed": True,
            "count": collection.count(),
            "model": (collection.metadata or {}).get("modele_embedding"),
        }

    @app.post("/search", response_model=SearchResponse)
    def search(request: SearchRequest) -> SearchResponse:
        question = request.question.strip()
        if not question:
            raise HTTPException(
                status_code=422,
                detail="La question ne peut pas être vide ou composée d'espaces.",
            )

        return SearchResponse(
            question=question,
            results=retrieve_passages(question, request.top_k),
        )

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        question = request.question.strip()
        if not question:
            raise HTTPException(
                status_code=422,
                detail="La question ne peut pas être vide ou composée d'espaces.",
            )

        passages = retrieve_passages(question, request.k, include_context=True)
        sources = []
        for passage in passages:
            score = 1.0 - passage.distance
            if passage.contextual or score >= MIN_SCORE:
                sources.append(
                    ChatSource(
                        citation=len(sources) + 1,
                        id=passage.chunk_id,
                        score=score,
                        contextual=passage.contextual,
                        source=passage.metadata["source"],
                        texte=passage.texte,
                        metadata=passage.metadata,
                    )
                )
        if not sources:
            return ChatResponse(reponse=NO_ANSWER, sources=[])

        try:
            response = httpx.post(
                OLLAMA_CHAT_URL,
                timeout=120,
                json={
                    "model": OLLAMA_MODEL,
                    "stream": False,
                    "format": OLLAMA_RESPONSE_FORMAT,
                    "options": {"temperature": 0},
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": build_chat_prompt(question, sources),
                        },
                    ],
                },
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Ollama a renvoyé HTTP {error.response.status_code}; "
                    f"vérifiez que le modèle {OLLAMA_MODEL} est installé."
                ),
            ) from error
        except httpx.RequestError as error:
            raise HTTPException(
                status_code=503,
                detail="Ollama est inaccessible. Vérifiez que le service local fonctionne.",
            ) from error

        try:
            content = response.json()["message"]["content"]
            generated = json.loads(content)
            answer = generated["answer"]
            raw_citations = generated["citations"]
        except (ValueError, KeyError, TypeError) as error:
            raise HTTPException(
                status_code=502,
                detail="La réponse d'Ollama n'a pas le format attendu.",
            ) from error
        if not isinstance(answer, str) or not answer.strip():
            raise HTTPException(
                status_code=502,
                detail="Ollama a renvoyé une réponse vide.",
            )

        if answer.strip() == NO_ANSWER:
            return ChatResponse(reponse=NO_ANSWER, sources=[])

        if not isinstance(raw_citations, list) or not raw_citations:
            return ChatResponse(reponse=NO_ANSWER, sources=[])
        try:
            normalized_citations = []
            for citation in raw_citations:
                if isinstance(citation, bool):
                    return ChatResponse(reponse=NO_ANSWER, sources=[])
                if isinstance(citation, int):
                    normalized_citations.append(citation)
                    continue
                if isinstance(citation, str):
                    match = re.fullmatch(
                        r"(?:([0-9]+)|\[([0-9]+)\])",
                        citation,
                    )
                    if match:
                        normalized_citations.append(
                            int(match.group(1) or match.group(2))
                        )
                        continue
                return ChatResponse(reponse=NO_ANSWER, sources=[])
            cited_references = sorted(set(normalized_citations))
        except ValueError:
            return ChatResponse(reponse=NO_ANSWER, sources=[])
        if (
            not cited_references
            or any(not 1 <= citation <= len(sources) for citation in cited_references)
        ):
            return ChatResponse(reponse=NO_ANSWER, sources=[])

        inline_citations = {
            int(citation) for citation in re.findall(r"\[(\d+)\]", answer)
        }
        if not inline_citations.issubset(cited_references):
            return ChatResponse(reponse=NO_ANSWER, sources=[])
        missing_citations = set(cited_references) - inline_citations
        if missing_citations:
            answer = answer.rstrip() + " " + " ".join(
                f"[{citation}]" for citation in sorted(missing_citations)
            )

        cited_sources = [
            source for source in sources if source.citation in cited_references
        ]
        return ChatResponse(reponse=answer.strip(), sources=cited_sources)

    return app


app = create_app()
