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
from retrieval import (
    ARTICLE_PATTERN,
    RECIPROCAL_RANK_CONSTANT,
    HybridRetriever,
    RankedPassage,
    normalize_article_reference,
)
from vectorize import MAX_SEQUENCE_LENGTH, MODEL_NAME


OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:7b"
MIN_SCORE = 0.3
NO_ANSWER = "Je ne sais pas d'après les documents."
CPI_TDM_ARTICLE_PATTERN = re.compile(r"\b(?:L\.?\s*)?122-5-3\b", re.IGNORECASE)
TDM_OPPOSITION_PATTERN = re.compile(
    r"\b(?:oppos\w*|opt[\s-]?out|reserv\w*)\b",
    re.IGNORECASE,
)
TDM_ACCESS_BLOCK_PATTERN = re.compile(
    r"\b(?:empech\w*|bloqu\w*)\b.{0,60}\bacc[e]?s\b",
    re.IGNORECASE,
)
OUT_OF_SCOPE_PATTERNS = (
    re.compile(
        r"\b(?:rgpd|gdpr|donnees?\s+personnelles?|donnees?\s+sensibles?|"
        r"personal\s+data|data\s+protection)\b"
    ),
    re.compile(
        r"\b(?:droit\s+des\s+marques?|marque\s+deposee|marque\s+commerciale|"
        r"trademark|brevets?|brevetabilite|propriete\s+industrielle)\b"
    ),
)
SYSTEM_PROMPT = (
    "Réponds en français à la question à partir des passages. Si le contexte permet "
    "une réponse générale mais pas de trancher le cas, indique cette limite. "
    "Réponds directement aux éléments demandés, sans ajouter de développements "
    "hors sujet. Préserve les conditions et réserves présentes dans les sources; "
    "si un détail demandé n'est pas établi par les passages, indique-le au lieu "
    "de le déduire. Lorsque la question compare plusieurs paragraphes d'un même "
    "article, attribue chaque condition uniquement au paragraphe où elle figure "
    "et ne transpose pas une condition d'un paragraphe à l'autre. "
    "Pour l'article L. 122-5-3 du Code de la propriété intellectuelle, "
    "l'opposition des titulaires est prévue au III et ne doit pas être attribuée au II. "
    "Si tu mentionnes cet article, cite le passage S07 qui en donne le texte; "
    "ne lui attribue pas une citation provenant seulement de S01. "
    "Pour une question d'opposition à la fouille en France, cite aussi le passage "
    "S07 s'il est fourni; distingue cette règle nationale de l'article 4 de la "
    "directive européenne cité depuis S01. La réservation des droits ne signifie "
    "pas que l'accès matériel aux œuvres est bloqué ou empêché. Réponds que le "
    "titulaire exprime une réservation de droits, notamment lisible par machine "
    "pour les contenus publics en ligne; n'invente pas de mécanisme de blocage "
    "ou de contrôle d'accès. "
    "Distingue le mécanisme qui autorise la fouille de celui qui permet aux titulaires "
    "de réserver leurs droits; ne les présente pas comme la même démarche. Pour une "
    "opposition à la fouille, ne parle pas de révocation d'une licence ou d'une cession "
    "sauf si les passages l'établissent explicitement. "
    "Ne présente pas une décision antérieure à l'IA générative "
    "comme ayant statué sur cette technologie. "
    "Présente S24 comme un rapport non contraignant et S27 comme une synthèse interne, "
    "pas comme une loi. Les obligations du règlement IA ne confèrent pas à elles seules "
    "de droits sur les sorties. Chaque affirmation doit être étayée par un passage cité. "
    "N'écris pas les identifiants internes Sxx dans la réponse; les sources sont affichées "
    "séparément. Cite les passages uniquement par leur numéro [n]. "
    "Si une source pertinente n'est pas parmi les passages fournis, dis seulement qu'elle "
    "n'a pas été récupérée dans ce contexte; ne prétends pas qu'elle est absente du corpus. "
    "N'attribue pas une affirmation à un document ou une source qui n'apparaît pas dans "
    "le contexte. Ne nomme une source Sxx que si un passage de cette source est cité. "
    "Cite les passages pertinents par [n] et mets les mêmes numéros dans citations; "
    "utilise uniquement les numéros présents dans le contexte. "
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


def contains_article_reference(question: str) -> bool:
    return ARTICLE_PATTERN.search(question) is not None


def is_explicitly_out_of_scope(question: str) -> bool:
    normalized = HybridRetriever.normalize_accents(question).replace("\u2019", "'")
    if any(pattern.search(normalized) for pattern in OUT_OF_SCOPE_PATTERNS):
        return True
    if (
        re.search(r"\bresponsabilite\w*\b", normalized)
        and re.search(r"\b(?:plateforme|plateformes|hebergeur|hebergeurs)\b", normalized)
    ):
        return True
    return bool(
        re.search(
            r"\b(?:droit|copyright)\s+(?:d'auteur\s+)?"
            r"(?:americain|des?\s+etats[- ]unis|britannique|canadien|suisse)\b",
            normalized,
        )
    )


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
            "entraînement des modèles, opt-out, Code de la propriété "
            "intellectuelle article L. 122-5-3 paragraphe III, titulaires "
            "de droits, opposition à la fouille, directive (UE) 2019/790 "
            "article 4 paragraphe 3, réservation lisible par machine"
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
    if re.search(r"\bco[\s-]?auteur\w*\b|\bcoautorat\b", normalized):
        expansions.append(
            "qualité de coauteur, œuvre audiovisuelle, absence d'apport personnel "
            "et original, rôle purement technique, activité créatrice, choix libres "
            "et créatifs, direction créative, trace des choix humains dans le résultat"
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
    direct_match: bool = False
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
        has_article_reference = contains_article_reference(question)
        retrieval_question = (
            expand_retrieval_question(question)
            if include_context and not has_article_reference
            else question
        )
        query_texts = [question]
        if retrieval_question != question:
            query_texts.append(retrieval_question)
        input_ids = model.tokenizer(
            query_texts,
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )["input_ids"]
        if any(len(token_ids) > MAX_SEQUENCE_LENGTH for token_ids in input_ids):
            raise HTTPException(
                status_code=422,
                detail=(
                    f"La question dépasse {MAX_SEQUENCE_LENGTH} tokens; "
                    "raccourcissez-la pour éviter la troncature."
                ),
            )

        query_vectors = np.asarray(
            model.encode(
                query_texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        if query_vectors.ndim != 2 or query_vectors.shape[0] != len(query_texts):
            raise RuntimeError(
                f"Forme d'embeddings de requête inattendue : {query_vectors.shape}"
            )

        retriever = get_retriever(collection)
        if include_context:
            search_limit = (
                max(top_k, 5)
                if has_article_reference
                else max(top_k * 5, 20)
            )
            merged_candidates: dict[str, RankedPassage] = {}
            for query_text, query_vector in zip(query_texts, query_vectors):
                ranked = retriever.search(query_text, query_vector, search_limit)
                for rank, passage in enumerate(ranked, start=1):
                    chunk_id = str(passage.chunk["chunk_id"])
                    previous = merged_candidates.get(chunk_id)
                    best_passage = (
                        passage
                        if previous is None
                        or passage.similarity > previous.similarity
                        else previous
                    )
                    fused_score = 1.0 / (RECIPROCAL_RANK_CONSTANT + rank)
                    if previous is not None:
                        fused_score += previous.hybrid_score
                    merged_candidates[chunk_id] = replace(
                        best_passage,
                        hybrid_score=fused_score,
                        direct_match=passage.direct_match
                        or (previous.direct_match if previous else False),
                    )
            context_candidates = sorted(
                merged_candidates.values(),
                key=lambda passage: (
                    not passage.direct_match,
                    -passage.hybrid_score,
                    -passage.similarity,
                    str(passage.chunk["chunk_id"]),
                ),
            )
            relevant_candidates = [
                passage
                for passage in context_candidates
                if passage.similarity >= MIN_SCORE
                or passage.direct_match
            ]
            is_coauthorship_question = re.search(
                r"\bco[\s-]?auteur\w*\b|\bcoautorat\b",
                HybridRetriever.normalize_accents(question),
            )
            has_legal_coauthorship_source = any(
                str(passage.chunk.get("source_id", "")) in {"S07", "S12", "S24"}
                for passage in relevant_candidates
            )
            if is_coauthorship_question and has_legal_coauthorship_source:
                relevant_candidates = [
                    passage
                    for passage in relevant_candidates
                    if str(passage.chunk.get("source_id", "")) != "S27"
                ]
            if has_article_reference:
                ranked_passages = relevant_candidates[:top_k]
                code_article_references = {
                    normalize_article_reference(reference)
                    for reference in ARTICLE_PATTERN.findall(question)
                    if normalize_article_reference(reference)[0].isalpha()
                }
                if code_article_references and ranked_passages:
                    first_chunk = ranked_passages[0].chunk
                    title = HybridRetriever.normalize_accents(
                        str(first_chunk.get("titre", ""))
                    )
                    if "propriete" in title and "intellectuelle" in title:
                        ranked_passages = ranked_passages[:1]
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
            ranked_passages = retriever.expand_with_following_chunks(
                retrieval_question,
                query_vectors[-1],
                ranked_passages,
                max_total=context_limit,
            )
            if (
                not has_article_reference
                and not contains_article_reference(retrieval_question)
                and ranked_passages
                and len(ranked_passages) < context_limit
            ):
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
        else:
            ranked_passages = retriever.search(question, query_vectors[0], top_k)
        return [
            SearchResult(
                chunk_id=passage.chunk["chunk_id"],
                texte=passage.chunk["texte"],
                distance=1.0 - passage.similarity,
                hybrid_score=passage.hybrid_score,
                metadata=passage.chunk,
                contextual=passage.contextual,
                direct_match=passage.direct_match,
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
            source_id = source.id.split("-", 1)[0]
            context_label = (
                "Contexte voisin" if source.contextual else "Passage pertinent"
            )
            contexts.append(
                f"[{source.citation}] ({context_label}, source {source_id}, "
                f"{source.source}"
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
        if is_explicitly_out_of_scope(question):
            return ChatResponse(reponse=NO_ANSWER, sources=[])

        passages = retrieve_passages(question, request.k, include_context=True)
        sources = []
        for passage in passages:
            score = 1.0 - passage.distance
            if passage.contextual or passage.direct_match or score >= MIN_SCORE:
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

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_chat_prompt(question, sources),
            },
        ]

        def generate_answer() -> tuple[str, Any, str]:
            try:
                response = httpx.post(
                    OLLAMA_CHAT_URL,
                    timeout=120,
                    json={
                        "model": OLLAMA_MODEL,
                        "stream": False,
                        "format": OLLAMA_RESPONSE_FORMAT,
                        "options": {"temperature": 0},
                        "messages": messages,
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
                    detail=(
                        "Ollama est inaccessible. Vérifiez que le service local "
                        "fonctionne."
                    ),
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
            return answer, raw_citations, content

        for attempt in range(2):
            answer, raw_citations, content = generate_answer()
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
                or any(
                    not 1 <= citation <= len(sources)
                    for citation in cited_references
                )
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
            cited_source_ids = {
                source.id.split("-", 1)[0] for source in cited_sources
            }
            named_source_ids = {
                source_id.upper()
                for source_id in re.findall(r"\bS\d+\b", answer, re.IGNORECASE)
            }
            unsupported_source_ids = named_source_ids - cited_source_ids
            if unsupported_source_ids and attempt == 0:
                messages.extend(
                    [
                        {"role": "assistant", "content": content},
                        {
                            "role": "user",
                            "content": (
                                "Réécris ta réponse précédente : elle nomme "
                                f"{', '.join(sorted(unsupported_source_ids))} sans "
                                "les citer. N'écris aucun identifiant Sxx dans le texte. "
                                "Appuie chaque affirmation par les numéros [n] des "
                                "passages qui la soutiennent réellement; retire toute "
                                "affirmation qui n'est pas établie par le contexte. "
                                "Retourne uniquement le JSON demandé."
                            ),
                        },
                    ]
                )
                continue
            if unsupported_source_ids:
                raise HTTPException(
                    status_code=502,
                    detail=(
                        "La réponse mentionne des sources qui ne figurent pas "
                        "dans ses citations : "
                        + ", ".join(sorted(unsupported_source_ids))
                        + "."
                    ),
                )
            break
        if (
            CPI_TDM_ARTICLE_PATTERN.search(answer)
            and "S07" not in cited_source_ids
        ):
            raise HTTPException(
                status_code=502,
                detail=(
                    "La réponse mentionne l'article L. 122-5-3 sans citer "
                    "le passage correspondant du CPI (S07)."
                ),
            )
        available_source_ids = {
            source.id.split("-", 1)[0] for source in sources
        }
        if (
            TDM_OPPOSITION_PATTERN.search(
                HybridRetriever.normalize_accents(question)
            )
            and "S07" in available_source_ids
            and "S07" not in cited_source_ids
        ):
            raise HTTPException(
                status_code=502,
                detail=(
                    "La réponse sur l'opposition à la fouille ne cite pas "
                    "le passage pertinent du CPI (S07) fourni au modèle."
                ),
            )
        if (
            TDM_OPPOSITION_PATTERN.search(
                HybridRetriever.normalize_accents(question)
            )
            and TDM_ACCESS_BLOCK_PATTERN.search(
                HybridRetriever.normalize_accents(answer)
            )
        ):
            raise HTTPException(
                status_code=502,
                detail=(
                    "La réservation des droits ne doit pas être présentée "
                    "comme un blocage matériel de l'accès aux œuvres."
                ),
            )
        return ChatResponse(reponse=answer.strip(), sources=cited_sources)

    return app


app = create_app()
