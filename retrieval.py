import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np


TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)
LEGAL_ACT_PATTERN = re.compile(
    r"\b(directive|reglement)\s+(?:\(\s*(ue|ce)\s*\)\s*)?"
    r"(\d{4})\s*/\s*(\d+)(?:\s*/\s*(ce|ue))?\b",
    re.IGNORECASE,
)
ARTICLE_PATTERN = re.compile(
    r"\barticle\s+((?:[lrda]\.?\s*)?\d+(?:-\d+)*)\b",
    re.IGNORECASE,
)
PARAGRAPH_PATTERN = re.compile(
    r"\bparagraphe\s+([ivxlcdm]+|\d+)\b",
    re.IGNORECASE,
)
POINT_PATTERN = re.compile(r"\bpoint\s+([a-z])\b", re.IGNORECASE)
ARTICLE_HEADING_PATTERN = re.compile(
    r"\b(?:Article|ARTICLE)\s+(\d+)\.?\s+"
    r"(?!de\b|du\b|des\b|paragraphe\b|sous\b|qui\b|que\b|dans\b|,)"
    r"[A-ZÀ-ÖØ-Þ]"
)
CODE_ARTICLE_HEADING_PATTERN = re.compile(
    r"(?m)(?:^|[\r\n])\s*(?:Article|ARTICLE)\s+"
    r"([LRDA]\.?\s*\d+(?:-\d+)*)\.?\s+"
    r"(?!de\b|du\b|des\b|paragraphe\b|sous\b|qui\b|que\b|dans\b|,)"
    r"[A-ZÀ-ÖØ-Þ]",
    re.IGNORECASE,
)
ARTICLE_HEADING_PATTERNS = (
    ARTICLE_HEADING_PATTERN,
    CODE_ARTICLE_HEADING_PATTERN,
)
RECIPROCAL_RANK_CONSTANT = 60
HEADING_PREFIX_MIN_LENGTH = 150


def normalize_article_reference(reference: str) -> str:
    return re.sub(r"[.\s]", "", reference).upper()


@dataclass(frozen=True)
class RankedPassage:
    chunk: dict[str, Any]
    similarity: float
    lexical_score: float
    hybrid_score: float
    contextual: bool = False
    direct_match: bool = False


class HybridRetriever:
    def __init__(self, chunks: list[dict[str, Any]], vectors: np.ndarray):
        if not chunks or vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("Les passages et vecteurs doivent correspondre")
        if not np.isfinite(vectors).all():
            raise ValueError("La matrice de vecteurs contient des valeurs invalides")

        self.chunks = chunks
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.token_counts = [
            Counter(
                self.tokenize(
                    " ".join(
                        str(chunk.get(field, ""))
                        for field in ("source_id", "titre", "texte")
                    )
                )
            )
            for chunk in chunks
        ]
        self.document_frequency: Counter[str] = Counter()
        for token_count in self.token_counts:
            self.document_frequency.update(token_count.keys())
        self.average_length = sum(
            sum(token_count.values()) for token_count in self.token_counts
        ) / len(self.token_counts)
        if self.average_length == 0:
            self.average_length = 1.0
        self.indices_by_source_chunk = {
            (str(chunk.get("source_id", "")), int(chunk["chunk_index"])): index
            for index, chunk in enumerate(chunks)
            if isinstance(chunk.get("chunk_index"), int)
        }

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return TOKEN_PATTERN.findall(text.casefold())

    @staticmethod
    def normalize_accents(text: str) -> str:
        normalized = unicodedata.normalize("NFKD", text.casefold())
        return "".join(
            character
            for character in normalized
            if not unicodedata.combining(character)
        )

    def _score(
        self, question: str, query_vector: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if vector.shape[0] != self.vectors.shape[1]:
            raise ValueError(
                f"Dimension de requête inattendue : {vector.shape[0]}, "
                f"{self.vectors.shape[1]} attendue"
            )

        similarities = self.vectors @ vector
        lexical_scores = np.zeros(len(self.chunks), dtype=np.float32)
        query_terms = set(self.tokenize(question))
        document_count = len(self.chunks)
        k1 = 1.5
        b = 0.75

        for term in query_terms:
            document_frequency = self.document_frequency.get(term, 0)
            if not document_frequency:
                continue
            inverse_frequency = math.log(
                1
                + (document_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            for index, frequencies in enumerate(self.token_counts):
                term_frequency = frequencies.get(term, 0)
                if not term_frequency:
                    continue
                document_length = sum(frequencies.values())
                normalization = k1 * (
                    1 - b + b * document_length / self.average_length
                )
                lexical_scores[index] += inverse_frequency * (
                    term_frequency * (k1 + 1) / (term_frequency + normalization)
                )

        return similarities, lexical_scores

    def _direct_provision_indices(self, question: str) -> set[int]:
        legal_acts = []
        normalized_question = self.normalize_accents(question)
        for match in LEGAL_ACT_PATTERN.finditer(normalized_question):
            name, authority_before, year, number, authority_after = match.groups()
            authority = authority_before or authority_after or ""
            legal_acts.append(
                (name.casefold(), authority.casefold(), f"{year}{number}")
            )
        article_numbers = {
            normalize_article_reference(reference)
            for reference in ARTICLE_PATTERN.findall(question)
        }
        code_article_numbers = {
            reference for reference in article_numbers if reference[0].isalpha()
        }
        if not article_numbers or (not legal_acts and not code_article_numbers):
            return set()
        paragraph_matches = PARAGRAPH_PATTERN.findall(question)
        point_matches = POINT_PATTERN.findall(question)
        paragraph_reference = paragraph_matches[0] if paragraph_matches else None
        point_reference = point_matches[0].casefold() if point_matches else None

        heading_indices: list[tuple[int, set[str], int]] = []
        for index, chunk in enumerate(self.chunks):
            title = "".join(
                self.tokenize(self.normalize_accents(str(chunk.get("titre", ""))))
            )
            title_matches_act = any(
                name in title
                and year_and_number in title
                and (not authority or authority in title)
                for name, authority, year_and_number in legal_acts
            )
            title_matches_code = (
                bool(code_article_numbers)
                and "propriete" in title
                and "intellectuelle" in title
            )
            if not title_matches_act and not title_matches_code:
                continue
            text = str(chunk.get("texte", ""))
            heading_matches = [
                match
                for pattern in ARTICLE_HEADING_PATTERNS
                if (
                    (pattern is ARTICLE_HEADING_PATTERN and title_matches_act)
                    or (
                        pattern is CODE_ARTICLE_HEADING_PATTERN
                        and title_matches_code
                    )
                )
                for match in pattern.finditer(text)
                if normalize_article_reference(match.group(1)) in article_numbers
            ]
            headings = {
                normalize_article_reference(match.group(1))
                for match in heading_matches
            }
            if headings:
                heading_indices.append(
                    (index, headings, heading_matches[0].start())
                )

        direct_indices = set()
        for heading_index, headings, heading_position in heading_indices:
            chunk = self.chunks[heading_index]
            source_id = str(chunk.get("source_id", ""))
            chunk_index = chunk.get("chunk_index")
            if not isinstance(chunk_index, int):
                direct_indices.add(heading_index)
                continue
            section_indices = []
            for offset in range(40):
                index = self.indices_by_source_chunk.get(
                    (source_id, chunk_index + offset)
                )
                if index is None:
                    break
                if offset:
                    text = str(self.chunks[index].get("texte", ""))
                    following_headings = set(
                        normalize_article_reference(reference)
                        for pattern in ARTICLE_HEADING_PATTERNS
                        for reference in pattern.findall(text)
                    )
                    if following_headings - headings:
                        break
                section_indices.append(index)

            subsection_index = (
                self._find_subsection_index(
                    section_indices,
                    paragraph_reference,
                    point_reference,
                )
                if paragraph_reference or point_reference
                else None
            )
            if subsection_index is not None:
                direct_indices.add(subsection_index)
            else:
                anchor_index = heading_index
                text = str(chunk.get("texte", ""))
                if (
                    isinstance(chunk_index, int)
                    and heading_position > HEADING_PREFIX_MIN_LENGTH
                ):
                    following_index = self.indices_by_source_chunk.get(
                        (source_id, chunk_index + 1)
                    )
                    if following_index is not None:
                        following_text = str(
                            self.chunks[following_index].get("texte", "")
                        )
                        following_headings = set(
                            normalize_article_reference(reference)
                            for pattern in ARTICLE_HEADING_PATTERNS
                            for reference in pattern.findall(following_text)
                        )
                        if not following_headings - headings:
                            anchor_index = following_index
                direct_indices.add(anchor_index)
        return direct_indices

    def _find_subsection_index(
        self,
        section_indices: list[int],
        paragraph_reference: str | None,
        point_reference: str | None,
    ) -> int | None:
        paragraph_pattern = (
            re.compile(
                rf"(?m)(?:^|\n)\s*{re.escape(paragraph_reference)}\s*[.)-]+\s*",
                re.IGNORECASE,
            )
            if paragraph_reference
            else None
        )
        point_pattern = (
            re.compile(rf"(?<!\w){re.escape(point_reference)}\)", re.IGNORECASE)
            if point_reference
            else None
        )
        subsection_start = 0
        if paragraph_pattern:
            for position, index in enumerate(section_indices):
                if paragraph_pattern.search(str(self.chunks[index].get("texte", ""))):
                    subsection_start = position
                    break
            else:
                return None

        if not point_pattern:
            return section_indices[subsection_start]

        for position in range(subsection_start, len(section_indices)):
            index = section_indices[position]
            text = str(self.chunks[index].get("texte", ""))
            point_match = point_pattern.search(text)
            if not point_match:
                continue
            if (
                position == subsection_start
                and paragraph_pattern
                and (paragraph_match := paragraph_pattern.search(text))
                and point_match.start() < paragraph_match.start()
            ):
                continue
            return index
        return None

    def search(
        self,
        question: str,
        query_vector: np.ndarray,
        limit: int,
    ) -> list[RankedPassage]:
        if limit < 1:
            raise ValueError("La limite de résultats doit être positive")

        similarities, lexical_scores = self._score(question, query_vector)
        candidate_limit = min(len(self.chunks), max(30, limit * 5))
        vector_order = np.argsort(-similarities, kind="stable")[:candidate_limit]
        lexical_order = sorted(
            (
                index
                for index, score in enumerate(lexical_scores)
                if score > 0
            ),
            key=lambda index: (-lexical_scores[index], index),
        )[:candidate_limit]

        reciprocal_scores: dict[int, float] = {}
        for order in (vector_order, lexical_order):
            for rank, index in enumerate(order, start=1):
                passage_index = int(index)
                reciprocal_scores[passage_index] = (
                    reciprocal_scores.get(passage_index, 0.0)
                    + 1.0 / (RECIPROCAL_RANK_CONSTANT + rank)
                )
        direct_indices = self._direct_provision_indices(question)
        for index in direct_indices:
            reciprocal_scores[index] = (
                reciprocal_scores.get(index, 0.0)
                + 3.0 / (RECIPROCAL_RANK_CONSTANT + 1)
            )

        ranked_indices = sorted(
            reciprocal_scores,
            key=lambda index: (
                -reciprocal_scores[index],
                -float(lexical_scores[index]),
                -float(similarities[index]),
                index,
            ),
        )[: min(limit, len(self.chunks))]
        return [
            RankedPassage(
                chunk=self.chunks[index],
                similarity=float(similarities[index]),
                lexical_score=float(lexical_scores[index]),
                hybrid_score=reciprocal_scores[index],
                direct_match=index in direct_indices,
            )
            for index in ranked_indices
        ]

    def expand_with_following_chunks(
        self,
        question: str,
        query_vector: np.ndarray,
        passages: list[RankedPassage],
        max_neighbors: int | None = None,
        max_total: int = 8,
    ) -> list[RankedPassage]:
        expanded = list(passages)
        included_ids = {passage.chunk["chunk_id"] for passage in passages}
        similarities, lexical_scores = self._score(question, query_vector)
        requested_articles = {
            normalize_article_reference(reference)
            for reference in ARTICLE_PATTERN.findall(question)
        }
        if max_neighbors is None:
            max_neighbors = 6 if requested_articles else 2

        for passage in passages:
            source_id = str(passage.chunk.get("source_id", ""))
            chunk_index = passage.chunk.get("chunk_index")
            if not isinstance(chunk_index, int):
                continue
            for offset in range(1, max_neighbors + 1):
                neighbor_index = self.indices_by_source_chunk.get(
                    (source_id, chunk_index + offset)
                )
                if neighbor_index is None:
                    break
                neighbor = self.chunks[neighbor_index]
                neighbor_text = str(neighbor.get("texte", ""))
                other_article_matches = [
                    match
                    for pattern in ARTICLE_HEADING_PATTERNS
                    for match in pattern.finditer(neighbor_text)
                    if normalize_article_reference(match.group(1))
                    not in requested_articles
                ]
                if requested_articles and other_article_matches:
                    boundary = other_article_matches[0].start()
                    neighbor_text = neighbor_text[:boundary].rstrip()
                    if not neighbor_text:
                        break
                    neighbor = {**neighbor, "texte": neighbor_text}
                chunk_id = neighbor.get("chunk_id")
                if chunk_id in included_ids:
                    if requested_articles and other_article_matches:
                        break
                    continue
                if len(expanded) >= max_total:
                    return expanded[:max_total]
                expanded.append(
                    RankedPassage(
                        chunk=neighbor,
                        similarity=float(similarities[neighbor_index]),
                        lexical_score=float(lexical_scores[neighbor_index]),
                        hybrid_score=0.0,
                        contextual=True,
                    )
                )
                included_ids.add(chunk_id)
                if requested_articles and other_article_matches:
                    break
                if len(expanded) >= max_total:
                    return expanded

        return expanded[:max_total]
