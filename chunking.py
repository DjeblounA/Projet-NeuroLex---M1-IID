import re
from typing import TypedDict


SENTENCE_END = re.compile(r"""[.!?…][»”’"')\]]*\s+""")
PARAGRAPH_END = re.compile(r"(?:\r?\n){2,}")
CLAUSE_END = re.compile(r"[,;:]\s+")


def _preferred_boundaries(text: str, start: int, end: int) -> list[int]:
    boundaries = {
        match.end()
        for pattern in (SENTENCE_END, PARAGRAPH_END)
        for match in pattern.finditer(text, start, end)
        if match.end() > start
    }
    return sorted(boundaries)


class TextChunk(TypedDict):
    text: str
    start_char: int
    end_char: int


def _clause_boundaries(text: str, start: int, end: int) -> list[int]:
    return [
        match.end()
        for match in CLAUSE_END.finditer(text, start, end)
        if match.end() > start
    ]


def _next_start(text: str, start: int, end: int, overlap: int) -> int:
    target = end - overlap
    boundaries = _preferred_boundaries(text, start, end)
    if not boundaries:
        boundaries = _clause_boundaries(text, start, end)
    preceding = [boundary for boundary in boundaries if boundary <= target]
    if preceding:
        next_start = preceding[-1]
    else:
        following = [boundary for boundary in boundaries if boundary > target]
        if following:
            next_start = following[0]
        else:
            whitespace = text.rfind(" ", start, target)
            if whitespace > start:
                next_start = whitespace + 1
            else:
                whitespace = text.find(" ", target, end)
                next_start = whitespace + 1 if whitespace >= 0 else target

    next_start = max(start + 1, next_start)
    while next_start < end and text[next_start].isspace():
        next_start += 1
    return next_start


def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[TextChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size doit être supérieur à zéro")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap doit être compris entre zéro et chunk_size exclus")

    text = text.strip()
    if not text:
        return []

    chunks: list[TextChunk] = []
    start = 0
    while start < len(text):
        candidate_end = min(start + chunk_size, len(text))
        end = candidate_end
        if candidate_end < len(text):
            minimum_boundary = start + chunk_size // 2
            boundaries = _preferred_boundaries(text, start, candidate_end)
            suitable_boundaries = [
                boundary for boundary in boundaries if boundary >= minimum_boundary
            ]
            if suitable_boundaries:
                end = suitable_boundaries[-1]
            else:
                extension = min(100, max(1, chunk_size // 10))
                extended_boundaries = _preferred_boundaries(
                    text, candidate_end, min(len(text), candidate_end + extension)
                )
                if extended_boundaries:
                    end = extended_boundaries[0]
                else:
                    clause_boundaries = [
                        boundary
                        for boundary in _clause_boundaries(
                            text, minimum_boundary, candidate_end
                        )
                        if boundary > start
                    ]
                    if clause_boundaries:
                        end = clause_boundaries[-1]
                    else:
                        whitespace = text.rfind(" ", minimum_boundary, candidate_end)
                        if whitespace > start:
                            end = whitespace

        chunk_start = start
        while chunk_start < end and text[chunk_start].isspace():
            chunk_start += 1
        chunk_end = end
        while chunk_end > chunk_start and text[chunk_end - 1].isspace():
            chunk_end -= 1

        if chunk_end > chunk_start:
            chunks.append(
                {
                    "text": text[chunk_start:chunk_end],
                    "start_char": chunk_start,
                    "end_char": chunk_end,
                }
            )

        if end >= len(text):
            break
        start = _next_start(text, start, end, overlap)

    return chunks


def pages_for_range(
    start_char: int, end_char: int, page_spans: list[dict[str, int]]
) -> list[int]:
    if start_char < 0 or end_char < start_char:
        raise ValueError("les offsets du passage sont invalides")
    return [
        span["page"]
        for span in page_spans
        if start_char < span["end_char"] and end_char > span["start_char"]
    ]
