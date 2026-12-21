"""Lexical retrieval over code chunks from one pinned snapshot generation."""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from heapq import nsmallest
from math import fsum, log1p
from unicodedata import normalize

from .code_chunking import CodeChunk
from .vector_index import IndexScope, IndexScopeError


K1 = 1.2
B = 0.75


def tokenize_code(text: str) -> tuple[str, ...]:
    """Keep case-folded identifiers and their snake_case and camelCase components."""
    tokens = []
    for word in re.findall(r"\w+", normalize("NFKC", text)):
        full = word.casefold()
        parts = dict.fromkeys(part.casefold() for component in word.split("_") for part in _camel_parts(component))
        tokens.append(full)
        tokens.extend(part for part in parts if part != full)
    return tuple(tokens)


def _camel_parts(word: str) -> list[str]:
    if not word:
        return []
    boundaries = [0]
    for i in range(1, len(word)):
        previous, current = word[i - 1:i + 1]
        next_is_lower = i + 1 < len(word) and word[i + 1].islower()
        if current.isupper() and (previous.islower() or previous.isdigit() or next_is_lower):
            boundaries.append(i)
    boundaries.append(len(word))
    return [word[start:end] for start, end in zip(boundaries, boundaries[1:])]


@dataclass(frozen=True)
class LexicalMatch:
    chunk: CodeChunk
    score: float


class BM25Index:
    """A small in-memory Lucene-style BM25 scorer for one repository and commit."""

    def __init__(self, scope: IndexScope, chunks: Iterable[CodeChunk]) -> None:
        self._scope = scope
        seen = set()
        documents = []
        doc_frequency: Counter[str] = Counter()
        for chunk in chunks:
            if (chunk.repo_id, chunk.commit) != (scope.repo_id, scope.commit):
                raise IndexScopeError("Chunk repository or commit does not match the BM25 index scope.")
            if chunk.chunk_id in seen:
                raise ValueError("Duplicate chunk ID in the BM25 index.")
            seen.add(chunk.chunk_id)
            counts = Counter(tokenize_code(chunk.text))
            documents.append((chunk, counts, counts.total()))
            doc_frequency.update(counts.keys())

        size = len(documents)
        total_length = sum(length for _, _, length in documents)
        average_length = total_length / size if total_length else 1.0
        self._idf = {
            term: log1p((size - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in doc_frequency.items()
        }
        self._documents = tuple(
            (chunk, counts, K1 * (1 - B + B * length / average_length))
            for chunk, counts, length in documents
        )

    def search(self, query: str, *, scope: IndexScope, limit: int = 5) -> tuple[LexicalMatch, ...]:
        if scope != self._scope:
            raise IndexScopeError("No BM25 index for the requested repository, commit, and generation.")
        if type(limit) is not int or limit < 1:
            raise ValueError("Search limit must be a positive integer.")
        terms = {term: self._idf[term] for term in dict.fromkeys(tokenize_code(query)) if term in self._idf}
        if not terms:
            return ()
        scores = (
            LexicalMatch(chunk, fsum(weight * counts[term] / (counts[term] + norm) for term, weight in terms.items()))
            for chunk, counts, norm in self._documents
        )
        positive_scores = (match for match in scores if match.score > 0)
        return tuple(nsmallest(limit, positive_scores, key=lambda match: (-match.score, match.chunk.chunk_id)))
