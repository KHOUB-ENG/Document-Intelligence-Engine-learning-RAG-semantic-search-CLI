"""
search.py — retrieval (step 5 of the pipeline).

Given a question, we embed it with the same model used for the document, then
find the chunks whose vectors point in the most similar direction. "Most similar
direction" is measured with **cosine similarity**: the cosine of the angle
between two vectors, which is 1.0 when they point the same way and 0.0 when they
are unrelated. This is the heart of semantic search.
"""

from dataclasses import dataclass
from typing import List

import numpy as np

from engine.database import SimpleVectorStore
from engine.embedder import DocumentEmbedder


@dataclass
class SearchResult:
    """A single retrieved chunk and how similar it was to the query (0–1)."""
    text: str
    score: float


def cosine_similarity(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Cosine similarity between every row of ``matrix`` and ``vector``.

    Pure maths, no API calls — this is the function the tests exercise.

    Returns:
        A 1-D array of similarity scores, one per row of ``matrix``.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    vector = np.asarray(vector, dtype=np.float64)

    dot = matrix @ vector
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
    # Guard against divide-by-zero for any all-zero vector.
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = np.where(norms == 0, 0.0, dot / norms)
    return scores


def find_top_chunks(
    query: str,
    index_name: str = "othello_index",
    top_k: int = 5,
    min_score: float = 0.0,
) -> List[SearchResult]:
    """Return the ``top_k`` chunks most similar to ``query``.

    Args:
        query: The user's question.
        index_name: Which stored index to search.
        top_k: How many chunks to return.
        min_score: Drop results below this similarity (0–1) so weak, irrelevant
            matches don't get passed to the language model.
    """
    _, chunks, vectors = SimpleVectorStore(index_name).load()

    query_vector = DocumentEmbedder().embed_one(query)
    if not query_vector:
        return []

    scores = cosine_similarity(vectors, np.array(query_vector))

    # np.argsort is ascending, so take the last top_k and reverse for descending.
    top_indices = np.argsort(scores)[-top_k:][::-1]

    results = [SearchResult(text=chunks[i], score=float(scores[i])) for i in top_indices]
    return [r for r in results if r.score >= min_score]
