"""
database.py — the vector store (step 4 of the pipeline).

A "vector store" just needs to save the chunk vectors (the maths) alongside the
original text (so we can show it back to the user) and load them again for search.

Rather than reach for a dedicated vector database (FAISS, Chroma, etc.), I built
this tiny store myself to understand what those libraries actually do under the
hood. Vectors are saved as a NumPy ``.npy`` array; text and ids as JSON.
"""

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
from loguru import logger

# data/vector_db lives at the project root (three levels up from this file).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_STORAGE_DIR = _PROJECT_ROOT / "data" / "vector_db"


class SimpleVectorStore:
    """A minimal on-disk vector store, one named index per document."""

    def __init__(self, name: str = "othello_index"):
        self.name = name
        _STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        self.vector_file = _STORAGE_DIR / f"{name}_vectors.npy"
        self.text_file = _STORAGE_DIR / f"{name}_chunks.json"

    def exists(self) -> bool:
        """True if this index has already been built and saved."""
        return self.vector_file.exists() and self.text_file.exists()

    def save(self, chunks: List[str], vectors: List[List[float]], ids: List[str]) -> None:
        """Persist chunk text, their vectors, and their ids to disk."""
        try:
            np.save(self.vector_file, np.array(vectors, dtype=np.float32))
            with open(self.text_file, "w", encoding="utf-8") as f:
                json.dump({"ids": ids, "chunks": chunks}, f, indent=2)
            logger.success(f"Stored {len(chunks)} chunks in index '{self.name}'.")
        except Exception as exc:  # noqa: BLE001
            logger.error(f"Failed to save index '{self.name}': {exc}")

    def load(self) -> Tuple[List[str], List[str], np.ndarray]:
        """Load an index back into memory.

        Returns:
            ``(ids, chunks, vectors)`` where ``vectors`` is a 2-D NumPy array.
        """
        if not self.exists():
            raise FileNotFoundError(
                f"Index '{self.name}' not found. Build it first with `ingest`."
            )
        vectors = np.load(self.vector_file)
        with open(self.text_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data["ids"], data["chunks"], vectors
