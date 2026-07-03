"""
embedder.py — embeddings (step 3 of the pipeline).

An *embedding* turns a piece of text into a list of numbers (a vector) that
captures its meaning. Texts with similar meaning end up close together in this
vector space — that's what makes semantic search possible.

This project uses Google's ``gemini-embedding-001`` model. Every input becomes a
fixed-length vector (all vectors from one model share the same length), and
chunks are sent in batches to stay within the API's per-request limit.
"""

import os
import time
from typing import List

from dotenv import load_dotenv
from google import genai
from loguru import logger

# Google's embedding API accepts up to 100 inputs per request.
_MAX_BATCH = 100
_EMBED_MODEL = "gemini-embedding-001"

# The free tier caps embedding throughput per minute, so we retry on rate-limit
# errors instead of failing the whole ingest.
_MAX_RETRIES = 5
_RATE_LIMIT_WAIT = 55  # seconds — a little over the free-tier's 1-minute window


class DocumentEmbedder:
    """Wraps the Google embedding API and handles batching."""

    def __init__(self, model_id: str = _EMBED_MODEL):
        load_dotenv()
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY not found. Copy .env.example to .env and add your key."
            )
        self.client = genai.Client(api_key=api_key)
        self.model_id = model_id

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts, returning one vector per input.

        Returns an empty list if a batch ultimately fails.
        """
        logger.info(f"Generating embeddings for {len(texts)} text(s)...")
        vectors: List[List[float]] = []

        for i in range(0, len(texts), _MAX_BATCH):
            batch = texts[i:i + _MAX_BATCH]
            batch_vectors = self._embed_batch(batch)
            if not batch_vectors:
                return []
            vectors.extend(batch_vectors)

        logger.success(f"Generated {len(vectors)} embedding vector(s).")
        return vectors

    def _embed_batch(self, batch: List[str]) -> List[List[float]]:
        """Embed one batch, retrying on transient rate-limit (429) errors."""
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = self.client.models.embed_content(model=self.model_id, contents=batch)
                return [item.values for item in response.embeddings]
            except Exception as exc:  # noqa: BLE001
                is_rate_limit = "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)
                if is_rate_limit and attempt < _MAX_RETRIES:
                    logger.warning(
                        f"Rate limit hit (attempt {attempt}/{_MAX_RETRIES}); "
                        f"waiting {_RATE_LIMIT_WAIT}s before retrying..."
                    )
                    time.sleep(_RATE_LIMIT_WAIT)
                    continue
                logger.error(f"Embedding failed: {exc}")
                return []
        return []

    def embed_one(self, text: str) -> List[float]:
        """Convenience helper: embed a single string (e.g. a search query)."""
        vectors = self.embed([text])
        return vectors[0] if vectors else []
