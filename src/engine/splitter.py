"""
splitter.py — chunking (step 2 of the pipeline).

Embedding models work best on smallish passages, and long documents won't fit in
one embedding anyway. So we break the text into overlapping fixed-size chunks.

The overlap matters: without it, a sentence split across a chunk boundary loses
its context. Repeating a few hundred characters at each boundary keeps ideas that
straddle two chunks searchable in both.

This is the simplest possible strategy (split by character count). Smarter
splitters break on sentence or paragraph boundaries — a natural next step.
"""

from typing import List

from loguru import logger


class DocumentSplitter:
    """Splits text into overlapping fixed-size character chunks."""

    def __init__(self, chunk_size: int = 1000, overlap: int = 100):
        """
        Args:
            chunk_size: Number of characters per chunk.
            overlap: Number of characters repeated from the end of the previous
                chunk at the start of the next, so context isn't lost at borders.
        """
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split_text(self, text: str) -> List[str]:
        """Return ``text`` broken into overlapping chunks."""
        if len(text) <= self.chunk_size:
            return [text]

        chunks: List[str] = []
        start = 0
        step = self.chunk_size - self.overlap  # how far the window advances each time

        while start < len(text):
            chunks.append(text[start:start + self.chunk_size])
            start += step

        logger.info(f"Chunking complete: created {len(chunks)} chunks.")
        return chunks
