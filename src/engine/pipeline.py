"""
pipeline.py — ties the steps together.

Two high-level operations:

* ``ingest`` — parse a document, chunk it, embed the chunks, and save the index.
* ``ask``    — retrieve the most relevant chunks for a question and ask Gemini to
               answer *using only those chunks* (Retrieval-Augmented Generation).

Grounding the model in retrieved text is what stops it from making things up: the
answer has to come from the document, and we show which excerpts it used.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from google import genai
from loguru import logger

from engine.database import SimpleVectorStore
from engine.embedder import DocumentEmbedder
from engine.parser import extract_text
from engine.search import SearchResult, find_top_chunks
from engine.splitter import DocumentSplitter

_GENERATION_MODEL = "gemini-2.5-flash"

_PROMPT_TEMPLATE = """You are a careful research assistant. Answer the user's question using ONLY the excerpts below.
If the answer is not contained in the excerpts, say so plainly and describe what the excerpts DO cover.

EXCERPTS:
{context}

QUESTION:
{question}
"""


@dataclass
class Answer:
    """An answer plus the source chunks it was grounded in."""
    text: str
    sources: List[SearchResult]


def ingest(
    source: str | Path,
    index_name: str = "othello_index",
    chunk_size: int = 1000,
    overlap: int = 100,
) -> int:
    """Build a searchable index from a document.

    Returns the number of chunks indexed (0 if ingestion failed).
    """
    text = extract_text(source)
    if not text:
        return 0

    chunks = DocumentSplitter(chunk_size=chunk_size, overlap=overlap).split_text(text)
    vectors = DocumentEmbedder().embed(chunks)
    if not vectors:
        logger.error("No embeddings were produced — aborting ingest.")
        return 0

    ids = [f"chunk_{i}" for i in range(len(chunks))]
    SimpleVectorStore(index_name).save(chunks=chunks, vectors=vectors, ids=ids)
    return len(chunks)


def ask(
    question: str,
    index_name: str = "othello_index",
    top_k: int = 5,
    min_score: float = 0.30,
) -> Answer:
    """Answer ``question`` from the given index using retrieval + Gemini."""
    sources = find_top_chunks(question, index_name=index_name, top_k=top_k, min_score=min_score)

    if not sources:
        return Answer(
            text="I couldn't find anything relevant to that question in this document.",
            sources=[],
        )

    context = "\n---\n".join(s.text for s in sources)
    prompt = _PROMPT_TEMPLATE.format(context=context, question=question)

    load_dotenv()
    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    try:
        response = client.models.generate_content(model=_GENERATION_MODEL, contents=prompt)
        text = response.text
    except Exception as exc:  # noqa: BLE001 — keep the CLI usable on API/quota errors
        logger.error(f"Generation failed: {exc}")
        text = (
            "The language model call failed (often a free-tier rate limit). "
            "The retrieved excerpts below are still shown so you can read the source directly."
        )

    return Answer(text=text, sources=sources)
