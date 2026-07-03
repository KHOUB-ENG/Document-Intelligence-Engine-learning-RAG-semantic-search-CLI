# Document Intelligence Engine

[![CI](https://github.com/KHOUB-ENG/doc-intel-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/KHOUB-ENG/doc-intel-cli/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)

A command-line tool that lets you **ask questions about a document in plain English** and get
answers grounded in the actual text — think of it as a much smarter `Ctrl-F` that searches by
*meaning* instead of exact keywords.

> ### 📚 About this project — a learning project, not a product
> I'm an **Aerospace Engineering student**, not a professional AI engineer. I built this to
> *learn how modern AI search actually works under the hood* — embeddings, vectors, semantic
> similarity, and Retrieval-Augmented Generation (RAG). To make sure I understood the concepts
> rather than just gluing libraries together, I **implemented the vector search by hand with
> NumPy** instead of reaching for a ready-made vector database like FAISS or a framework like
> LangChain. The goal was understanding, not production-readiness — and the code is commented
> in that spirit, explaining the *why* at each step.

## What it does

Point it at a PDF or text file. It splits the document into overlapping chunks, converts each
chunk into an **embedding** (a vector that captures its meaning), and stores them. When you ask
a question, it embeds your question the same way, finds the chunks whose meaning is closest
(using **cosine similarity**), and asks Google Gemini to answer *using only those excerpts* —
then shows you which excerpts it used.

## How it works (the pipeline)

```mermaid
flowchart LR
    A[PDF / .txt] --> B[Parse<br/>extract text]
    B --> C[Split<br/>overlapping chunks]
    C --> D[Embed<br/>Gemini embeddings]
    D --> E[(Vector store<br/>NumPy + JSON)]
    Q[Your question] --> F[Embed question]
    E --> G[Cosine similarity<br/>find closest chunks]
    F --> G
    G --> H[Gemini answers<br/>using only those chunks]
    H --> I[Answer + cited sources]
```

Each stage is its own small, commented module in `src/engine/`:

| Module | Role |
|--------|------|
| `parser.py` | Extract text from a `.pdf` or `.txt` file |
| `splitter.py` | Break text into overlapping fixed-size chunks |
| `embedder.py` | Turn chunks into embedding vectors (with rate-limit retries) |
| `database.py` | A tiny hand-built vector store (`.npy` + JSON) |
| `search.py` | Cosine-similarity retrieval — the core maths |
| `pipeline.py` | Ties ingest + ask together (the RAG loop) |
| `cli.py` | The `click` command-line interface |

## Quick start

```bash
# 1. Install (creates the `doc-intel` command)
pip install -e .

# 2. Add your API key (free from https://aistudio.google.com/apikey)
cp .env.example .env      # then edit .env and paste your key

# 3. Ask a question about the included sample (Shakespeare's Othello)
doc-intel ask "What is the significance of the handkerchief?"
```

No install? `python run_app.py ask "..."` works too.

### Indexing your own document

```bash
doc-intel ingest path/to/your.pdf --name mydoc
doc-intel ask "What are the key findings?" --name mydoc
doc-intel chat --name mydoc          # interactive question loop
```

## Example

```
$ doc-intel ask "What is the significance of the handkerchief?" --top-k 3

============================================================
The handkerchief is a family heirloom with supposed magical properties, given to
Othello's mother by an Egyptian charmer as a token that would secure a husband's love.
Othello gives it to Desdemona and treats her inability to produce it as proof of
infidelity — making it the object around which the tragedy's jealousy turns.
============================================================

Sources (most relevant first):
  [1] similarity 0.69 — This hand is moist, my Lady …
  [2] similarity 0.68 — That Handkerchiefe Did an aegyptian to my Mother giue: She was a Charmer …
  [3] similarity 0.66 — There's Magicke in the web of it …
```

## What I learned

- **Embeddings** turn text into vectors where distance ≈ difference in meaning.
- **Cosine similarity** compares vectors by *direction*, not magnitude — I wrote it out with
  NumPy (`search.py`) so the maths isn't a black box.
- **Chunking with overlap** matters: too big and retrieval is vague, too small and ideas get
  split across boundaries.
- **RAG** (retrieval + generation) keeps the model grounded in real source text and lets you
  show citations, instead of trusting a model's memory.
- Real-world engineering details: **API rate limits** (the embedder retries on the free tier),
  packaging a CLI, and writing tests for the parts that are pure logic.

## Testing

```bash
pip install -e ".[dev]"
pytest
```

The suite covers the deterministic core — the chunker, the cosine-similarity maths, and the
vector-store round-trip — and runs in CI on Python 3.11 and 3.12. (No API key needed; the tests
never hit the network.)

## Limitations & next steps

This is a learning project, so it's deliberately simple. If I took it further I'd:
- split on sentence/paragraph boundaries instead of fixed character counts;
- store page numbers so citations can point to a location in the document;
- support more file types and multiple documents in one index;
- add a small evaluation set to measure retrieval quality.

## Tech stack

**Python** · **Google Gemini** (`gemini-embedding-001` for embeddings, `gemini-2.5-flash` for
answers) · **NumPy** (vector maths) · **pypdf** · **click** · **loguru** · **pytest**

## Credits & license

- Code: **MIT** — see [LICENSE](LICENSE).
- Sample document: *Othello* by William Shakespeare, public domain, via
  [Project Gutenberg](https://www.gutenberg.org/ebooks/2267).
