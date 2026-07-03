"""
parser.py — document ingestion (step 1 of the pipeline).

Reads a source document (PDF or plain text) and returns its raw text. Before we
can search a document semantically, we need its text in memory.

Learning note: I kept extraction deliberately simple — PDFs go through `pypdf`,
`.txt` files are read directly. Real-world extraction (scanned PDFs, multi-column
layouts, tables) is much harder and wasn't the focus of this learning project.
"""

from pathlib import Path

from loguru import logger

try:
    import pypdf
except ImportError:  # pypdf is only needed for PDF input
    pypdf = None


def extract_text(path: str | Path) -> str:
    """Extract plain text from a ``.pdf`` or ``.txt`` file.

    Args:
        path: Path to the document.

    Returns:
        The document's text, or an empty string if it couldn't be read.
    """
    path = Path(path)

    if not path.exists():
        logger.error(f"File not found: {path}")
        return ""

    suffix = path.suffix.lower()

    if suffix == ".txt":
        text = path.read_text(encoding="utf-8", errors="ignore")
        logger.success(f"Read {len(text):,} characters from {path.name}")
        return text

    if suffix == ".pdf":
        if pypdf is None:
            logger.error("pypdf is not installed — cannot read PDFs. Run: pip install pypdf")
            return ""
        try:
            reader = pypdf.PdfReader(str(path))
            pages = [page.extract_text() for page in reader.pages if page.extract_text()]
            logger.success(f"Extracted {len(pages)} pages from {path.name}")
            return "\n".join(pages)
        except Exception as exc:  # noqa: BLE001 — surface any parsing error clearly
            logger.error(f"Error reading PDF {path.name}: {exc}")
            return ""

    logger.error(f"Unsupported file type '{suffix}'. Use a .pdf or .txt file.")
    return ""
