"""Tests for the character-based chunker."""

import pytest

from engine.splitter import DocumentSplitter


def test_short_text_returns_single_chunk():
    splitter = DocumentSplitter(chunk_size=1000, overlap=100)
    assert splitter.split_text("short") == ["short"]


def test_chunks_have_expected_size_and_overlap():
    text = "abcdefghij" * 20  # 200 characters
    splitter = DocumentSplitter(chunk_size=50, overlap=10)
    chunks = splitter.split_text(text)

    # Every chunk (except possibly the last) is exactly chunk_size long.
    assert all(len(c) == 50 for c in chunks[:-1])

    # The overlap means the tail of one chunk reappears at the head of the next.
    step = 50 - 10
    assert chunks[1].startswith(text[step:step + 10])


def test_reconstruction_covers_whole_text():
    text = "x" * 333
    splitter = DocumentSplitter(chunk_size=100, overlap=20)
    chunks = splitter.split_text(text)
    # Advancing by (chunk_size - overlap) must eventually cover the full length.
    assert chunks[-1].endswith("x")
    assert len("".join(chunks)) >= len(text)


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        DocumentSplitter(chunk_size=100, overlap=100)
