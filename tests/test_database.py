"""Round-trip test for the tiny on-disk vector store."""

import numpy as np
import pytest

import engine.database as database
from engine.database import SimpleVectorStore


def test_save_then_load_round_trips(tmp_path, monkeypatch):
    # Redirect storage to a temp folder so tests never touch the real data dir.
    monkeypatch.setattr(database, "_STORAGE_DIR", tmp_path)

    store = SimpleVectorStore(name="unit_test_index")
    assert not store.exists()

    chunks = ["first chunk", "second chunk"]
    vectors = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    ids = ["chunk_0", "chunk_1"]
    store.save(chunks=chunks, vectors=vectors, ids=ids)

    assert store.exists()

    loaded_ids, loaded_chunks, loaded_vectors = store.load()
    assert loaded_ids == ids
    assert loaded_chunks == chunks
    assert np.allclose(loaded_vectors, np.array(vectors, dtype=np.float32))


def test_load_missing_index_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "_STORAGE_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        SimpleVectorStore(name="does_not_exist").load()
