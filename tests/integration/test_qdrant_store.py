"""Runs against Qdrant's in-memory mode: no cloud account or network needed."""
import numpy as np
import pytest
from qdrant_client import QdrantClient

from engineering_assistant.schemas import Chunk
from engineering_assistant.vectorstore.qdrant_store import QdrantStore, point_id

DIM = 4


def chunk(doc, i, text):
    return Chunk(chunk_id=f"{doc}_t200_o40_s_{i:05d}", document_id=doc,
                 document_name=f"{doc}.pdf", page_number=i + 1, text=text,
                 chunk_index=i, token_count=3, chunking_config="t200_o40_s")


def unit(v):
    v = np.array(v, dtype=np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def store():
    s = QdrantStore(QdrantClient(":memory:"), "test", DIM, "fake-model")
    s.ensure_collection()
    chunks = [chunk("docA", 0, "coolant"), chunk("docA", 1, "spindle"), chunk("docB", 0, "pump")]
    vecs = [unit([1, 0, 0, 0]), unit([0, 1, 0, 0]), unit([0, 0, 1, 0])]
    s.upsert_chunks(chunks, vecs)
    return s


def test_point_ids_are_stable_uuids():
    assert point_id("x") == point_id("x")
    assert point_id("x") != point_id("y")


def test_nearest_chunk_is_returned_first(store):
    score, payload = store.search(unit([0.1, 0.9, 0, 0]), k=3)[0]
    assert payload["text"] == "spindle"
    assert score > 0.9


def test_metadata_is_attached(store):
    _, p = store.search(unit([1, 0, 0, 0]), k=1)[0]
    assert p["document_name"] == "docA.pdf" and p["page_number"] == 1
    assert p["chunk_id"] == "docA_t200_o40_s_00000"
    assert p["embedding_model"] == "fake-model"


def test_filter_by_document(store):
    hits = store.search(unit([1, 0, 0, 0]), k=5, document_id="docB")
    assert [p["document_id"] for _, p in hits] == ["docB"]


def test_upsert_twice_does_not_duplicate(store):
    store.upsert_chunks([chunk("docB", 0, "pump")], [unit([0, 0, 1, 0])])
    assert store.count() == 3


def test_delete_document_removes_all_its_chunks(store):
    store.delete_document("docA")
    assert store.count("docA") == 0
    assert store.count() == 1


def test_wrong_dimension_rejected(store):
    with pytest.raises(ValueError):
        store.search([1.0, 0.0], k=1)
    with pytest.raises(ValueError):
        store.upsert_chunks([chunk("docC", 0, "x")], [[1.0, 0.0]])


def test_existing_collection_with_other_dim_rejected(store):
    other = QdrantStore(store.client, "test", 8, "other-model")
    with pytest.raises(ValueError):
        other.ensure_collection()


def test_ensure_collection_is_idempotent(store):
    assert store.ensure_collection() is False
    assert store.count() == 3
