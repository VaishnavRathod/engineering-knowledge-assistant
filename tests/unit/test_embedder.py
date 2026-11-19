import numpy as np
import pytest
from engineering_assistant.embeddings.embedder import Embedder


class FakeModel:
    """Deterministic stand-in for SentenceTransformer: no download needed."""
    max_seq_length = 256

    def get_sentence_embedding_dimension(self):
        return 8

    def encode(self, texts, batch_size, normalize_embeddings, convert_to_numpy,
               show_progress_bar):
        out = []
        for t in texts:
            rng = np.random.default_rng(abs(hash(t)) % (2**32))
            v = rng.normal(size=8)
            if normalize_embeddings:
                v = v / np.linalg.norm(v)
            out.append(v)
        return np.array(out)


def make(normalize=True):
    return Embedder("fake-model", normalize=normalize, model=FakeModel())


def test_document_embedding_shape():
    vecs = make().embed_documents(["a", "b", "c"], show_progress=False)
    assert vecs.shape == (3, 8)
    assert vecs.dtype == np.float32


def test_query_embedding_shape():
    assert make().embed_query("spindle vibration").shape == (8,)


def test_vectors_are_normalized():
    vecs = make().embed_documents(["a", "b"], show_progress=False)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)


def test_same_text_same_vector_for_query_and_document():
    e = make()
    doc = e.embed_documents(["check coolant level"], show_progress=False)[0]
    q = e.embed_query("check coolant level")
    assert np.allclose(doc, q)


def test_empty_list_gives_empty_matrix():
    assert make().embed_documents([], show_progress=False).shape == (0, 8)


def test_empty_query_rejected():
    with pytest.raises(ValueError):
        make().embed_query("   ")


def test_info_records_model():
    info = make().info()
    assert info["model_name"] == "fake-model" and info["dim"] == 8
