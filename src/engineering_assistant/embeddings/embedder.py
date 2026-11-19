"""Turn text into vectors with a Sentence Transformers model."""
import numpy as np


class Embedder:
    """One object = one model. Documents and queries must go through the same Embedder."""

    def __init__(self, model_name: str, batch_size: int = 64, normalize: bool = True,
                 device=None, model=None):
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        if model is None:                       # tests pass a fake model; real use loads it
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name, device=device)
        self.model = model
        get_dim = getattr(model, "get_embedding_dimension", None) \
                  or model.get_sentence_embedding_dimension
        self.dim = get_dim()
        self.max_seq_length = getattr(model, "max_seq_length", None)

    def info(self) -> dict:
        """Recorded next to the vectors, so we can check queries use the same model later."""
        return {"model_name": self.model_name, "dim": self.dim,
                "normalized": self.normalize, "max_seq_length": self.max_seq_length}

    def _encode(self, texts, show_progress=False):
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self.model.encode(list(texts), batch_size=self.batch_size,
                                 normalize_embeddings=self.normalize,
                                 convert_to_numpy=True, show_progress_bar=show_progress)
        vecs = np.asarray(vecs, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[1] != self.dim:
            raise ValueError(f"Unexpected embedding shape {vecs.shape}, expected (n, {self.dim})")
        return vecs

    def embed_documents(self, texts, show_progress=True):
        return self._encode(texts, show_progress)

    def embed_query(self, text: str):
        if not text or not text.strip():
            raise ValueError("Query is empty")
        return self._encode([text])[0]
