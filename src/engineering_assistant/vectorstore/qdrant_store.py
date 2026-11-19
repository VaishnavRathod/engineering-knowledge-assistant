"""Store chunk vectors + metadata in Qdrant, and search them."""
import uuid

from qdrant_client import QdrantClient, models

# Fixed namespace: the same chunk_id always maps to the same Qdrant point ID.
_NAMESPACE = uuid.UUID("6f1c2a52-3b7e-4c1d-9a8e-2f5b7c9d0e11")


def point_id(chunk_id: str) -> str:
    """Qdrant needs a UUID or integer ID; derive a stable UUID from our string chunk ID."""
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


class QdrantStore:
    INDEXED_FIELDS = ("document_id", "document_name", "chunking_config")

    def __init__(self, client: QdrantClient, collection: str, dim: int, embedding_model: str):
        self.client = client
        self.collection = collection
        self.dim = dim
        self.embedding_model = embedding_model

    # --- setup -----------------------------------------------------------
    def ensure_collection(self) -> bool:
        """Create the collection if missing. If it exists, check it matches. Returns True if created."""
        if self.client.collection_exists(self.collection):
            params = self.client.get_collection(self.collection).config.params.vectors
            if params.size != self.dim or params.distance != models.Distance.COSINE:
                raise ValueError(
                    f"Collection '{self.collection}' has size={params.size}, "
                    f"distance={params.distance}; expected size={self.dim}, COSINE. "
                    "Use a new collection name instead of mixing models.")
            return False
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
        )
        for field in self.INDEXED_FIELDS:          # indexes make metadata filters fast
            self.client.create_payload_index(self.collection, field,
                                             field_schema=models.PayloadSchemaType.KEYWORD)
        return True

    # --- write -----------------------------------------------------------
    def upsert_chunks(self, chunks, vectors, batch_size: int = 256) -> int:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        if len(vectors) and len(vectors[0]) != self.dim:
            raise ValueError(f"Vector dim {len(vectors[0])} != collection dim {self.dim}")
        for i in range(0, len(chunks), batch_size):
            points = [
                models.PointStruct(
                    id=point_id(c.chunk_id),
                    vector=[float(x) for x in v],
                    payload={**c.model_dump(), "embedding_model": self.embedding_model},
                )
                for c, v in zip(chunks[i:i + batch_size], vectors[i:i + batch_size])
            ]
            self.client.upsert(self.collection, points=points, wait=True)
        return len(chunks)

    def delete_document(self, document_id: str) -> None:
        self.client.delete(self.collection,
                           points_selector=models.FilterSelector(filter=self._filter(document_id)),
                           wait=True)

    # --- read ------------------------------------------------------------
    @staticmethod
    def _filter(document_id=None, document_name=None):
        must = []
        if document_id:
            must.append(models.FieldCondition(key="document_id",
                                              match=models.MatchValue(value=document_id)))
        if document_name:
            must.append(models.FieldCondition(key="document_name",
                                              match=models.MatchValue(value=document_name)))
        return models.Filter(must=must) if must else None

    def search(self, query_vector, k: int = 5, document_id=None, document_name=None):
        """Return [(score, payload), ...], best first."""
        if len(query_vector) != self.dim:
            raise ValueError(f"Query dim {len(query_vector)} != collection dim {self.dim}")
        res = self.client.query_points(
            self.collection,
            query=[float(x) for x in query_vector],
            limit=k,
            query_filter=self._filter(document_id, document_name),
            with_payload=True,
        )
        return [(p.score, p.payload) for p in res.points]

    def count(self, document_id=None) -> int:
        return self.client.count(self.collection, count_filter=self._filter(document_id),
                                 exact=True).count
