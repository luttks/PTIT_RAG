from typing import Any

from src.embedder import BaseEmbedder
from src.vector_db import ChromaVectorDB


class Retriever:
    def __init__(
        self,
        embedder: BaseEmbedder,
        vector_db: ChromaVectorDB,
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> None:
        self.embedder = embedder
        self.vector_db = vector_db
        self.top_k = top_k
        self.score_threshold = score_threshold

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        if not query.strip():
            return []

        query_embedding = self.embedder.embed_query(query)

        return self.vector_db.query(
            query_embedding=query_embedding,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
        )