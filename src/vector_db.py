from typing import Any
# from uuid import uuid4

import chromadb

from src.chunker import TextChunk


class ChromaVectorDB:
    def __init__(
        self,
        persist_path: str,
        collection_name: str,
    ) -> None:
        try:
            self.client = chromadb.PersistentClient(path=persist_path)
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise RuntimeError(f"Không thể khởi tạo ChromaDB: {exc}") from exc

    def upsert_documents(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Số lượng chunks và embeddings không khớp")

        if not chunks:
            print("[WARN] Không có chunks để upsert")
            return

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for chunk in chunks:
            article_id = chunk.metadata.get("id", "unknown")
            chunk_index = chunk.metadata.get("chunk_index", 0)
            # _{uuid4().hex[:8]}
            ids.append(f"article_{article_id}_chunk_{chunk_index}") 
            documents.append(chunk.text)
            metadatas.append(chunk.metadata)

        try:
            self.collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise RuntimeError(f"Lỗi khi upsert vào ChromaDB: {exc}") from exc

    def count(self) -> int:
        try:
            return self.collection.count()
        except Exception as exc:
            raise RuntimeError(f"Lỗi khi đếm documents trong ChromaDB: {exc}") from exc

    def query(
    self,
    query_embedding: list[float],
    top_k: int = 5,
    score_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )

            retrieved: list[dict[str, Any]] = []

            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]

            for doc, metadata, distance in zip(documents, metadatas, distances):
                similarity = 1 - distance

                if score_threshold is not None and similarity < score_threshold:
                    continue

                retrieved.append(
                    {
                        "text": doc,
                        "metadata": metadata,
                        "distance": distance,
                        "similarity": similarity,
                    }
                )

            return retrieved

        except Exception as exc:
            raise RuntimeError(f"Lỗi khi query ChromaDB: {exc}") from exc