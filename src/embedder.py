from abc import ABC, abstractmethod
from typing import List

from sentence_transformers import SentenceTransformer


class BaseEmbedder(ABC):
    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        pass

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


class HuggingFaceEmbedder(BaseEmbedder):
    def __init__(self, model_name: str) -> None:
        try:
            self.model = SentenceTransformer(model_name)
        except Exception as exc:
            raise RuntimeError(f"Không thể load embedding model: {exc}") from exc

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        try:
            embeddings = self.model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return embeddings.tolist()
        except Exception as exc:
            raise RuntimeError(f"Lỗi khi tạo embeddings: {exc}") from exc


def create_embedder(provider: str, model_name: str) -> BaseEmbedder:
    provider = provider.lower()

    if provider == "huggingface":
        return HuggingFaceEmbedder(model_name=model_name)

    raise ValueError(f"Embedding provider chưa hỗ trợ: {provider}")