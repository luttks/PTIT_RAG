from dataclasses import dataclass
from dotenv import load_dotenv
import os


load_dotenv()


@dataclass(frozen=True)
class Settings:
    postgres_host: str = os.getenv("POSTGRES_HOST", "localhost")
    postgres_port: int = int(os.getenv("POSTGRES_PORT", "5432"))
    postgres_db: str = os.getenv("POSTGRES_DB", "")
    postgres_user: str = os.getenv("POSTGRES_USER", "")
    postgres_password: str = os.getenv("POSTGRES_PASSWORD", "")
    postgres_table: str = os.getenv("POSTGRES_TABLE", "articles")   

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    min_chunk_size: int = int(os.getenv("MIN_CHUNK_SIZE", "200"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))

    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "huggingface")
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL_NAME",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    openai_embedding_model: str = os.getenv(
        "OPENAI_EMBEDDING_MODEL",
        "text-embedding-3-small",
    )

    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")

    generation_provider: str = os.getenv("GENERATION_PROVIDER", "openai")
    generation_model: str = os.getenv("GENERATION_MODEL", "gpt-4.1-mini")

    vector_db_path: str = os.getenv("VECTOR_DB_PATH", "./chroma_db")
    collection_name: str = os.getenv("COLLECTION_NAME", "rag_documents")
    top_k: int = int(os.getenv("TOP_K", "5"))


settings = Settings()


