"""Utility functions for chunk evaluation tests."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from src.chunker import RecursiveTextSplitter, TextChunk, chunk_documents
from src.embedder import create_embedder
from src.vector_db import ChromaVectorDB


# ── CSV helpers ──────────────────────────────────────────────────────────────

def load_csv_articles(csv_path: str | Path) -> list[dict[str, Any]]:
    """Load articles from CSV file exported from the database."""
    articles = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            articles.append(row)
    return articles


def article_to_document(article: dict[str, Any]) -> dict[str, Any]:
    """Convert a CSV row (dict) into a document compatible with the chunker."""
    content = article.get("content", "")
    content = re.sub(r"\[IMAGES\].*?\[/IMAGES\]", "", content, flags=re.DOTALL)
    content = re.sub(r"\[ATTACHMENTS\].*?\[/ATTACHMENTS\]", "", content, flags=re.DOTALL)
    content = re.sub(r"\[IMAGE\].*", "", content)
    content = re.sub(r"\[PDF\].*", "", content)
    content = re.sub(r"\[/?LIST.*?\]", "", content)
    content = re.sub(r"\[BODY\]", "", content)
    content = re.sub(r"[ \t]+", " ", content)
    content = re.sub(r"\n{3,}", "\n\n", content).strip()

    title = article.get("title", "")
    category = article.get("category", "")
    date_published = article.get("date_published", "")
    summary = article.get("summary", "") or ""

    text = f"# {title}\n\nDanh mục: {category}\nNgày đăng: {date_published}\nTóm tắt: {summary}\n\n{content}"

    return {
        "text": text,
        "metadata": {
            "id": article.get("id", ""),
            "title": title,
            "category": category,
            "date_published": date_published,
        },
    }


# ── Chunking helpers ──────────────────────────────────────────────────────────

CHUNK_CONFIGS: list[dict[str, Any]] = [
    {"name": "A: Small (300/50)",  "chunk_size": 300, "chunk_overlap": 50},
    {"name": "B: Balanced (500/80)", "chunk_size": 500, "chunk_overlap": 80},
    {"name": "C: Large (700/120)", "chunk_size": 700, "chunk_overlap": 120},
    {"name": "D: Current (650/150)", "chunk_size": 650, "chunk_overlap": 150},
]


def build_chunks(
    documents: list[dict[str, Any]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextChunk]:
    """Chunk documents using the RecursiveTextSplitter."""
    splitter = RecursiveTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    all_chunks: list[TextChunk] = []
    for doc in documents:
        text = doc["text"]
        metadata = doc["metadata"]
        raw = splitter.split_text(text)
        for idx, chunk_text in enumerate(raw):
            all_chunks.append(
                TextChunk(
                    text=chunk_text,
                    metadata={
                        **metadata,
                        "chunk_index": idx,
                        "chunk_size": len(chunk_text),
                    },
                )
            )
    return all_chunks


# ── Embedding helpers ────────────────────────────────────────────────────────

def create_embedder_for_test(model_name: str, provider: str = "huggingface"):
    """Create an embedder for testing."""
    return create_embedder(provider=provider, model_name=model_name)


# ── ChromaDB helpers ─────────────────────────────────────────────────────────

def index_chunks(
    chunks: list[TextChunk],
    embeddings: list[list[float]],
    persist_path: str,
    collection_name: str,
) -> ChromaVectorDB:
    """Index chunks into a ChromaDB collection."""
    db = ChromaVectorDB(persist_path=persist_path, collection_name=collection_name)
    db.upsert_documents(chunks, embeddings)
    return db


# ── Question loading ─────────────────────────────────────────────────────────

def load_questions(json_path: str | Path) -> list[dict[str, Any]]:
    """Load evaluation questions from JSON file."""
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)
