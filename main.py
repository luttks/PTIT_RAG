from src.config import settings
from src.postgres_loader import PostgresLoader
from src.preprocessor import articles_to_documents
from src.chunker import chunk_documents
from src.embedder import create_embedder
from src.vector_db import ChromaVectorDB
from src.retriever import Retriever
from src.retrieval_evaluator import evaluate_retrieval


def main() -> None:
    loader = PostgresLoader(
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    )

    articles = loader.load_articles(
        table_name=settings.postgres_table,
        limit=5,
    )

    documents = articles_to_documents(articles)

    chunks = chunk_documents(
        documents=documents,
        min_chunk_size=settings.min_chunk_size,
        max_chunk_size=settings.chunk_size,
        overlap_size=settings.chunk_overlap,
    )

    print(f"Loaded articles: {len(articles)}")
    print(f"Converted documents: {len(documents)}")
    print(f"Generated chunks: {len(chunks)}")

    chunk_sizes = [len(chunk.text) for chunk in chunks[:5]]
    print(f"Chunk sizes: {chunk_sizes}")

    print("\nLoading embedding model...")
    embedder = create_embedder(
        provider=settings.embedding_provider,
        model_name=settings.embedding_model_name,
    )

    texts = [chunk.text for chunk in chunks]

    print("Generating embeddings...")
    embeddings = embedder.embed_texts(texts)

    print(f"Generated embeddings: {len(embeddings)}")
    print(f"Embedding dimension: {len(embeddings[0]) if embeddings else 0}")

    print("\nInitializing ChromaDB...")
    vector_db = ChromaVectorDB(
        persist_path=settings.vector_db_path,
        collection_name=settings.collection_name,
    )

    print("Upserting chunks into ChromaDB...")
    vector_db.upsert_documents(
        chunks=chunks,
        embeddings=embeddings,
    )

    print("Indexing completed successfully.")
    print(f"Total vectors in collection: {vector_db.count()}")

    retriever = Retriever(
        embedder=embedder,
        vector_db=vector_db,
        top_k=5,
        score_threshold=None,
    )

    test_cases = [
        {
            "query": "PTIT Job Fair 2026 có bao nhiêu cơ hội việc làm và thực tập?",
            "ground_truth_ids": {648, 650},
        },
        {
            "query": "PTIT hợp tác với KCCI Hàn Quốc về nội dung gì?",
            "ground_truth_ids": {647, 649},
        },
        {
            "query": "PTIT đào tạo chương trình thạc sĩ tích hợp nào?",
            "ground_truth_ids": {646},
        },
    ]

    for test in test_cases:
        query = test["query"]
        ground_truth_ids = test["ground_truth_ids"]

        results = retriever.retrieve(query)

        print("\n" + "=" * 100)
        print(f"Query: {query}")
        print("\nTop retrieved chunks:")

        for rank, item in enumerate(results, start=1):
            metadata = item["metadata"]

            print("-" * 80)
            print(f"Rank: {rank}")
            print(f"Article ID: {metadata.get('id')}")
            print(f"Title: {metadata.get('title')}")
            print(f"Similarity: {item['similarity']:.4f}")
            print(f"Distance: {item['distance']:.4f}")
            print(f"Preview: {item['text'][:300]}")

        metrics = evaluate_retrieval(
            query=query,
            results=results,
            ground_truth_ids=ground_truth_ids,
        )

        print("\nRetrieval Evaluation:")
        for key, value in metrics.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()