"""
Example usage of DocumentStore class.

This script demonstrates how to:
1. Initialize DocumentStore with EndeeClient
2. Add documents with embeddings
3. Batch add multiple documents
4. Retrieve documents by ID
5. Search for similar documents
6. Get document count

Note: This example uses mock embeddings. In a real application,
you would use the EmbeddingGenerator to create embeddings from text.
"""

import numpy as np
from src.storage import DocumentStore, EndeeClient


def main():
    """Demonstrate DocumentStore usage."""

    print("=" * 60)
    print("DocumentStore Example")
    print("=" * 60)

    # Initialize EndeeClient
    # Note: In production, ensure Endee server is running at this URL
    print("\n1. Initializing EndeeClient...")
    client = EndeeClient(base_url="http://localhost:8080", max_retries=3, timeout=30)

    # Initialize DocumentStore
    print("2. Initializing DocumentStore...")
    store = DocumentStore(client=client, index_name="example_index", embedding_dim=384)
    print(f"   Index: {store.index_name}")
    print(f"   Embedding dimension: {store.embedding_dim}")

    # Add a single document
    print("\n3. Adding a single document...")
    text1 = "Machine learning is a subset of artificial intelligence."
    embedding1 = np.random.randn(384).astype(np.float32)  # Mock embedding
    metadata1 = {"title": "ML Introduction", "category": "AI"}

    doc_id1 = store.add_document(text1, embedding1, metadata1)
    print(f"   Added document with ID: {doc_id1}")

    # Add documents in batch
    print("\n4. Adding documents in batch...")
    documents = [
        {
            "text": "Deep learning uses neural networks with multiple layers.",
            "embedding": np.random.randn(384).astype(np.float32),
            "metadata": {"title": "Deep Learning", "category": "AI"},
        },
        {
            "text": "Natural language processing enables computers to understand text.",
            "embedding": np.random.randn(384).astype(np.float32),
            "metadata": {"title": "NLP Basics", "category": "AI"},
        },
        {
            "text": "Computer vision allows machines to interpret visual information.",
            "embedding": np.random.randn(384).astype(np.float32),
            "metadata": {"title": "Computer Vision", "category": "AI"},
        },
    ]

    doc_ids = store.add_documents_batch(documents)
    print(f"   Added {len(doc_ids)} documents")
    for i, doc_id in enumerate(doc_ids, 1):
        print(f"   - Document {i}: {doc_id}")

    # Get document count
    print("\n5. Getting document count...")
    count = store.get_document_count()
    print(f"   Total documents in store: {count}")

    # Retrieve a document by ID
    print("\n6. Retrieving document by ID...")
    retrieved = store.get_document(doc_id1)
    if retrieved:
        print(f"   Document ID: {retrieved.doc_id}")
        print(f"   Text: {retrieved.text}")
        print(f"   Metadata: {retrieved.metadata}")
        print(f"   Embedding shape: {retrieved.embedding.shape}")
        print(f"   Timestamp: {retrieved.timestamp}")

    # Search for similar documents
    print("\n7. Searching for similar documents...")
    query_embedding = np.random.randn(384).astype(np.float32)  # Mock query

    try:
        results = store.search_similar(query_embedding, k=3)
        print(f"   Found {len(results)} similar documents:")

        for result in results:
            print(f"\n   Rank {result.rank}:")
            print(f"   - Document ID: {result.doc_id}")
            print(f"   - Similarity Score: {result.similarity_score:.4f}")
            print(f"   - Text: {result.text[:60]}...")
            print(f"   - Metadata: {result.metadata}")
    except Exception as e:
        print(f"   Search failed (Endee server may not be running): {e}")

    print("\n" + "=" * 60)
    print("Example completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
