"""
Example usage of the Endee client wrapper.

This script demonstrates how to:
1. Connect to an Endee server
2. Create an HNSW index with cosine similarity
3. Insert vectors with metadata
4. Query for similar vectors
5. Handle connection errors with retry logic

Prerequisites:
- Endee server running on localhost:8080
- Run: docker run --ulimit nofile=100000:100000 -p 8080:8080 -v ./endee-data:/data endeeio/endee-server:latest
"""

import numpy as np
from src.storage.endee_client import EndeeClient, EndeeConnectionError


def main():
    """Demonstrate Endee client usage."""

    # Initialize client with retry configuration
    # The client will automatically retry failed connections with exponential backoff
    client = EndeeClient(
        base_url="http://localhost:8080",
        max_retries=3,  # Retry up to 3 times
        timeout=30,
    )

    try:
        # Check if server is healthy
        print("Checking Endee server health...")
        if not client.health_check():
            print("ERROR: Endee server is not reachable!")
            print("Please start the Endee server first:")
            print(
                "  docker run --ulimit nofile=100000:100000 -p 8080:8080 -v ./endee-data:/data endeeio/endee-server:latest"
            )
            return

        print("✓ Endee server is healthy\n")

        # Create an index with HNSW configuration
        # M=16: Number of connections per layer in the HNSW graph
        # ef_construction=200: Size of dynamic candidate list during construction
        # space_type="cosine": Use cosine similarity as distance metric
        print("Creating index 'example_index'...")
        index_name = "example_index"

        try:
            client.create_index(
                name=index_name,
                dimension=384,  # Dimension for all-MiniLM-L6-v2 embeddings
                space_type="cosine",
                m=16,
                ef_construction=200,
                precision="FLOAT32",
            )
            print(f"✓ Index '{index_name}' created successfully\n")
        except Exception as e:
            if "already exists" in str(e).lower():
                print(f"✓ Index '{index_name}' already exists\n")
            else:
                raise

        # Insert sample vectors
        print("Inserting sample vectors...")
        sample_vectors = [
            {
                "id": "doc1",
                "vector": np.random.randn(384).astype(np.float32),
                "meta": {
                    "title": "Introduction to Machine Learning",
                    "category": "technology",
                    "author": "John Doe",
                },
            },
            {
                "id": "doc2",
                "vector": np.random.randn(384).astype(np.float32),
                "meta": {
                    "title": "Deep Learning Fundamentals",
                    "category": "technology",
                    "author": "Jane Smith",
                },
            },
            {
                "id": "doc3",
                "vector": np.random.randn(384).astype(np.float32),
                "meta": {
                    "title": "Cooking with Python",
                    "category": "lifestyle",
                    "author": "Chef Bob",
                },
            },
        ]

        result = client.upsert_vectors(index_name, sample_vectors)
        print(f"✓ Inserted {len(sample_vectors)} vectors\n")

        # Query for similar vectors
        print("Querying for similar vectors...")
        query_vector = np.random.randn(384).astype(np.float32)

        results = client.query(index_name=index_name, vector=query_vector, top_k=3)

        print(f"Found {len(results)} similar documents:")
        for i, result in enumerate(results, 1):
            print(f"\n{i}. Document ID: {result.get('id')}")
            print(f"   Similarity Score: {result.get('score', 0):.4f}")
            if "meta" in result:
                print(f"   Title: {result['meta'].get('title')}")
                print(f"   Category: {result['meta'].get('category')}")
                print(f"   Author: {result['meta'].get('author')}")

        # Query with filters
        print("\n\nQuerying with category filter (technology only)...")
        filtered_results = client.query(
            index_name=index_name,
            vector=query_vector,
            top_k=3,
            filters={"category": {"$eq": "technology"}},
        )

        print(f"Found {len(filtered_results)} technology documents:")
        for i, result in enumerate(filtered_results, 1):
            print(f"\n{i}. {result.get('meta', {}).get('title')}")
            print(f"   Score: {result.get('score', 0):.4f}")

        # Get index information
        print("\n\nIndex information:")
        info = client.get_index_info(index_name)
        print(f"  Name: {info.get('name')}")
        print(f"  Dimension: {info.get('dimension')}")
        print(f"  Vector Count: {info.get('count', 'N/A')}")

        print("\n✓ Example completed successfully!")

    except EndeeConnectionError as e:
        print(f"\nERROR: Failed to connect to Endee server after retries")
        print(f"Details: {e}")
        print("\nMake sure the Endee server is running:")
        print(
            "  docker run --ulimit nofile=100000:100000 -p 8080:8080 -v ./endee-data:/data endeeio/endee-server:latest"
        )

    except Exception as e:
        print(f"\nERROR: {type(e).__name__}: {e}")

    finally:
        # Clean up
        client.close()
        print("\nConnection closed.")


if __name__ == "__main__":
    main()
