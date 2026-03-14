#!/usr/bin/env python3
"""
Example Queries Runner

This script runs the 10 example queries from EXAMPLE_QUERIES.md
and displays the results to demonstrate semantic search capabilities.

Usage:
    python scripts/run_example_queries.py [--config CONFIG_PATH] [--k NUM_RESULTS]
"""

import sys
import argparse
from pathlib import Path
import time

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import ConfigurationManager
from embedding import EmbeddingGenerator
from storage import DocumentStore
from query import QueryProcessor
from utils.logger import setup_logging, get_logger


# Example queries from EXAMPLE_QUERIES.md
EXAMPLE_QUERIES = [
    {
        "id": 1,
        "query": "How do neural networks learn from data?",
        "intent": "Understanding the learning process in neural networks",
        "expected_topics": ["Backpropagation", "Gradient Descent", "Neural Networks"],
    },
    {
        "id": 2,
        "query": "techniques for understanding images with AI",
        "intent": "Computer vision methods and image analysis",
        "expected_topics": [
            "Computer Vision",
            "Convolutional Neural Networks",
            "Image Classification",
        ],
    },
    {
        "id": 3,
        "query": "preventing models from memorizing training data",
        "intent": "Addressing overfitting and improving generalization",
        "expected_topics": ["Overfitting", "Regularization", "Data Augmentation"],
    },
    {
        "id": 4,
        "query": "processing and analyzing human language with computers",
        "intent": "Natural language processing capabilities",
        "expected_topics": [
            "Natural Language Processing",
            "Transformer",
            "Word Embeddings",
        ],
    },
    {
        "id": 5,
        "query": "combining multiple models for better predictions",
        "intent": "Ensemble learning methods",
        "expected_topics": ["Ensemble Methods", "Random Forests", "Transfer Learning"],
    },
    {
        "id": 6,
        "query": "finding patterns in unlabeled data",
        "intent": "Unsupervised learning techniques",
        "expected_topics": [
            "Unsupervised Learning",
            "Clustering",
            "Dimensionality Reduction",
        ],
    },
    {
        "id": 7,
        "query": "making AI systems work in real-world applications",
        "intent": "Deployment and operationalization of ML models",
        "expected_topics": ["Model Deployment", "MLOps", "Transfer Learning"],
    },
    {
        "id": 8,
        "query": "detecting unusual or abnormal behavior in data",
        "intent": "Anomaly detection methods",
        "expected_topics": ["Anomaly Detection", "Autoencoders", "Clustering"],
    },
    {
        "id": 9,
        "query": "improving model performance through parameter selection",
        "intent": "Hyperparameter tuning and optimization",
        "expected_topics": [
            "Hyperparameter Tuning",
            "Model Evaluation",
            "Cross Validation",
        ],
    },
    {
        "id": 10,
        "query": "teaching computers to make decisions through trial and error",
        "intent": "Reinforcement learning concepts",
        "expected_topics": [
            "Reinforcement Learning",
            "Machine Learning",
            "Neural Networks",
        ],
    },
]


def run_example_queries(config_path: str = "config/config.yaml", k: int = 5):
    """Run all example queries and display results.

    Args:
        config_path: Path to configuration file
        k: Number of results to return per query

    Returns:
        True if successful, False otherwise
    """
    # Set up logging
    setup_logging(log_level="INFO", log_file="./logs/system.log")
    logger = get_logger("ExampleQueries")

    logger.info("Starting example queries demonstration")
    print("=" * 80)
    print("Example Queries Demonstration")
    print("Semantic Search with Endee AI")
    print("=" * 80)

    # Load configuration
    try:
        logger.info(f"Loading configuration from: {config_path}")
        config_manager = ConfigurationManager(config_path)
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        print(f"\n❌ Error loading configuration: {e}")
        return False

    # Initialize components
    try:
        logger.info("Initializing components")
        print(f"\n⚙️  Initializing components...")

        embedding_generator = EmbeddingGenerator(
            model_name=config_manager.embedding_model
        )
        print(
            f"   ✓ Embedding generator ready (model: {config_manager.embedding_model})"
        )

        db_path = config_manager.endee_config.get("db_path", "./data/endee.db")
        document_store = DocumentStore(
            db_path=db_path, embedding_dim=embedding_generator.embedding_dimension
        )

        # Load existing index
        if not document_store.load():
            logger.error("No existing index found")
            print("\n❌ No documents in index. Please load samples first:")
            print("   python scripts/load_samples.py")
            return False

        doc_count = document_store.get_document_count()
        if doc_count == 0:
            print("\n❌ No documents in index. Please load samples first:")
            print("   python scripts/load_samples.py")
            return False

        print(f"   ✓ Document store ready ({doc_count} documents)")

        query_processor = QueryProcessor(
            embedding_generator=embedding_generator, document_store=document_store, k=k
        )
        print(f"   ✓ Query processor ready (returning top {k} results)")

    except Exception as e:
        logger.error(f"Failed to initialize components: {e}")
        print(f"\n❌ Error initializing components: {e}")
        return False

    # Run example queries
    print(f"\n🔍 Running {len(EXAMPLE_QUERIES)} example queries...")
    print("=" * 80)

    total_time = 0
    query_times = []

    for example in EXAMPLE_QUERIES:
        print(f"\n{'='*80}")
        print(f"Query {example['id']}: \"{example['query']}\"")
        print(f"Intent: {example['intent']}")
        print(f"Expected Topics: {', '.join(example['expected_topics'])}")
        print("=" * 80)

        try:
            # Process query
            start_time = time.time()
            results = query_processor.process_query(example["query"])
            elapsed_time = (time.time() - start_time) * 1000  # Convert to ms

            total_time += elapsed_time
            query_times.append(elapsed_time)

            # Display results
            print(f"\n⏱️  Query time: {elapsed_time:.2f}ms")
            print(f"📊 Found {len(results)} result(s):\n")

            for i, result in enumerate(results, 1):
                print(f"[{i}] Score: {result.similarity_score:.4f}")

                # Display metadata
                if result.metadata:
                    if "filename" in result.metadata:
                        print(f"    File: {result.metadata['filename']}")
                    if "category" in result.metadata:
                        print(f"    Category: {result.metadata['category']}")

                # Display text preview
                text_preview = result.text[:150]
                if len(result.text) > 150:
                    text_preview += "..."
                print(f"    Preview: {text_preview}\n")

            logger.info(
                f"Query {example['id']} completed in {elapsed_time:.2f}ms with {len(results)} results"
            )

        except Exception as e:
            logger.error(f"Query {example['id']} failed: {e}")
            print(f"\n❌ Query failed: {e}\n")

    # Summary statistics
    print("\n" + "=" * 80)
    print("Summary Statistics")
    print("=" * 80)
    print(f"Total queries: {len(EXAMPLE_QUERIES)}")
    print(f"Total time: {total_time:.2f}ms ({total_time/1000:.2f}s)")
    print(f"Average query time: {total_time/len(EXAMPLE_QUERIES):.2f}ms")
    print(f"Fastest query: {min(query_times):.2f}ms")
    print(f"Slowest query: {max(query_times):.2f}ms")
    print(f"Documents in index: {doc_count}")

    # Performance check
    avg_time = total_time / len(EXAMPLE_QUERIES)
    if avg_time < 500:
        print(f"\n✅ Performance: EXCELLENT (avg {avg_time:.2f}ms < 500ms target)")
    else:
        print(f"\n⚠️  Performance: SLOW (avg {avg_time:.2f}ms > 500ms target)")

    print("=" * 80)

    logger.info(
        f"Example queries completed: {len(EXAMPLE_QUERIES)} queries in {total_time:.2f}ms"
    )

    return True


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run example queries to demonstrate semantic search",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to configuration file (default: config/config.yaml)",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of results to return per query (default: 5)",
    )

    args = parser.parse_args()

    # Run queries
    success = run_example_queries(args.config, args.k)

    if success:
        print("\n✅ Example queries demonstration completed successfully!")
        print("\nFor more details, see: docs/EXAMPLE_QUERIES.md")
        return 0
    else:
        print("\n❌ Example queries demonstration failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
