#!/usr/bin/env python3
"""
Sample Data Ingestion Script

This script loads all sample documents from data/samples/ directory
into the Endee semantic search system with progress reporting.

Usage:
    python scripts/load_samples.py [--config CONFIG_PATH]

Requirements:
    - Sample documents in data/samples/ directory
    - Configuration file (default: config/config.yaml)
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
from utils.logger import setup_logging, get_logger


def load_sample_documents(config_path: str = "config/config.yaml"):
    """Load all sample documents into the search index.

    Args:
        config_path: Path to configuration file

    Returns:
        Tuple of (success_count, total_count, elapsed_time)
    """
    # Set up logging
    setup_logging(log_level="INFO", log_file="./logs/system.log")
    logger = get_logger("LoadSamples")

    logger.info("Starting sample data ingestion")
    print("=" * 80)
    print("Sample Data Ingestion Script")
    print("=" * 80)

    # Find sample files
    samples_dir = Path("data/samples")
    if not samples_dir.exists():
        logger.error(f"Sample directory not found: {samples_dir}")
        print(f"\n❌ Error: Sample directory not found: {samples_dir}")
        print("Please ensure sample documents are available in data/samples/")
        return 0, 0, 0

    sample_files = sorted(samples_dir.glob("*.txt"))
    if not sample_files:
        logger.error("No sample files found")
        print(f"\n❌ Error: No .txt files found in {samples_dir}")
        return 0, 0, 0

    print(f"\n📦 Found {len(sample_files)} sample document(s)")

    # Load configuration
    try:
        logger.info(f"Loading configuration from: {config_path}")
        print(f"⚙️  Loading configuration from: {config_path}")
        config_manager = ConfigurationManager(config_path)
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        print(f"\n❌ Error loading configuration: {e}")
        return 0, len(sample_files), 0

    # Initialize components
    try:
        logger.info("Initializing embedding generator")
        print(
            f"🧠 Initializing embedding generator (model: {config_manager.embedding_model})"
        )
        embedding_generator = EmbeddingGenerator(
            model_name=config_manager.embedding_model
        )
        print(f"   ✓ Embedding dimension: {embedding_generator.embedding_dimension}")

        logger.info("Initializing document store")
        print(f"💾 Initializing document store")
        
        # Create EndeeClient
        from storage import EndeeClient
        index_name = config_manager.endee_config.get("index_name", "semantic_search")
        base_url = config_manager.endee_config.get("base_url", "http://localhost:8080")
        
        endee_client = EndeeClient(base_url=base_url)
        
        document_store = DocumentStore(
            client=endee_client,
            index_name=index_name,
            embedding_dim=embedding_generator.embedding_dimension
        )
        print(f"   ✓ Endee URL: {base_url}")
        print(f"   ✓ Index name: {index_name}")

    except Exception as e:
        logger.error(f"Failed to initialize components: {e}")
        print(f"\n❌ Error initializing components: {e}")
        return 0, len(sample_files), 0

    # Ingest documents with progress reporting
    print(f"\n🔄 Ingesting {len(sample_files)} sample document(s)...")
    print("-" * 80)

    start_time = time.time()
    success_count = 0
    failed_files = []

    for i, file_path in enumerate(sample_files, 1):
        try:
            # Progress indicator
            progress_pct = (i / len(sample_files)) * 100
            print(
                f"[{i:2d}/{len(sample_files)}] ({progress_pct:5.1f}%) {file_path.name:50s} ",
                end="",
                flush=True,
            )

            # Read document
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()

            # Generate embedding
            embedding = embedding_generator.generate_embedding(text)

            # Store document
            doc_id = document_store.add_document(
                doc_id=None,  # Auto-generate ID
                text=text,
                embedding=embedding,
                metadata={
                    "source": str(file_path),
                    "filename": file_path.name,
                    "format": "txt",
                    "sample": True,
                    "category": extract_category(file_path.name),
                },
            )

            print(f"✓")
            success_count += 1
            logger.info(
                f"Successfully ingested: {file_path.name} (ID: {doc_id[:8]}...)"
            )

        except Exception as e:
            print(f"❌")
            failed_files.append((file_path.name, str(e)))
            logger.error(f"Failed to ingest {file_path.name}: {e}")

    elapsed_time = time.time() - start_time

    # Persist the index
    print("-" * 80)
    print(f"💾 Persisting index to disk...", end=" ", flush=True)
    try:
        document_store.persist()
        print("✓")
        logger.info("Index persisted successfully")
    except Exception as e:
        print(f"❌")
        logger.error(f"Failed to persist index: {e}")
        print(f"⚠️  Warning: Index not persisted: {e}")

    # Summary
    print("\n" + "=" * 80)
    print("Ingestion Summary")
    print("=" * 80)
    print(f"✅ Successfully ingested: {success_count}/{len(sample_files)} documents")
    print(f"⏱️  Total time: {elapsed_time:.2f} seconds")
    print(f"📊 Average time per document: {elapsed_time/len(sample_files):.2f} seconds")
    print(f"📈 Total documents in index: {document_store.get_document_count()}")

    if failed_files:
        print(f"\n❌ Failed documents ({len(failed_files)}):")
        for filename, error in failed_files:
            print(f"   - {filename}: {error}")

    print("=" * 80)

    logger.info(
        f"Ingestion completed: {success_count}/{len(sample_files)} documents in {elapsed_time:.2f}s"
    )

    return success_count, len(sample_files), elapsed_time


def extract_category(filename: str) -> str:
    """Extract category from filename.

    Args:
        filename: Name of the file

    Returns:
        Category string
    """
    # Simple category extraction based on keywords in filename
    filename_lower = filename.lower()

    if any(
        kw in filename_lower
        for kw in ["cnn", "vision", "image", "object", "segmentation", "facial"]
    ):
        return "Computer Vision"
    elif any(
        kw in filename_lower
        for kw in [
            "nlp",
            "language",
            "text",
            "sentiment",
            "translation",
            "word",
            "named_entity",
            "question",
            "speech",
        ]
    ):
        return "Natural Language Processing"
    elif any(
        kw in filename_lower
        for kw in [
            "neural",
            "deep",
            "network",
            "rnn",
            "transformer",
            "attention",
            "gan",
            "autoencoder",
        ]
    ):
        return "Deep Learning"
    elif any(
        kw in filename_lower
        for kw in ["supervised", "unsupervised", "reinforcement", "learning"]
    ):
        return "Machine Learning Paradigms"
    elif any(
        kw in filename_lower
        for kw in ["data", "preprocessing", "feature", "evaluation", "cross_validation"]
    ):
        return "Data Science"
    elif any(
        kw in filename_lower
        for kw in [
            "gradient",
            "backpropagation",
            "optimization",
            "loss",
            "activation",
            "regularization",
            "batch_norm",
        ]
    ):
        return "Training & Optimization"
    elif any(
        kw in filename_lower
        for kw in ["tree", "forest", "svm", "ensemble", "clustering"]
    ):
        return "Classical ML Algorithms"
    elif any(
        kw in filename_lower
        for kw in [
            "deployment",
            "mlops",
            "hyperparameter",
            "anomaly",
            "recommendation",
            "time_series",
        ]
    ):
        return "ML Applications & Operations"
    else:
        return "General"


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Load sample documents into Endee semantic search system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to configuration file (default: config/config.yaml)",
    )

    args = parser.parse_args()

    # Load samples
    success_count, total_count, elapsed_time = load_sample_documents(args.config)

    # Exit with appropriate code
    if success_count == total_count and total_count > 0:
        print("\n✅ All sample documents loaded successfully!")
        print(f"\nYou can now search using:")
        print(f'  python main.py search "your query here" --k 10')
        return 0
    elif success_count > 0:
        print(f"\n⚠️  Partial success: {success_count}/{total_count} documents loaded")
        return 1
    else:
        print("\n❌ Failed to load sample documents")
        return 1


if __name__ == "__main__":
    sys.exit(main())
