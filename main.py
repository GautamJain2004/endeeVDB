#!/usr/bin/env python3
"""Main entry point for Endee AI Semantic Search System.

This module provides the command-line interface for the semantic search system.
It supports repository setup, document ingestion, search queries, and demo workflows.
"""

import sys
import argparse
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from utils.logger import setup_logging, get_logger
from repository.repository_manager import RepositoryManager
from config import ConfigurationManager
from embedding import EmbeddingGenerator
from storage import DocumentStore, EndeeClient
from query import QueryProcessor


def create_document_store(config_manager, embedding_generator):
    """Helper function to create DocumentStore with proper EndeeClient.
    
    Args:
        config_manager: ConfigurationManager instance
        embedding_generator: EmbeddingGenerator instance
        
    Returns:
        DocumentStore instance
    """
    index_name = config_manager.endee_config.get("index_name", "semantic_search")
    base_url = config_manager.endee_config.get("base_url", "http://localhost:8080")
    
    endee_client = EndeeClient(base_url=base_url)
    
    return DocumentStore(
        client=endee_client,
        index_name=index_name,
        embedding_dim=embedding_generator.embedding_dimension,
    )


def handle_setup(args, logger):
    """Handle the setup command to fork and clone Endee repository.

    This function orchestrates the complete repository setup workflow:
    1. Star the official Endee repository (optional, may fail without permissions)
    2. Fork the repository to the user's GitHub account
    3. Clone the forked repository to the local dependencies directory

    Args:
        args: Parsed command-line arguments containing github_token
        logger: Logger instance for operation logging

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    endee_repo_url = "https://github.com/endee-io/endee"
    target_path = "./dependencies/endee"

    try:
        logger.info("Initializing Repository Manager")
        print("Setting up Endee repository...")

        # Initialize RepositoryManager with GitHub token for API authentication
        repo_manager = RepositoryManager(args.github_token)

        # Step 1: Star the repository (optional - may fail if token lacks permissions)
        # This is a courtesy action and won't block the setup if it fails
        logger.info(f"Attempting to star repository: {endee_repo_url}")
        print(f"⭐ Attempting to star repository: {endee_repo_url}")
        try:
            repo_manager.star_repository(endee_repo_url)
            print("✓ Repository starred successfully")
        except Exception as star_error:
            # Log warning but continue - starring is optional
            logger.warning(
                f"Could not star repository (continuing anyway): {star_error}"
            )
            print(
                f"⚠ Could not star repository (token may lack permissions, continuing...)"
            )

        
        logger.info(f"Forking repository: {endee_repo_url}")
        print(f"🔱 Forking repository to your account...")
        fork_url = repo_manager.fork_repository(endee_repo_url)
        print(f"✓ Repository forked successfully: {fork_url}")

       
        logger.info(f"Cloning forked repository to: {target_path}")
        print(f"📥 Cloning forked repository to: {target_path}")
        repo_manager.clone_repository(fork_url, target_path)
        print(f"✓ Repository cloned successfully to: {target_path}")

        print("\n✅ Setup completed successfully!")
        print(f"\nEndee repository has been:")
        print(f"  - Starred at: {endee_repo_url}")
        print(f"  - Forked to: {fork_url}")
        print(f"  - Cloned to: {target_path}")
        print(f"\nYou can now use Endee as a local dependency in your project.")

        logger.info("Setup completed successfully")
        return 0

    except ValueError as e:
        # Validation errors 
        logger.error(f"Validation error: {e}")
        print(f"❌ Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        # Unexpected errors (network issues, git failures, etc.)
        logger.error(f"Setup failed: {e}", exc_info=True)
        print(f"❌ Setup failed: {e}", file=sys.stderr)
        print("\nTroubleshooting tips:")
        print(
            "  - Ensure your GitHub token has the required permissions (repo, public_repo)"
        )
        print("  - Check your internet connection")
        print("  - Verify git is installed and accessible in PATH")
        return 1


def handle_ingest(args, logger):
    """Handle the ingest command to add documents to the system.

    Args:
        args: Parsed command-line arguments
        logger: Logger instance

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    try:
        # Load configuration
        config_path = getattr(args, "config", "config/config.yaml")
        logger.info(f"Loading configuration from: {config_path}")
        config_manager = ConfigurationManager(config_path)

        # Initialize components
        logger.info("Initializing embedding generator")
        embedding_generator = EmbeddingGenerator(
            model_name=config_manager.embedding_model
        )

        logger.info("Initializing document store")
        document_store = create_document_store(config_manager, embedding_generator)

        # Determine input source
        documents_to_ingest = []

        if args.file:
            # Single file ingestion
            file_path = Path(args.file)
            if not file_path.exists():
                logger.error(f"File not found: {args.file}")
                print(f"❌ Error: File not found: {args.file}", file=sys.stderr)
                return 1

            # Check file format
            if args.format not in ["txt", "md", "json"]:
                logger.error(f"Unsupported format: {args.format}")
                print(
                    f"❌ Error: Unsupported format '.{args.format}'. Supported formats: .txt, .md, .json",
                    file=sys.stderr,
                )
                return 1

            logger.info(f"Reading file: {args.file}")
            print(f"📄 Reading file: {args.file}")

            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()

            documents_to_ingest.append(
                {
                    "text": text,
                    "metadata": {
                        "source": str(file_path),
                        "filename": file_path.name,
                        "format": args.format,
                    },
                }
            )

        elif args.directory:
            # Directory ingestion
            dir_path = Path(args.directory)
            if not dir_path.exists() or not dir_path.is_dir():
                logger.error(f"Directory not found: {args.directory}")
                print(
                    f"❌ Error: Directory not found: {args.directory}", file=sys.stderr
                )
                return 1

            logger.info(f"Scanning directory: {args.directory}")
            print(f"📁 Scanning directory: {args.directory}")

            # Find all files with matching format
            pattern = f"*.{args.format}"
            files = list(dir_path.glob(pattern))

            if not files:
                logger.warning(f"No {args.format} files found in directory")
                print(f"⚠ No .{args.format} files found in directory")
                return 0

            print(f"Found {len(files)} files to ingest")

            for file_path in files:
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        text = f.read()

                    documents_to_ingest.append(
                        {
                            "text": text,
                            "metadata": {
                                "source": str(file_path),
                                "filename": file_path.name,
                                "format": args.format,
                            },
                        }
                    )
                except Exception as e:
                    logger.warning(f"Failed to read file {file_path}: {e}")
                    print(f"⚠ Skipping {file_path.name}: {e}")

        # Ingest documents
        if not documents_to_ingest:
            print("No documents to ingest")
            return 0

        print(f"\n🔄 Ingesting {len(documents_to_ingest)} document(s)...")

        # Generate embeddings and store documents
        for i, doc_data in enumerate(documents_to_ingest, 1):
            try:
                logger.info(
                    f"Processing document {i}/{len(documents_to_ingest)}: {doc_data['metadata']['filename']}"
                )
                print(
                    f"  [{i}/{len(documents_to_ingest)}] Processing {doc_data['metadata']['filename']}...",
                    end=" ",
                )

                # Generate embedding
                embedding = embedding_generator.generate_embedding(doc_data["text"])

                # Store document
                doc_id = document_store.add_document(
                    doc_id=None,  # Auto-generate ID
                    text=doc_data["text"],
                    embedding=embedding,
                    metadata=doc_data["metadata"],
                )

                print(f"✓ (ID: {doc_id[:8]}...)")

            except Exception as e:
                logger.error(f"Failed to ingest document: {e}")
                print(f"❌ Failed")
                print(f"    Error: {e}")

        # Persist the index
        logger.info("Persisting document index")
        print("\n💾 Saving index to disk...")
        document_store.persist()

        print(f"\n✅ Successfully ingested {len(documents_to_ingest)} document(s)")
        print(f"Total documents in index: {document_store.get_document_count()}")

        logger.info(f"Ingestion completed: {len(documents_to_ingest)} documents")
        return 0

    except Exception as e:
        logger.error(f"Ingestion failed: {e}", exc_info=True)
        print(f"❌ Ingestion failed: {e}", file=sys.stderr)
        return 1


def handle_search(args, logger):
    """Handle the search command to query documents.

    Args:
        args: Parsed command-line arguments
        logger: Logger instance

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    try:
        # Validate query
        if not args.query or not args.query.strip():
            logger.error("Empty query provided")
            print(
                "❌ Error: Query cannot be empty. Please provide a search query.",
                file=sys.stderr,
            )
            return 1

        # Validate K parameter
        if args.k < 1 or args.k > 100:
            logger.error(f"Invalid K value: {args.k}")
            print(
                f"❌ Error: K must be between 1 and 100 (got {args.k})", file=sys.stderr
            )
            return 1

        # Load configuration
        logger.info(f"Loading configuration from: {args.config}")
        config_manager = ConfigurationManager(args.config)

        # Initialize components
        logger.info("Initializing embedding generator")
        embedding_generator = EmbeddingGenerator(
            model_name=config_manager.embedding_model
        )

        logger.info("Initializing document store")
        document_store = create_document_store(config_manager, embedding_generator)

        # Load existing index
        logger.info("Loading document index")
        if not document_store.load():
            logger.warning("No existing index found")
            print(
                "⚠ No documents in index. Please ingest documents first using 'ingest' command."
            )
            return 0

        doc_count = document_store.get_document_count()
        if doc_count == 0:
            print(
                "⚠ No documents in index. Please ingest documents first using 'ingest' command."
            )
            return 0

        # Initialize query processor
        logger.info("Initializing query processor")
        query_processor = QueryProcessor(
            embedding_generator=embedding_generator,
            document_store=document_store,
            k=args.k,
        )

        # Process query
        logger.info(f"Processing query: {args.query}")
        print(f'🔍 Searching for: "{args.query}"')
        print(f"📊 Index contains {doc_count} document(s)")
        print(f"🎯 Returning top {min(args.k, doc_count)} result(s)\n")

        import time

        start_time = time.time()
        results = query_processor.process_query(args.query)
        elapsed_time = (time.time() - start_time) * 1000  # Convert to milliseconds

        # Display results
        if not results:
            print("No results found.")
            return 0

        print(f"Found {len(results)} result(s) in {elapsed_time:.2f}ms:\n")
        print("=" * 80)

        for i, result in enumerate(results, 1):
            print(f"\n[{i}] Similarity: {result.similarity_score:.4f}")
            print(f"    Document ID: {result.doc_id}")

            # Display metadata
            if result.metadata:
                if "filename" in result.metadata:
                    print(f"    Source: {result.metadata['filename']}")
                if "source" in result.metadata:
                    print(f"    Path: {result.metadata['source']}")

            # Display text preview (first 200 characters)
            text_preview = result.text[:200]
            if len(result.text) > 200:
                text_preview += "..."
            print(f"    Preview: {text_preview}")
            print("-" * 80)

        logger.info(f"Search completed: {len(results)} results in {elapsed_time:.2f}ms")
        return 0

    except Exception as e:
        logger.error(f"Search failed: {e}", exc_info=True)
        print(f"❌ Search failed: {e}", file=sys.stderr)
        return 1


def handle_demo(args, logger):
    """Handle the demo command to run demonstration workflows.

    Args:
        args: Parsed command-line arguments
        logger: Logger instance

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    try:
        if args.load_samples:
            # Load sample dataset
            logger.info("Loading sample dataset")
            print("📦 Loading sample dataset...")

            samples_dir = Path("data/samples")
            if not samples_dir.exists():
                logger.error("Sample dataset not found")
                print(
                    f"❌ Error: Sample dataset not found at {samples_dir}",
                    file=sys.stderr,
                )
                print("Please ensure the sample dataset is available in data/samples/")
                return 1

            # Load configuration
            config_path = "config/config.yaml"
            logger.info(f"Loading configuration from: {config_path}")
            config_manager = ConfigurationManager(config_path)

            # Initialize components
            logger.info("Initializing components")
            embedding_generator = EmbeddingGenerator(
                model_name=config_manager.embedding_model
            )

            document_store = create_document_store(config_manager, embedding_generator)

            # Find all sample files
            sample_files = list(samples_dir.glob("*.txt"))
            if not sample_files:
                logger.error("No sample files found")
                print(
                    f"❌ Error: No .txt files found in {samples_dir}", file=sys.stderr
                )
                return 1

            print(f"Found {len(sample_files)} sample document(s)")
            print(f"\n🔄 Ingesting samples...")

            # Ingest all samples
            for i, file_path in enumerate(sample_files, 1):
                try:
                    print(f"  [{i}/{len(sample_files)}] {file_path.name}...", end=" ")

                    with open(file_path, "r", encoding="utf-8") as f:
                        text = f.read()

                    embedding = embedding_generator.generate_embedding(text)

                    doc_id = document_store.add_document(
                        doc_id=None,
                        text=text,
                        embedding=embedding,
                        metadata={
                            "source": str(file_path),
                            "filename": file_path.name,
                            "format": "txt",
                            "sample": True,
                        },
                    )

                    print(f"✓")

                except Exception as e:
                    logger.error(f"Failed to ingest {file_path.name}: {e}")
                    print(f"❌ Error: {e}")

            # Persist index
            print("\n💾 Saving index...")
            document_store.persist()

            print(f"\n✅ Sample dataset loaded successfully!")
            print(f"Total documents in index: {document_store.get_document_count()}")
            print(
                f'\nYou can now run queries using: python main.py search "your query" --k 10'
            )

            logger.info(f"Sample dataset loaded: {len(sample_files)} documents")
            return 0

        elif args.run:
            # Run complete demo workflow
            logger.info("Running complete demo workflow")
            print("🎬 Running complete demo workflow...\n")

            # Load configuration
            config_path = "config/config.yaml"
            config_manager = ConfigurationManager(config_path)

            # Initialize components
            print("1️⃣ Initializing components...")
            embedding_generator = EmbeddingGenerator(
                model_name=config_manager.embedding_model
            )

            document_store = create_document_store(config_manager, embedding_generator)

            # Load index
            print("2️⃣ Loading document index...")
            if not document_store.load():
                print(
                    "❌ No index found. Please load samples first using: python main.py demo --load-samples"
                )
                return 1

            doc_count = document_store.get_document_count()
            if doc_count == 0:
                print(
                    "❌ No documents in index. Please load samples first using: python main.py demo --load-samples"
                )
                return 1

            print(f"   ✓ Loaded {doc_count} document(s)")

            # Initialize query processor
            query_processor = QueryProcessor(
                embedding_generator=embedding_generator,
                document_store=document_store,
                k=5,
            )

            # Run example queries
            print("\n3️⃣ Running example queries...\n")

            example_queries = [
                "machine learning algorithms",
                "natural language processing",
                "computer vision techniques",
                "data science and analytics",
                "artificial intelligence applications",
            ]

            for i, query in enumerate(example_queries, 1):
                print(f"\n{'='*80}")
                print(f'Query {i}: "{query}"')
                print("=" * 80)

                import time

                start_time = time.time()
                results = query_processor.process_query(query)
                elapsed_time = (time.time() - start_time) * 1000

                print(f"Found {len(results)} result(s) in {elapsed_time:.2f}ms\n")

                for j, result in enumerate(results[:3], 1):  # Show top 3
                    print(f"  [{j}] Score: {result.similarity_score:.4f}")
                    if result.metadata and "filename" in result.metadata:
                        print(f"      Source: {result.metadata['filename']}")
                    text_preview = result.text[:150]
                    if len(result.text) > 150:
                        text_preview += "..."
                    print(f"      Preview: {text_preview}\n")

            print("\n" + "=" * 80)
            print("✅ Demo workflow completed successfully!")
            print("=" * 80)

            logger.info("Demo workflow completed")
            return 0

    except Exception as e:
        logger.error(f"Demo failed: {e}", exc_info=True)
        print(f"❌ Demo failed: {e}", file=sys.stderr)
        return 1


def main():
    """Main entry point for the application."""
    parser = argparse.ArgumentParser(
        description="Endee AI Semantic Search System - Search documents using semantic similarity",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Set up repository
  python main.py setup --github-token YOUR_TOKEN

  # Ingest documents
  python main.py ingest --file document.txt
  python main.py ingest --directory ./documents

  # Search
  python main.py search "machine learning algorithms" --k 10

  # Run demo
  python main.py demo --load-samples
  python main.py demo --run
        """,
    )

    # Add subcommands
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Setup command
    setup_parser = subparsers.add_parser(
        "setup",
        help="Set up Endee repository (fork, star, and clone)",
        description="Fork, star, and clone the Endee repository to your local environment",
    )
    setup_parser.add_argument(
        "--github-token",
        required=True,
        help="GitHub personal access token with repo permissions",
    )

    # Ingest command
    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Ingest documents into the search index",
        description="Add documents from a file or directory to the semantic search index",
    )
    ingest_group = ingest_parser.add_mutually_exclusive_group(required=True)
    ingest_group.add_argument("--file", help="Path to a single document file to ingest")
    ingest_group.add_argument(
        "--directory", help="Path to directory containing documents to ingest"
    )
    ingest_parser.add_argument(
        "--format",
        default="txt",
        choices=["txt", "md", "json"],
        help="Document format (default: txt). Supported: txt, md, json",
    )
    ingest_parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to configuration file (default: config/config.yaml)",
    )

    # Search command
    search_parser = subparsers.add_parser(
        "search",
        help="Search for documents using semantic similarity",
        description="Search the document index using natural language queries",
    )
    search_parser.add_argument("query", help="Natural language search query")
    search_parser.add_argument(
        "--k",
        type=int,
        default=10,
        metavar="N",
        help="Number of results to return (1-100, default: 10)",
    )
    search_parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to configuration file (default: config/config.yaml)",
    )

    # Demo command
    demo_parser = subparsers.add_parser(
        "demo",
        help="Run demonstration workflows",
        description="Load sample data or run a complete demonstration of the system",
    )
    demo_group = demo_parser.add_mutually_exclusive_group(required=True)
    demo_group.add_argument(
        "--load-samples", action="store_true", help="Load sample dataset into the index"
    )
    demo_group.add_argument(
        "--run",
        action="store_true",
        help="Run complete demo workflow with example queries",
    )

    # Parse arguments
    args = parser.parse_args()

    # Show help if no command specified
    if not args.command:
        parser.print_help()
        return 0

    # Set up logging
    setup_logging(log_level="INFO", log_file="./logs/system.log")
    logger = get_logger("Main")

    logger.info(f"Starting Endee AI Semantic Search System - Command: {args.command}")

    # Execute command
    try:
        if args.command == "setup":
            return handle_setup(args, logger)

        elif args.command == "ingest":
            return handle_ingest(args, logger)

        elif args.command == "search":
            return handle_search(args, logger)

        elif args.command == "demo":
            return handle_demo(args, logger)

    except Exception as e:
        logger.error(f"Error executing command: {e}", exc_info=True)
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
