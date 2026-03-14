"""
Document Store for managing document storage and retrieval using Endee.

This module provides the DocumentStore class which handles:
- Document insertion (single and batch)
- Document retrieval by ID
- Similarity search using Endee
- Document counting
- Unique ID generation
- Index persistence and loading
"""

import logging
import os
import pickle
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .endee_client import EndeeClient
from .models import Document, SearchResult

logger = logging.getLogger(__name__)


class DocumentStore:
    """
    Manages document storage and retrieval using Endee vector database.

    This class provides CRUD operations for documents, including:
    - Adding documents with embeddings and metadata
    - Batch insertion for efficient bulk operations
    - Retrieving documents by ID
    - Similarity search using vector embeddings
    - Document counting

    Attributes:
        client: EndeeClient instance for vector operations
        index_name: Name of the Endee index
        embedding_dim: Dimensionality of embeddings
    """

    def __init__(
        self,
        client: EndeeClient,
        index_name: str = "semantic_search",
        embedding_dim: int = 384,
        persistence_path: Optional[str] = None,
    ):
        """
        Initialize DocumentStore with Endee connection.

        Args:
            client: EndeeClient instance for vector operations
            index_name: Name of the Endee index (default: "semantic_search")
            embedding_dim: Dimensionality of embeddings (default: 384)
            persistence_path: Path to save/load index (default: data/index_{index_name}.pkl)

        Raises:
            EndeeConnectionError: If connection to Endee fails
        """
        self.client = client
        self.index_name = index_name
        self.embedding_dim = embedding_dim

        # Set up persistence path
        if persistence_path is None:
            self.persistence_path = f"data/index_{index_name}.pkl"
        else:
            self.persistence_path = persistence_path

        # Store documents in memory for retrieval by ID
        # Maps doc_id -> Document
        self._documents: Dict[str, Document] = {}

        # Create index if it doesn't exist
        self._ensure_index_exists()

        logger.info(
            f"Initialized DocumentStore with index '{index_name}', "
            f"dimension={embedding_dim}, persistence_path='{self.persistence_path}'"
        )

    def _ensure_index_exists(self):
        """
        Ensure the Endee index exists, creating it if necessary.
        
        This method checks if the index exists and creates it if not.
        It's called automatically during initialization.
        """
        try:
            # Try to get index info to see if it exists
            info = self.client.get_index_info(self.index_name)
            logger.info(f"Index '{self.index_name}' already exists: {info}")
        except Exception as e:
            # Index doesn't exist or error occurred, try to create it
            logger.info(f"Index '{self.index_name}' not found (error: {e}), attempting to create it...")
            try:
                result = self.client.create_index(
                    name=self.index_name,
                    dimension=self.embedding_dim,
                    space_type="cosine",  # Cosine similarity for semantic search
                    m=16,  # HNSW M parameter
                    ef_construction=200,  # HNSW ef_construction parameter
                    precision="FLOAT32"
                )
                logger.info(f"Successfully created index '{self.index_name}': {result}")
            except Exception as create_error:
                logger.error(f"Failed to create index '{self.index_name}': {str(create_error)}", exc_info=True)
                # Don't raise - allow initialization to continue
                # The error will surface when trying to add documents

    def _generate_unique_id(self) -> str:
        """
        Generate a unique document ID using UUID.

        Returns:
            Unique document ID as hex string
        """
        return uuid.uuid4().hex

    def add_document(
        self,
        text: str,
        embedding: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
        doc_id: Optional[str] = None,
    ) -> str:
        """
        Store a document with its embedding and metadata.

        Args:
            text: Original document text
            embedding: Vector embedding (numpy array)
            metadata: Optional metadata dictionary
            doc_id: Optional document ID (generated if not provided)

        Returns:
            Document ID

        Raises:
            EndeeConnectionError: If Endee operation fails
            ValueError: If embedding dimension doesn't match
        """
        # Validate embedding dimension
        if embedding.shape[0] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension {embedding.shape[0]} doesn't match "
                f"expected dimension {self.embedding_dim}"
            )

        # Generate ID if not provided
        if doc_id is None:
            doc_id = self._generate_unique_id()

        # Create Document object
        doc = Document(
            doc_id=doc_id, text=text, embedding=embedding, metadata=metadata or {}
        )

        # Store in memory
        self._documents[doc_id] = doc

        # Prepare vector for Endee
        vector_data = {
            "id": doc_id,
            "vector": embedding,
            "meta": {
                "text": text,
                "metadata": metadata or {},
                "timestamp": doc.timestamp.isoformat(),
            },
        }

        # Insert into Endee
        try:
            self.client.upsert_vectors(self.index_name, [vector_data])
            logger.debug(f"Added document {doc_id} to index '{self.index_name}'")
            return doc_id
        except Exception as e:
            # Remove from memory if Endee insertion fails
            del self._documents[doc_id]
            logger.error(f"Failed to add document {doc_id}: {str(e)}")
            raise

    def add_documents_batch(self, documents: List[Dict[str, Any]]) -> List[str]:
        """
        Store multiple documents efficiently in a batch operation.

        Args:
            documents: List of document dictionaries, each containing:
                - text: Document text (required)
                - embedding: Vector embedding (required)
                - metadata: Optional metadata dictionary
                - doc_id: Optional document ID

        Returns:
            List of document IDs in the same order as input

        Raises:
            EndeeConnectionError: If Endee operation fails
            ValueError: If any embedding dimension doesn't match
        """
        doc_ids = []
        doc_objects = []
        vectors_data = []

        # Prepare all documents
        for doc_dict in documents:
            text = doc_dict["text"]
            embedding = doc_dict["embedding"]
            metadata = doc_dict.get("metadata", {})
            doc_id = doc_dict.get("doc_id")

            # Validate embedding dimension
            if embedding.shape[0] != self.embedding_dim:
                raise ValueError(
                    f"Embedding dimension {embedding.shape[0]} doesn't match "
                    f"expected dimension {self.embedding_dim}"
                )

            # Generate ID if not provided
            if doc_id is None:
                doc_id = self._generate_unique_id()

            # Create Document object
            doc = Document(
                doc_id=doc_id, text=text, embedding=embedding, metadata=metadata
            )

            doc_ids.append(doc_id)
            doc_objects.append(doc)

            # Prepare vector for Endee
            vectors_data.append(
                {
                    "id": doc_id,
                    "vector": embedding,
                    "meta": {
                        "text": text,
                        "metadata": metadata,
                        "timestamp": doc.timestamp.isoformat(),
                    },
                }
            )

        # Insert all vectors into Endee
        try:
            self.client.upsert_vectors(self.index_name, vectors_data)

            # Store all in memory only after successful Endee insertion
            for doc in doc_objects:
                self._documents[doc.doc_id] = doc

            logger.info(f"Added {len(doc_ids)} documents to index '{self.index_name}'")
            return doc_ids

        except Exception as e:
            logger.error(f"Failed to add batch of {len(documents)} documents: {str(e)}")
            raise

    def get_document(self, doc_id: str) -> Optional[Document]:
        """
        Retrieve a document by its ID.

        Args:
            doc_id: Document identifier

        Returns:
            Document object if found, None otherwise
        """
        doc = self._documents.get(doc_id)
        if doc:
            logger.debug(f"Retrieved document {doc_id}")
        else:
            logger.debug(f"Document {doc_id} not found")
        return doc

    def search_similar(
        self, query_embedding: np.ndarray, k: int = 10
    ) -> List[SearchResult]:
        """
        Find k most similar documents to the query embedding.

        Args:
            query_embedding: Query vector embedding
            k: Number of results to return (default: 10)

        Returns:
            List of SearchResult objects, sorted by similarity (highest first)

        Raises:
            EndeeConnectionError: If Endee query fails
            ValueError: If query embedding dimension doesn't match
        """
        # Validate embedding dimension
        if query_embedding.shape[0] != self.embedding_dim:
            raise ValueError(
                f"Query embedding dimension {query_embedding.shape[0]} doesn't match "
                f"expected dimension {self.embedding_dim}"
            )

        # Query Endee for similar vectors
        try:
            results = self.client.query(
                index_name=self.index_name, vector=query_embedding, top_k=k
            )

            # Convert to SearchResult objects
            search_results = []
            for rank, result in enumerate(results, start=1):
                doc_id = result["id"]
                # Endee SDK returns 'similarity' not 'score'
                similarity_score = result.get("similarity", result.get("score", 0.0))

                # Get document from memory
                doc = self._documents.get(doc_id)
                if doc:
                    search_results.append(
                        SearchResult(
                            doc_id=doc_id,
                            text=doc.text,
                            similarity_score=similarity_score,
                            metadata=doc.metadata,
                            rank=rank,
                        )
                    )
                else:
                    # Fallback to metadata from Endee if not in memory
                    meta = result.get("meta", {})
                    search_results.append(
                        SearchResult(
                            doc_id=doc_id,
                            text=meta.get("text", ""),
                            similarity_score=similarity_score,
                            metadata=meta.get("metadata", {}),
                            rank=rank,
                        )
                    )

            logger.debug(f"Search returned {len(search_results)} results for k={k}")
            return search_results

        except Exception as e:
            logger.error(f"Search failed: {str(e)}")
            raise

    def get_document_count(self) -> int:
        """
        Return the total number of documents in the store.

        Returns:
            Number of documents
        """
        count = len(self._documents)
        logger.debug(f"Document count: {count}")
        return count

    def persist(self, backup_existing: bool = True) -> bool:
        """
        Persist the index to disk for persistence across sessions.

        This method saves the document store state (documents and metadata) to disk
        using pickle serialization. The Endee vector index is persisted separately
        by the Endee client. Uses atomic write operations to prevent corruption.

        The persistence process:
        1. Create parent directory if needed
        2. Backup existing file (if requested)
        3. Write to temporary file
        4. Atomically move temporary file to final location

        Args:
            backup_existing: If True, backup existing index file before overwriting

        Returns:
            True if persistence succeeded, False otherwise

        Raises:
            OSError: If disk write fails (e.g., insufficient space)
        """
        try:
            # Create directory if it doesn't exist
            persistence_dir = Path(self.persistence_path).parent
            persistence_dir.mkdir(parents=True, exist_ok=True)

            # Backup existing file if requested and file exists
            if backup_existing and os.path.exists(self.persistence_path):
                backup_path = f"{self.persistence_path}.backup"
                shutil.copy2(self.persistence_path, backup_path)
                logger.debug(f"Backed up existing index to {backup_path}")

            # Prepare data for serialization
            # Include version for future compatibility checks
            persist_data = {
                "version": "1.0",
                "index_name": self.index_name,
                "embedding_dim": self.embedding_dim,
                "document_count": len(self._documents),
                "documents": {
                    doc_id: doc.to_dict() for doc_id, doc in self._documents.items()
                },
            }

            # Write to temporary file first (atomic write pattern)
            # This prevents corruption if write is interrupted
            temp_path = f"{self.persistence_path}.tmp"
            with open(temp_path, "wb") as f:
                pickle.dump(persist_data, f, protocol=pickle.HIGHEST_PROTOCOL)

            # Move temporary file to final location (atomic on most systems)
            # This ensures the index file is never in a partially written state
            shutil.move(temp_path, self.persistence_path)

            logger.info(
                f"Persisted index with {len(self._documents)} documents "
                f"to {self.persistence_path}"
            )
            return True

        except OSError as e:
            logger.error(
                f"Failed to persist index to {self.persistence_path}: {str(e)}",
                extra={"error_type": "OSError", "path": self.persistence_path},
            )
            # Continue in memory-only mode if persistence fails
            logger.warning("Continuing in memory-only mode")
            return False
        except Exception as e:
            logger.error(
                f"Unexpected error during persistence: {str(e)}",
                extra={"error_type": type(e).__name__},
            )
            return False

    def load(self) -> bool:
        """
        Load index from disk to restore state from previous session.

        This method attempts to load a previously persisted index. If the index
        file is corrupted or cannot be loaded, it logs an error, backs up the
        corrupted file, and initializes a new empty index.

        The loading process:
        1. Check if persistence file exists
        2. Load and validate data structure
        3. Validate version compatibility
        4. Validate embedding dimension matches
        5. Restore documents to memory
        6. Re-insert vectors into Endee (incremental update support)

        Returns:
            True if load succeeded, False if no index found or load failed
        """
        if not os.path.exists(self.persistence_path):
            logger.info(
                f"No existing index found at {self.persistence_path}, "
                "starting with empty index"
            )
            return False

        try:
            # Load persisted data from pickle file
            with open(self.persistence_path, "rb") as f:
                persist_data = pickle.load(f)

            # Validate loaded data structure
            if not isinstance(persist_data, dict):
                raise ValueError("Invalid index format: expected dictionary")

            if "documents" not in persist_data:
                raise ValueError("Invalid index format: missing 'documents' key")

            # Validate version compatibility (for future use)
            version = persist_data.get("version", "unknown")
            logger.debug(f"Loading index version {version}")

            # Validate embedding dimension matches current configuration
            # Mismatched dimensions would cause errors in vector operations
            loaded_dim = persist_data.get("embedding_dim")
            if loaded_dim != self.embedding_dim:
                raise ValueError(
                    f"Embedding dimension mismatch: loaded={loaded_dim}, "
                    f"expected={self.embedding_dim}"
                )

            # Restore documents to memory
            documents_data = persist_data["documents"]
            self._documents.clear()

            for doc_id, doc_dict in documents_data.items():
                try:
                    # Deserialize each document from dictionary
                    doc = Document.from_dict(doc_dict)
                    self._documents[doc_id] = doc
                except Exception as e:
                    # Skip corrupted individual documents but continue loading
                    logger.warning(
                        f"Failed to restore document {doc_id}: {str(e)}, skipping"
                    )
                    continue

            # Restore vectors to Endee
            # Note: In a real implementation, Endee would have its own persistence
            # For now, we re-insert all vectors (supports incremental updates)
            vectors_data = []
            for doc_id, doc in self._documents.items():
                vectors_data.append(
                    {
                        "id": doc_id,
                        "vector": doc.embedding,
                        "meta": {
                            "text": doc.text,
                            "metadata": doc.metadata,
                            "timestamp": doc.timestamp.isoformat(),
                        },
                    }
                )

            # Re-insert vectors into Endee if we have any
            if vectors_data:
                try:
                    self.client.upsert_vectors(self.index_name, vectors_data)
                    logger.debug(f"Restored {len(vectors_data)} vectors to Endee")
                except Exception as e:
                    logger.error(f"Failed to restore vectors to Endee: {str(e)}")
                    # Continue with documents in memory even if Endee restore fails

            logger.info(
                f"Loaded index with {len(self._documents)} documents "
                f"from {self.persistence_path}"
            )
            return True

        except (pickle.UnpicklingError, EOFError, ValueError) as e:
            # Index file is corrupted - handle gracefully
            logger.error(
                f"Corrupted index file detected at {self.persistence_path}: {str(e)}",
                extra={"error_type": type(e).__name__, "path": self.persistence_path},
            )

            # Backup corrupted file for potential recovery
            corrupted_backup = f"{self.persistence_path}.corrupted"
            try:
                shutil.copy2(self.persistence_path, corrupted_backup)
                logger.info(f"Backed up corrupted index to {corrupted_backup}")
            except Exception as backup_error:
                logger.warning(f"Failed to backup corrupted index: {backup_error}")

            # Initialize new empty index after corruption
            self._documents.clear()
            logger.info("Initialized new empty index after corruption detection")
            return False

        except Exception as e:
            logger.error(
                f"Unexpected error loading index: {str(e)}",
                extra={"error_type": type(e).__name__},
            )
            return False
