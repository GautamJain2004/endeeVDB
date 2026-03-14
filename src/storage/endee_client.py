"""
Endee Vector Database Client

This module provides a Python wrapper for interacting with the Endee vector database
using the official Endee Python SDK. It handles connection management and provides
a consistent interface for vector operations.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
from endee import Endee, Precision

logger = logging.getLogger(__name__)


class EndeeConnectionError(Exception):
    """Raised when connection to Endee server fails."""

    pass


class EndeeClient:
    """
    Client for interacting with Endee vector database using the official SDK.

    This client provides methods to create indexes, insert vectors, and perform
    similarity searches using the Endee Python SDK.

    Attributes:
        base_url: Base URL of the Endee server (e.g., "http://localhost:8080")
        auth_token: Optional authentication token for secured Endee instances
        timeout: Request timeout in seconds (default: 30)
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        auth_token: Optional[str] = None,
        max_retries: int = 3,
        timeout: int = 30,
    ):
        """
        Initialize Endee client with connection parameters.

        Args:
            base_url: Base URL of the Endee server
            auth_token: Optional authentication token
            max_retries: Maximum number of retry attempts (kept for compatibility, not used by SDK)
            timeout: Request timeout in seconds (kept for compatibility, not used by SDK)
        """
        self.base_url = base_url
        self.auth_token = auth_token
        self.timeout = timeout

        # Initialize Endee SDK client
        try:
            if auth_token:
                self._client = Endee(auth_token)
            else:
                self._client = Endee()

            # Set custom base URL if not default
            if base_url != "http://localhost:8080":
                # SDK expects API endpoint path
                api_url = f"{base_url.rstrip('/')}/api/v1"
                self._client.set_base_url(api_url)

            logger.info(f"Initialized Endee client with base_url={base_url}")

        except Exception as e:
            error_msg = f"Failed to initialize Endee client: {str(e)}"
            logger.error(error_msg)
            raise EndeeConnectionError(error_msg)

    def health_check(self) -> bool:
        """
        Check if Endee server is healthy and reachable.

        Returns:
            True if server is healthy, False otherwise
        """
        try:
            # Try to list indexes as a health check
            self._client.list_indexes()
            return True
        except Exception as e:
            logger.error(f"Health check failed: {str(e)}")
            return False

    def create_index(
        self,
        name: str,
        dimension: int,
        space_type: str = "cosine",
        m: int = 16,
        ef_construction: int = 200,
        precision: str = "FLOAT32",
    ) -> Dict[str, Any]:
        """
        Create a new HNSW index in Endee.

        Args:
            name: Index name (unique identifier)
            dimension: Vector dimensionality (e.g., 384 for all-MiniLM-L6-v2)
            space_type: Distance metric - "cosine", "l2", or "ip" (inner product)
            m: HNSW M parameter - number of connections per layer (default: 16)
            ef_construction: HNSW ef_construction - size of dynamic candidate list
                           during construction (default: 200)
            precision: Quantization precision - "BINARY", "INT8", "INT16",
                      "FLOAT16", or "FLOAT32" (default: "FLOAT32")

        Returns:
            Response data from Endee server

        Raises:
            EndeeConnectionError: If connection fails
            Exception: If index creation fails
        """
        logger.info(
            f"Creating index '{name}' with dimension={dimension}, "
            f"space_type={space_type}, M={m}, ef_construction={ef_construction}"
        )

        try:
            # Map precision string to SDK Precision enum
            precision_map = {
                "BINARY2": Precision.BINARY2,
                "INT8": Precision.INT8,
                "INT16": Precision.INT16,
                "FLOAT16": Precision.FLOAT16,
                "FLOAT32": Precision.FLOAT32,
            }
            precision_enum = precision_map.get(precision.upper(), Precision.FLOAT32)

            # Create index using SDK
            self._client.create_index(
                name=name,
                dimension=dimension,
                space_type=space_type,
                M=m,
                ef_con=ef_construction,
                precision=precision_enum,
            )

            logger.info(f"Index '{name}' created successfully")
            return {"status": "success", "name": name}

        except Exception as e:
            error_msg = f"Failed to create index '{name}': {str(e)}"
            logger.error(error_msg)
            raise

    def list_indexes(self) -> List[Dict[str, Any]]:
        """
        List all indexes in the Endee database.

        Returns:
            List of index information dictionaries
        """
        try:
            indexes = self._client.list_indexes()
            return indexes if indexes else []
        except Exception as e:
            logger.error(f"Failed to list indexes: {str(e)}")
            raise

    def get_index_info(self, name: str) -> Dict[str, Any]:
        """
        Get information about a specific index.

        Args:
            name: Index name

        Returns:
            Index information dictionary
        """
        try:
            # Get the index object
            index = self._client.get_index(name=name)
            # Return basic info
            return {
                "name": name,
                "status": "exists",
            }
        except Exception as e:
            logger.error(f"Failed to get index info for '{name}': {str(e)}")
            raise

    def delete_index(self, name: str) -> Dict[str, Any]:
        """
        Delete an index from Endee.

        Args:
            name: Index name to delete

        Returns:
            Response data from Endee server
        """
        logger.info(f"Deleting index '{name}'")
        try:
            self._client.delete_index(name=name)
            return {"status": "success", "name": name}
        except Exception as e:
            logger.error(f"Failed to delete index '{name}': {str(e)}")
            raise

    def upsert_vectors(
        self, index_name: str, vectors: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Insert or update vectors in an index.

        This method performs an "upsert" operation - if a vector with the given
        ID already exists, it will be updated; otherwise, a new vector is inserted.

        Args:
            index_name: Name of the index to insert into
            vectors: List of vector dictionaries, each containing:
                - id: Unique identifier (string)
                - vector: List or numpy array of floats
                - meta: Optional metadata dictionary

        Returns:
            Response data from Endee server

        Example:
            >>> client.upsert_vectors("my_index", [
            ...     {
            ...         "id": "doc1",
            ...         "vector": [0.1, 0.2, 0.3, ...],
            ...         "meta": {"title": "Document 1"}
            ...     }
            ... ])
        """
        try:
            # Get the index object
            index = self._client.get_index(name=index_name)

            # Convert numpy arrays to lists if needed
            processed_vectors = []
            for vec in vectors:
                vec_copy = vec.copy()
                if isinstance(vec_copy.get("vector"), np.ndarray):
                    vec_copy["vector"] = vec_copy["vector"].tolist()
                processed_vectors.append(vec_copy)

            # Upsert using SDK
            index.upsert(processed_vectors)

            logger.debug(f"Upserted {len(vectors)} vectors to index '{index_name}'")
            return {"status": "success", "count": len(vectors)}

        except Exception as e:
            logger.error(f"Failed to upsert vectors to '{index_name}': {str(e)}")
            raise

    def query(
        self,
        index_name: str,
        vector: np.ndarray,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Query an index for similar vectors.

        Args:
            index_name: Name of the index to query
            vector: Query vector (numpy array or list)
            top_k: Number of results to return (default: 10)
            filters: Optional metadata filters (not yet supported by SDK)

        Returns:
            List of search results, each containing:
                - id: Document ID
                - score: Similarity score
                - meta: Document metadata

        Example:
            >>> results = client.query(
            ...     "my_index",
            ...     query_vector,
            ...     top_k=5
            ... )
        """
        try:
            # Get the index object
            index = self._client.get_index(name=index_name)

            # Convert numpy array to list if needed
            if isinstance(vector, np.ndarray):
                vector = vector.tolist()

            # Query using SDK
            results = index.query(vector=vector, top_k=top_k)

            logger.debug(f"Queried index '{index_name}' with top_k={top_k}")
            return results if results else []

        except Exception as e:
            logger.error(f"Failed to query index '{index_name}': {str(e)}")
            raise

    def get_vector(self, index_name: str, vector_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a specific vector by ID.

        Args:
            index_name: Name of the index
            vector_id: ID of the vector to retrieve

        Returns:
            Vector data dictionary or None if not found
        """
        try:
            # Get the index object
            index = self._client.get_index(name=index_name)

            # SDK doesn't have a direct get_vector method
            # This is a limitation - return None for now
            logger.warning(
                f"get_vector not supported by SDK, returning None for {vector_id}"
            )
            return None

        except Exception as e:
            logger.error(
                f"Failed to get vector '{vector_id}' from '{index_name}': {str(e)}"
            )
            return None

    def delete_vectors(self, index_name: str, vector_ids: List[str]) -> Dict[str, Any]:
        """
        Delete vectors from an index.

        Args:
            index_name: Name of the index
            vector_ids: List of vector IDs to delete

        Returns:
            Response data from Endee server
        """
        try:
            # Get the index object
            index = self._client.get_index(name=index_name)

            # Delete using SDK
            index.delete(vector_ids)

            logger.debug(f"Deleted {len(vector_ids)} vectors from index '{index_name}'")
            return {"status": "success", "count": len(vector_ids)}

        except Exception as e:
            logger.error(
                f"Failed to delete vectors from '{index_name}': {str(e)}"
            )
            raise

    def close(self):
        """Close the client connection."""
        # SDK doesn't require explicit cleanup
        logger.debug("Endee client closed")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
