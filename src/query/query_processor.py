"""
Query Processor for handling search queries and returning ranked results.

This module provides the QueryProcessor class which handles:
- Query validation (non-empty check)
- Query embedding generation
- Similarity search using DocumentStore
- Configurable result count (K parameter)
- Error handling for invalid queries
- Performance monitoring and optimization
- Query result caching (LRU cache)
"""

import hashlib
import logging
import time
from typing import List

from embedding.generator import EmbeddingGenerator
from storage.document_store import DocumentStore
from storage.models import SearchResult

logger = logging.getLogger(__name__)


class QueryProcessor:
    """
    Handles search queries and returns ranked results.

    This class processes user search queries by:
    - Validating queries are non-empty
    - Converting queries to embeddings using EmbeddingGenerator
    - Searching for similar documents using DocumentStore
    - Returning top K results with similarity scores
    - Caching frequent queries for improved performance
    - Monitoring and logging performance metrics

    Attributes:
        embedding_generator: EmbeddingGenerator instance for query vectorization
        document_store: DocumentStore instance for similarity search
        k: Number of results to return (default: 10)
        _cache_size: Maximum number of cached query results (default: 128)
        _query_cache: LRU cache for storing query results
    """

    def __init__(
        self,
        embedding_generator: EmbeddingGenerator,
        document_store: DocumentStore,
        k: int = 10,
        cache_size: int = 128,
    ):
        """
        Initialize QueryProcessor with embedding generator and document store.

        Args:
            embedding_generator: EmbeddingGenerator instance for converting queries to embeddings
            document_store: DocumentStore instance for searching similar documents
            k: Number of results to return (default: 10, must be between 1 and 100)
            cache_size: Maximum number of cached query results (default: 128)

        Raises:
            ValueError: If k is not between 1 and 100
        """
        if not 1 <= k <= 100:
            raise ValueError(f"K must be between 1 and 100, got {k}")

        self.embedding_generator = embedding_generator
        self.document_store = document_store
        self._k = k
        self._cache_size = cache_size

        # Initialize query cache as a dictionary (we'll implement LRU manually)
        self._query_cache: dict = {}
        self._cache_access_order: list = []

        logger.info(
            f"Initialized QueryProcessor with k={k}, cache_size={cache_size}, "
            f"embedding_dim={embedding_generator.embedding_dimension}"
        )

    def validate_query(self, query: str) -> bool:
        """
        Validate that query is non-empty and properly formatted.

        Args:
            query: Search query string

        Returns:
            True if query is valid, False otherwise
        """
        if not query or not isinstance(query, str):
            return False

        # Check if query is not just whitespace
        if not query.strip():
            return False

        return True

    def _get_cache_key(self, query: str, k: int) -> str:
        """
        Generate a cache key for a query and k value.

        Uses MD5 hashing to create a fixed-length key from the query string
        and k parameter. This allows efficient dictionary lookups while
        handling queries of any length.

        Args:
            query: Search query string
            k: Number of results

        Returns:
            Cache key as a hash string (32 hex characters)
        """
        # Create a unique key based on query and k
        # The k parameter is included because results differ based on k
        key_string = f"{query}|{k}"
        # MD5 provides fast hashing with low collision probability
        return hashlib.md5(key_string.encode()).hexdigest()

    def _get_from_cache(self, cache_key: str) -> List[SearchResult] | None:
        """
        Retrieve results from cache if available.

        Implements LRU (Least Recently Used) cache behavior by updating
        the access order when a cache hit occurs. This ensures frequently
        accessed queries remain in cache.

        Args:
            cache_key: Cache key to lookup

        Returns:
            Cached results or None if not found
        """
        if cache_key in self._query_cache:
            # Update access order for LRU eviction policy
            # Remove from current position and append to end (most recent)
            self._cache_access_order.remove(cache_key)
            self._cache_access_order.append(cache_key)
            return self._query_cache[cache_key]
        return None

    def _add_to_cache(self, cache_key: str, results: List[SearchResult]) -> None:
        """
        Add results to cache with LRU eviction.

        When the cache is full, removes the least recently used item
        before adding the new entry. This maintains a fixed cache size
        while keeping the most frequently accessed queries.

        Args:
            cache_key: Cache key
            results: Search results to cache
        """
        # If cache is full, remove least recently used item
        # The first item in access_order is the least recently used
        if len(self._query_cache) >= self._cache_size:
            lru_key = self._cache_access_order.pop(0)
            del self._query_cache[lru_key]

        # Add new item to cache and mark as most recently used
        self._query_cache[cache_key] = results
        self._cache_access_order.append(cache_key)

    def clear_cache(self) -> None:
        """
        Clear the query result cache.
        """
        self._query_cache.clear()
        self._cache_access_order.clear()
        logger.info("Query cache cleared")

    def process_query(self, query: str) -> List[SearchResult]:
        """
        Process search query and return ranked results.

        This method:
        1. Validates the query is non-empty
        2. Checks cache for previously computed results
        3. Converts the query to an embedding (if not cached)
        4. Searches for similar documents (if not cached)
        5. Returns top K results sorted by similarity
        6. Logs performance metrics

        Args:
            query: Natural language search query

        Returns:
            List of SearchResult objects, sorted by similarity score (highest first)

        Raises:
            ValueError: If query is empty or invalid
            RuntimeError: If embedding generation or search fails
        """
        # Start timing
        start_time = time.time()

        # Validate query
        if not self.validate_query(query):
            error_msg = "Query cannot be empty. Please provide a search query."
            logger.error(error_msg, extra={"query": query if query else "<empty>"})
            raise ValueError(error_msg)

        try:
            # Check cache first
            cache_key = self._get_cache_key(query, self._k)
            cached_results = self._get_from_cache(cache_key)

            if cached_results is not None:
                cache_time = (time.time() - start_time) * 1000  # Convert to ms
                logger.info(
                    f"Query cache hit: '{query[:100]}...' (k={self._k})",
                    extra={
                        "query_length": len(query),
                        "k": self._k,
                        "result_count": len(cached_results),
                        "cache_hit": True,
                        "total_time_ms": round(cache_time, 2),
                    },
                )
                return cached_results

            # Log query processing
            logger.info(
                f"Processing query: '{query[:100]}...' (k={self._k})",
                extra={"query_length": len(query), "k": self._k, "cache_hit": False},
            )

            # Generate embedding for query
            embedding_start = time.time()
            query_embedding = self.embedding_generator.generate_embedding(query)
            embedding_time = (time.time() - embedding_start) * 1000  # Convert to ms

            logger.debug(
                f"Generated query embedding with dimension {query_embedding.shape[0]} "
                f"in {round(embedding_time, 2)}ms"
            )

            # Search for similar documents
            search_start = time.time()
            results = self.document_store.search_similar(
                query_embedding=query_embedding, k=self._k
            )
            search_time = (time.time() - search_start) * 1000  # Convert to ms

            # Calculate total time
            total_time = (time.time() - start_time) * 1000  # Convert to ms

            # Add to cache
            self._add_to_cache(cache_key, results)

            # Log performance metrics
            logger.info(
                f"Query completed: '{query[:100]}...' returned {len(results)} results",
                extra={
                    "query": query[:100],
                    "result_count": len(results),
                    "k": self._k,
                    "cache_hit": False,
                    "embedding_time_ms": round(embedding_time, 2),
                    "search_time_ms": round(search_time, 2),
                    "total_time_ms": round(total_time, 2),
                    "performance_target_met": total_time < 500,
                },
            )

            # Warn if performance target not met
            if total_time >= 500:
                logger.warning(
                    f"Query exceeded 500ms performance target: {round(total_time, 2)}ms",
                    extra={
                        "query": query[:100],
                        "total_time_ms": round(total_time, 2),
                        "document_count": self.document_store.get_document_count(),
                    },
                )

            return results

        except ValueError:
            # Re-raise validation errors
            raise
        except Exception as e:
            error_msg = f"Failed to process query: {str(e)}"
            logger.error(
                error_msg,
                extra={
                    "query": query[:100] if query else "<empty>",
                    "error_type": type(e).__name__,
                    "error": str(e),
                },
            )
            raise RuntimeError(error_msg) from e

    def set_k(self, k: int) -> None:
        """
        Set the number of results to return.

        Note: Changing k will clear the query cache since cached results
        are specific to the k value.

        Args:
            k: Number of results to return (must be between 1 and 100)

        Raises:
            ValueError: If k is not between 1 and 100
        """
        if not 1 <= k <= 100:
            raise ValueError(f"K must be between 1 and 100, got {k}")

        old_k = self._k
        self._k = k

        # Clear cache since k changed
        if old_k != k:
            self.clear_cache()

        logger.info(
            f"Updated K parameter from {old_k} to {k}",
            extra={"old_k": old_k, "new_k": k},
        )

    @property
    def k(self) -> int:
        """
        Get the current K parameter value.

        Returns:
            Current number of results to return
        """
        return self._k

    def get_cache_stats(self) -> dict:
        """
        Get statistics about the query cache.

        Returns:
            Dictionary with cache statistics including size, capacity, and hit rate
        """
        return {
            "cache_size": len(self._query_cache),
            "cache_capacity": self._cache_size,
            "cache_utilization": (
                len(self._query_cache) / self._cache_size if self._cache_size > 0 else 0
            ),
        }
