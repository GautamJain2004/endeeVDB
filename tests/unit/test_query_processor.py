"""Unit tests for QueryProcessor class."""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock

from src.query.query_processor import QueryProcessor
from src.storage.models import SearchResult


class TestQueryProcessorInitialization:
    """Tests for QueryProcessor initialization."""

    def test_init_with_valid_k(self):
        """Test initialization with valid K parameter."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        doc_store = Mock()

        processor = QueryProcessor(embedding_gen, doc_store, k=10)

        assert processor.embedding_generator == embedding_gen
        assert processor.document_store == doc_store
        assert processor.k == 10

    def test_init_with_default_k(self):
        """Test initialization with default K parameter."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        doc_store = Mock()

        processor = QueryProcessor(embedding_gen, doc_store)

        assert processor.k == 10

    def test_init_with_invalid_k_too_low(self):
        """Test initialization fails with K < 1."""
        embedding_gen = Mock()
        doc_store = Mock()

        with pytest.raises(ValueError, match="K must be between 1 and 100"):
            QueryProcessor(embedding_gen, doc_store, k=0)

    def test_init_with_invalid_k_too_high(self):
        """Test initialization fails with K > 100."""
        embedding_gen = Mock()
        doc_store = Mock()

        with pytest.raises(ValueError, match="K must be between 1 and 100"):
            QueryProcessor(embedding_gen, doc_store, k=101)


class TestQueryValidation:
    """Tests for query validation."""

    def test_validate_query_with_valid_text(self):
        """Test validation passes for valid query."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        doc_store = Mock()
        processor = QueryProcessor(embedding_gen, doc_store)

        assert processor.validate_query("search query") is True

    def test_validate_query_with_empty_string(self):
        """Test validation fails for empty string."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        doc_store = Mock()
        processor = QueryProcessor(embedding_gen, doc_store)

        assert processor.validate_query("") is False

    def test_validate_query_with_whitespace_only(self):
        """Test validation fails for whitespace-only string."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        doc_store = Mock()
        processor = QueryProcessor(embedding_gen, doc_store)

        assert processor.validate_query("   ") is False

    def test_validate_query_with_none(self):
        """Test validation fails for None."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        doc_store = Mock()
        processor = QueryProcessor(embedding_gen, doc_store)

        assert processor.validate_query(None) is False

    def test_validate_query_with_non_string(self):
        """Test validation fails for non-string input."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        doc_store = Mock()
        processor = QueryProcessor(embedding_gen, doc_store)

        assert processor.validate_query(123) is False


class TestProcessQuery:
    """Tests for query processing."""

    def test_process_query_with_valid_query(self):
        """Test processing valid query returns results."""
        # Setup mocks
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        query_embedding = np.random.randn(384).astype(np.float32)
        embedding_gen.generate_embedding.return_value = query_embedding

        doc_store = Mock()
        search_results = [
            SearchResult(
                doc_id="doc1",
                text="Result 1",
                similarity_score=0.95,
                metadata={},
                rank=1,
            ),
            SearchResult(
                doc_id="doc2",
                text="Result 2",
                similarity_score=0.85,
                metadata={},
                rank=2,
            ),
        ]
        doc_store.search_similar.return_value = search_results

        processor = QueryProcessor(embedding_gen, doc_store, k=10)

        # Process query
        results = processor.process_query("test query")

        # Verify
        assert len(results) == 2
        assert results[0].doc_id == "doc1"
        assert results[1].doc_id == "doc2"
        embedding_gen.generate_embedding.assert_called_once_with("test query")
        doc_store.search_similar.assert_called_once_with(
            query_embedding=query_embedding, k=10
        )

    def test_process_query_with_empty_query(self):
        """Test processing empty query raises ValueError."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        doc_store = Mock()
        processor = QueryProcessor(embedding_gen, doc_store)

        with pytest.raises(ValueError, match="Query cannot be empty"):
            processor.process_query("")

    def test_process_query_with_whitespace_query(self):
        """Test processing whitespace-only query raises ValueError."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        doc_store = Mock()
        processor = QueryProcessor(embedding_gen, doc_store)

        with pytest.raises(ValueError, match="Query cannot be empty"):
            processor.process_query("   ")

    def test_process_query_with_embedding_failure(self):
        """Test processing query handles embedding generation failure."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        embedding_gen.generate_embedding.side_effect = RuntimeError("Model error")

        doc_store = Mock()
        processor = QueryProcessor(embedding_gen, doc_store)

        with pytest.raises(RuntimeError, match="Failed to process query"):
            processor.process_query("test query")

    def test_process_query_with_search_failure(self):
        """Test processing query handles search failure."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        query_embedding = np.random.randn(384).astype(np.float32)
        embedding_gen.generate_embedding.return_value = query_embedding

        doc_store = Mock()
        doc_store.search_similar.side_effect = RuntimeError("Search error")

        processor = QueryProcessor(embedding_gen, doc_store)

        with pytest.raises(RuntimeError, match="Failed to process query"):
            processor.process_query("test query")

    def test_process_query_respects_k_parameter(self):
        """Test processing query uses configured K parameter."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        query_embedding = np.random.randn(384).astype(np.float32)
        embedding_gen.generate_embedding.return_value = query_embedding

        doc_store = Mock()
        doc_store.search_similar.return_value = []

        processor = QueryProcessor(embedding_gen, doc_store, k=5)
        processor.process_query("test query")

        doc_store.search_similar.assert_called_once_with(
            query_embedding=query_embedding, k=5
        )


class TestSetK:
    """Tests for set_k method."""

    def test_set_k_with_valid_value(self):
        """Test setting K to valid value."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        doc_store = Mock()
        processor = QueryProcessor(embedding_gen, doc_store, k=10)

        processor.set_k(20)

        assert processor.k == 20

    def test_set_k_with_minimum_value(self):
        """Test setting K to minimum value (1)."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        doc_store = Mock()
        processor = QueryProcessor(embedding_gen, doc_store, k=10)

        processor.set_k(1)

        assert processor.k == 1

    def test_set_k_with_maximum_value(self):
        """Test setting K to maximum value (100)."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        doc_store = Mock()
        processor = QueryProcessor(embedding_gen, doc_store, k=10)

        processor.set_k(100)

        assert processor.k == 100

    def test_set_k_with_invalid_value_too_low(self):
        """Test setting K to invalid value (< 1) raises ValueError."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        doc_store = Mock()
        processor = QueryProcessor(embedding_gen, doc_store, k=10)

        with pytest.raises(ValueError, match="K must be between 1 and 100"):
            processor.set_k(0)

        # K should remain unchanged
        assert processor.k == 10

    def test_set_k_with_invalid_value_too_high(self):
        """Test setting K to invalid value (> 100) raises ValueError."""
        embedding_gen = Mock()
        embedding_gen.embedding_dimension = 384
        doc_store = Mock()
        processor = QueryProcessor(embedding_gen, doc_store, k=10)

        with pytest.raises(ValueError, match="K must be between 1 and 100"):
            processor.set_k(101)

        # K should remain unchanged
        assert processor.k == 10
