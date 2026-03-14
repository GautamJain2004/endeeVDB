"""
Unit tests for Document and SearchResult data models.

Tests cover:
- Document serialization and deserialization
- SearchResult comparison for sorting
- Edge cases and data validation
"""

import pytest
import numpy as np
from datetime import datetime
from src.storage.models import Document, SearchResult


class TestDocument:
    """Test cases for Document dataclass."""

    def test_document_creation(self):
        """Test basic document creation with all fields."""
        doc_id = "test-doc-1"
        text = "This is a test document"
        embedding = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        metadata = {"title": "Test", "source": "unit_test"}
        timestamp = datetime.now()

        doc = Document(
            doc_id=doc_id,
            text=text,
            embedding=embedding,
            metadata=metadata,
            timestamp=timestamp,
        )

        assert doc.doc_id == doc_id
        assert doc.text == text
        assert np.array_equal(doc.embedding, embedding)
        assert doc.metadata == metadata
        assert doc.timestamp == timestamp

    def test_document_default_values(self):
        """Test document creation with default metadata and timestamp."""
        doc_id = "test-doc-2"
        text = "Another test document"
        embedding = np.array([0.4, 0.5, 0.6], dtype=np.float32)

        doc = Document(doc_id=doc_id, text=text, embedding=embedding)

        assert doc.doc_id == doc_id
        assert doc.text == text
        assert np.array_equal(doc.embedding, embedding)
        assert doc.metadata == {}
        assert isinstance(doc.timestamp, datetime)

    def test_document_to_dict(self):
        """Test document serialization to dictionary."""
        doc_id = "test-doc-3"
        text = "Serialization test"
        embedding = np.array([0.7, 0.8, 0.9], dtype=np.float32)
        metadata = {"category": "test"}
        timestamp = datetime(2024, 1, 15, 10, 30, 0)

        doc = Document(
            doc_id=doc_id,
            text=text,
            embedding=embedding,
            metadata=metadata,
            timestamp=timestamp,
        )

        doc_dict = doc.to_dict()

        assert doc_dict["doc_id"] == doc_id
        assert doc_dict["text"] == text
        assert doc_dict["embedding"] == embedding.tolist()
        assert doc_dict["metadata"] == metadata
        assert doc_dict["timestamp"] == timestamp.isoformat()

    def test_document_from_dict(self):
        """Test document deserialization from dictionary."""
        doc_dict = {
            "doc_id": "test-doc-4",
            "text": "Deserialization test",
            "embedding": [0.1, 0.2, 0.3],
            "metadata": {"author": "tester"},
            "timestamp": "2024-01-15T10:30:00",
        }

        doc = Document.from_dict(doc_dict)

        assert doc.doc_id == doc_dict["doc_id"]
        assert doc.text == doc_dict["text"]
        assert np.array_equal(
            doc.embedding, np.array(doc_dict["embedding"], dtype=np.float32)
        )
        assert doc.metadata == doc_dict["metadata"]
        assert doc.timestamp == datetime.fromisoformat(doc_dict["timestamp"])

    def test_document_round_trip(self):
        """Test document serialization and deserialization round-trip."""
        original_doc = Document(
            doc_id="test-doc-5",
            text="Round trip test",
            embedding=np.array([1.0, 2.0, 3.0], dtype=np.float32),
            metadata={"type": "test", "version": 1},
            timestamp=datetime(2024, 1, 15, 12, 0, 0),
        )

        # Serialize then deserialize
        doc_dict = original_doc.to_dict()
        restored_doc = Document.from_dict(doc_dict)

        assert restored_doc.doc_id == original_doc.doc_id
        assert restored_doc.text == original_doc.text
        assert np.allclose(restored_doc.embedding, original_doc.embedding)
        assert restored_doc.metadata == original_doc.metadata
        assert restored_doc.timestamp == original_doc.timestamp

    def test_document_empty_text(self):
        """Test document with empty text string."""
        doc = Document(
            doc_id="empty-doc", text="", embedding=np.array([0.0], dtype=np.float32)
        )

        assert doc.text == ""
        assert doc.doc_id == "empty-doc"

    def test_document_large_embedding(self):
        """Test document with large embedding vector (384 dimensions)."""
        embedding = np.random.randn(384).astype(np.float32)
        doc = Document(
            doc_id="large-embedding-doc",
            text="Document with 384-dim embedding",
            embedding=embedding,
        )

        assert doc.embedding.shape == (384,)
        assert doc.embedding.dtype == np.float32

    def test_document_special_characters(self):
        """Test document with special characters and Unicode."""
        text = "Special chars: @#$%^&*() Unicode: 你好 émojis: 🎉🎊"
        doc = Document(
            doc_id="special-chars-doc",
            text=text,
            embedding=np.array([0.1], dtype=np.float32),
        )

        assert doc.text == text

        # Test round-trip with special characters
        doc_dict = doc.to_dict()
        restored = Document.from_dict(doc_dict)
        assert restored.text == text


class TestSearchResult:
    """Test cases for SearchResult dataclass."""

    def test_search_result_creation(self):
        """Test basic search result creation."""
        result = SearchResult(
            doc_id="result-1",
            text="Search result text",
            similarity_score=0.95,
            metadata={"title": "Result 1"},
            rank=1,
        )

        assert result.doc_id == "result-1"
        assert result.text == "Search result text"
        assert result.similarity_score == 0.95
        assert result.metadata == {"title": "Result 1"}
        assert result.rank == 1

    def test_search_result_default_values(self):
        """Test search result with default metadata and rank."""
        result = SearchResult(
            doc_id="result-2", text="Another result", similarity_score=0.85
        )

        assert result.metadata == {}
        assert result.rank == 0

    def test_search_result_comparison_descending(self):
        """Test search result comparison for descending sort."""
        result1 = SearchResult("doc1", "text1", 0.9)
        result2 = SearchResult("doc2", "text2", 0.7)
        result3 = SearchResult("doc3", "text3", 0.95)

        # Higher scores should be "less than" for descending sort
        assert result3 < result1  # 0.95 > 0.9
        assert result1 < result2  # 0.9 > 0.7
        assert result3 < result2  # 0.95 > 0.7

    def test_search_result_sorting(self):
        """Test sorting search results by similarity score."""
        results = [
            SearchResult("doc1", "text1", 0.5),
            SearchResult("doc2", "text2", 0.9),
            SearchResult("doc3", "text3", 0.7),
            SearchResult("doc4", "text4", 0.95),
            SearchResult("doc5", "text5", 0.3),
        ]

        sorted_results = sorted(results)

        # Should be sorted in descending order of similarity
        assert sorted_results[0].similarity_score == 0.95
        assert sorted_results[1].similarity_score == 0.9
        assert sorted_results[2].similarity_score == 0.7
        assert sorted_results[3].similarity_score == 0.5
        assert sorted_results[4].similarity_score == 0.3

    def test_search_result_equal_scores(self):
        """Test comparison with equal similarity scores."""
        result1 = SearchResult("doc1", "text1", 0.8)
        result2 = SearchResult("doc2", "text2", 0.8)

        # Equal scores should not be less than each other
        assert not (result1 < result2)
        assert not (result2 < result1)

    def test_search_result_score_boundaries(self):
        """Test search results with boundary similarity scores."""
        result_min = SearchResult("doc1", "text1", 0.0)
        result_max = SearchResult("doc2", "text2", 1.0)
        result_mid = SearchResult("doc3", "text3", 0.5)

        assert result_max < result_mid < result_min
        assert result_max.similarity_score == 1.0
        assert result_min.similarity_score == 0.0

    def test_search_result_with_complex_metadata(self):
        """Test search result with complex nested metadata."""
        metadata = {
            "title": "Complex Document",
            "author": "Test Author",
            "tags": ["tag1", "tag2", "tag3"],
            "stats": {"views": 100, "likes": 50},
        }

        result = SearchResult(
            doc_id="complex-doc",
            text="Document with complex metadata",
            similarity_score=0.88,
            metadata=metadata,
            rank=1,
        )

        assert result.metadata == metadata
        assert result.metadata["tags"] == ["tag1", "tag2", "tag3"]
        assert result.metadata["stats"]["views"] == 100
