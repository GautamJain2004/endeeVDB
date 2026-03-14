"""
Integration tests for DocumentStore with EndeeClient.

These tests verify DocumentStore works correctly with EndeeClient,
mocking only the HTTP layer to avoid requiring a running Endee server.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
import requests

from src.storage import DocumentStore, EndeeClient


@pytest.fixture
def mock_requests_session():
    """Mock requests.Session for HTTP calls."""
    with patch("requests.Session") as mock_session_class:
        mock_session = Mock()
        mock_session_class.return_value = mock_session

        # Mock successful responses
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"status": "success"}
        mock_response.raise_for_status = Mock()

        mock_session.request.return_value = mock_response

        yield mock_session


@pytest.fixture
def endee_client(mock_requests_session):
    """Create EndeeClient with mocked HTTP layer."""
    return EndeeClient(base_url="http://localhost:8080")


@pytest.fixture
def document_store(endee_client):
    """Create DocumentStore with real EndeeClient (mocked HTTP)."""
    return DocumentStore(
        client=endee_client, index_name="test_index", embedding_dim=384
    )


class TestDocumentStoreIntegration:
    """Integration tests for DocumentStore with EndeeClient."""

    def test_add_and_retrieve_document(self, document_store, mock_requests_session):
        """Test adding and retrieving a document."""
        text = "This is a test document for integration testing"
        embedding = np.random.randn(384).astype(np.float32)
        metadata = {"title": "Integration Test", "category": "test"}

        # Add document
        doc_id = document_store.add_document(text, embedding, metadata)

        # Verify HTTP call was made to Endee
        assert mock_requests_session.request.called

        # Retrieve document
        retrieved = document_store.get_document(doc_id)

        assert retrieved is not None
        assert retrieved.text == text
        assert np.allclose(retrieved.embedding, embedding)
        assert retrieved.metadata == metadata

    def test_batch_add_documents(self, document_store, mock_requests_session):
        """Test batch adding documents."""
        documents = [
            {
                "text": f"Integration test document {i}",
                "embedding": np.random.randn(384).astype(np.float32),
                "metadata": {"index": i, "type": "integration"},
            }
            for i in range(10)
        ]

        # Add batch
        doc_ids = document_store.add_documents_batch(documents)

        # Verify all documents were added
        assert len(doc_ids) == 10
        assert document_store.get_document_count() == 10

        # Verify all can be retrieved
        for doc_id in doc_ids:
            doc = document_store.get_document(doc_id)
            assert doc is not None

    def test_search_with_endee_client(self, document_store, mock_requests_session):
        """Test similarity search through EndeeClient."""
        # Add some documents
        for i in range(5):
            text = f"Document {i} about topic {i % 2}"
            embedding = np.random.randn(384).astype(np.float32)
            document_store.add_document(text, embedding, {"topic": i % 2})

        # Mock search response
        doc_ids = list(document_store._documents.keys())
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {"id": doc_ids[0], "score": 0.95, "meta": {}},
            {"id": doc_ids[1], "score": 0.85, "meta": {}},
        ]
        mock_response.raise_for_status = Mock()
        mock_requests_session.request.return_value = mock_response

        # Perform search
        query_embedding = np.random.randn(384).astype(np.float32)
        results = document_store.search_similar(query_embedding, k=2)

        # Verify results
        assert len(results) == 2
        assert results[0].similarity_score == 0.95
        assert results[1].similarity_score == 0.85

    def test_large_batch_insertion(self, document_store, mock_requests_session):
        """Test inserting a large batch of documents (100)."""
        documents = [
            {
                "text": f"Large batch document {i}",
                "embedding": np.random.randn(384).astype(np.float32),
                "metadata": {"batch": "large", "index": i},
            }
            for i in range(100)
        ]

        # Add large batch
        doc_ids = document_store.add_documents_batch(documents)

        # Verify all were added
        assert len(doc_ids) == 100
        assert len(set(doc_ids)) == 100  # All unique
        assert document_store.get_document_count() == 100

    def test_endee_connection_retry(self, endee_client, mock_requests_session):
        """Test that EndeeClient retries on connection failure."""
        # Make first 2 attempts fail, 3rd succeed
        mock_requests_session.request.side_effect = [
            requests.exceptions.ConnectionError("Connection failed"),
            requests.exceptions.ConnectionError("Connection failed"),
            Mock(
                status_code=200,
                json=lambda: {"status": "success"},
                raise_for_status=Mock(),
            ),
        ]

        # This should succeed after retries
        response = endee_client._make_request("GET", "/api/v1/health")

        # Verify it was called 3 times
        assert mock_requests_session.request.call_count == 3
        assert response.status_code == 200
