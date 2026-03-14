"""
Unit tests for Endee client wrapper.

Tests the EndeeClient class including connection management, retry logic,
and basic CRUD operations for indexes and vectors.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import requests
from src.storage.endee_client import EndeeClient, EndeeConnectionError


class TestEndeeClientInitialization:
    """Test EndeeClient initialization and configuration."""

    def test_init_with_defaults(self):
        """Test client initialization with default parameters."""
        client = EndeeClient()
        assert client.base_url == "http://localhost:8080"
        assert client.auth_token is None
        assert client.max_retries == 3
        assert client.timeout == 30

    def test_init_with_custom_params(self):
        """Test client initialization with custom parameters."""
        client = EndeeClient(
            base_url="http://custom:9090",
            auth_token="test_token",
            max_retries=5,
            timeout=60,
        )
        assert client.base_url == "http://custom:9090"
        assert client.auth_token == "test_token"
        assert client.max_retries == 5
        assert client.timeout == 60

    def test_init_strips_trailing_slash(self):
        """Test that trailing slash is removed from base_url."""
        client = EndeeClient(base_url="http://localhost:8080/")
        assert client.base_url == "http://localhost:8080"

    def test_auth_token_sets_header(self):
        """Test that auth token is set in session headers."""
        client = EndeeClient(auth_token="my_token")
        assert client._session.headers.get("Authorization") == "my_token"


class TestEndeeClientRetryLogic:
    """Test exponential backoff retry logic."""

    @patch("src.storage.endee_client.time.sleep")
    @patch("requests.Session.request")
    def test_retry_on_connection_error(self, mock_request, mock_sleep):
        """Test that client retries on connection errors with exponential backoff."""
        # Simulate connection errors for first 2 attempts, then success
        mock_request.side_effect = [
            requests.exceptions.ConnectionError("Connection refused"),
            requests.exceptions.ConnectionError("Connection refused"),
            Mock(status_code=200, json=lambda: {"status": "ok"}),
        ]

        client = EndeeClient(max_retries=3)
        response = client._make_request("GET", "/api/v1/health")

        # Should have made 3 attempts total
        assert mock_request.call_count == 3

        # Should have slept with exponential backoff: 1s, 2s
        assert mock_sleep.call_count == 2
        mock_sleep.assert_any_call(1)  # First retry: 2^0 = 1s
        mock_sleep.assert_any_call(2)  # Second retry: 2^1 = 2s

    @patch("requests.Session.request")
    def test_raises_after_max_retries(self, mock_request):
        """Test that EndeeConnectionError is raised after exhausting retries."""
        mock_request.side_effect = requests.exceptions.ConnectionError(
            "Connection refused"
        )

        client = EndeeClient(max_retries=3)

        with pytest.raises(EndeeConnectionError) as exc_info:
            client._make_request("GET", "/api/v1/health")

        assert "after 3 retries" in str(exc_info.value)
        # Should have tried 4 times total (initial + 3 retries)
        assert mock_request.call_count == 4

    @patch("requests.Session.request")
    def test_no_retry_on_client_error(self, mock_request):
        """Test that 4xx errors are not retried."""
        mock_response = Mock()
        mock_response.status_code = 400
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response
        )
        mock_request.return_value = mock_response

        client = EndeeClient(max_retries=3)

        with pytest.raises(requests.exceptions.HTTPError):
            client._make_request("GET", "/api/v1/health")

        # Should only try once, no retries on 4xx
        assert mock_request.call_count == 1


class TestEndeeClientHealthCheck:
    """Test health check functionality."""

    @patch("requests.Session.request")
    def test_health_check_success(self, mock_request):
        """Test successful health check."""
        mock_request.return_value = Mock(status_code=200)

        client = EndeeClient()
        assert client.health_check() is True

    @patch("requests.Session.request")
    def test_health_check_failure(self, mock_request):
        """Test health check returns False on failure."""
        mock_request.side_effect = requests.exceptions.ConnectionError()

        client = EndeeClient(max_retries=1)
        assert client.health_check() is False


class TestEndeeClientIndexOperations:
    """Test index creation and management."""

    @patch("requests.Session.request")
    def test_create_index_with_defaults(self, mock_request):
        """Test creating index with default HNSW parameters."""
        mock_response = Mock(status_code=200)
        mock_response.json.return_value = {"status": "created", "name": "test_index"}
        mock_request.return_value = mock_response

        client = EndeeClient()
        result = client.create_index(name="test_index", dimension=384)

        # Verify request was made with correct parameters
        call_args = mock_request.call_args
        assert call_args[1]["json"]["name"] == "test_index"
        assert call_args[1]["json"]["dimension"] == 384
        assert call_args[1]["json"]["space_type"] == "cosine"
        assert call_args[1]["json"]["m"] == 16
        assert call_args[1]["json"]["ef_construction"] == 200
        assert call_args[1]["json"]["precision"] == "FLOAT32"

    @patch("requests.Session.request")
    def test_create_index_with_custom_params(self, mock_request):
        """Test creating index with custom HNSW parameters."""
        mock_response = Mock(status_code=200)
        mock_response.json.return_value = {"status": "created"}
        mock_request.return_value = mock_response

        client = EndeeClient()
        client.create_index(
            name="custom_index",
            dimension=768,
            space_type="l2",
            m=32,
            ef_construction=400,
            precision="INT8",
        )

        call_args = mock_request.call_args
        assert call_args[1]["json"]["m"] == 32
        assert call_args[1]["json"]["ef_construction"] == 400
        assert call_args[1]["json"]["space_type"] == "l2"
        assert call_args[1]["json"]["precision"] == "INT8"

    @patch("requests.Session.request")
    def test_list_indexes(self, mock_request):
        """Test listing all indexes."""
        mock_response = Mock(status_code=200)
        mock_response.json.return_value = [
            {"name": "index1", "dimension": 384},
            {"name": "index2", "dimension": 768},
        ]
        mock_request.return_value = mock_response

        client = EndeeClient()
        indexes = client.list_indexes()

        assert len(indexes) == 2
        assert indexes[0]["name"] == "index1"

    @patch("requests.Session.request")
    def test_get_index_info(self, mock_request):
        """Test getting index information."""
        mock_response = Mock(status_code=200)
        mock_response.json.return_value = {
            "name": "test_index",
            "dimension": 384,
            "count": 100,
        }
        mock_request.return_value = mock_response

        client = EndeeClient()
        info = client.get_index_info("test_index")

        assert info["name"] == "test_index"
        assert info["dimension"] == 384

    @patch("requests.Session.request")
    def test_delete_index(self, mock_request):
        """Test deleting an index."""
        mock_response = Mock(status_code=200)
        mock_response.json.return_value = {"status": "deleted"}
        mock_request.return_value = mock_response

        client = EndeeClient()
        result = client.delete_index("test_index")

        assert result["status"] == "deleted"


class TestEndeeClientVectorOperations:
    """Test vector insertion and querying."""

    @patch("requests.Session.request")
    def test_upsert_vectors_with_lists(self, mock_request):
        """Test upserting vectors with list format."""
        mock_response = Mock(status_code=200)
        mock_response.json.return_value = {"inserted": 2}
        mock_request.return_value = mock_response

        client = EndeeClient()
        vectors = [
            {"id": "doc1", "vector": [0.1, 0.2, 0.3], "meta": {"title": "Doc 1"}},
            {"id": "doc2", "vector": [0.4, 0.5, 0.6], "meta": {"title": "Doc 2"}},
        ]

        result = client.upsert_vectors("test_index", vectors)

        assert result["inserted"] == 2
        call_args = mock_request.call_args
        assert len(call_args[1]["json"]["vectors"]) == 2

    @patch("requests.Session.request")
    def test_upsert_vectors_with_numpy(self, mock_request):
        """Test upserting vectors with numpy arrays (should convert to lists)."""
        mock_response = Mock(status_code=200)
        mock_response.json.return_value = {"inserted": 1}
        mock_request.return_value = mock_response

        client = EndeeClient()
        vectors = [
            {
                "id": "doc1",
                "vector": np.array([0.1, 0.2, 0.3]),
                "meta": {"title": "Doc 1"},
            }
        ]

        client.upsert_vectors("test_index", vectors)

        # Verify numpy array was converted to list
        call_args = mock_request.call_args
        vector_data = call_args[1]["json"]["vectors"][0]["vector"]
        assert isinstance(vector_data, list)
        assert vector_data == [0.1, 0.2, 0.3]

    @patch("requests.Session.request")
    def test_query_with_numpy_vector(self, mock_request):
        """Test querying with numpy array vector."""
        mock_response = Mock(status_code=200)
        mock_response.json.return_value = [
            {"id": "doc1", "score": 0.95, "meta": {"title": "Doc 1"}},
            {"id": "doc2", "score": 0.87, "meta": {"title": "Doc 2"}},
        ]
        mock_request.return_value = mock_response

        client = EndeeClient()
        query_vector = np.array([0.1, 0.2, 0.3])
        results = client.query("test_index", query_vector, top_k=5)

        assert len(results) == 2
        assert results[0]["score"] == 0.95

        # Verify numpy array was converted to list in request
        call_args = mock_request.call_args
        assert isinstance(call_args[1]["json"]["vector"], list)

    @patch("requests.Session.request")
    def test_query_with_filters(self, mock_request):
        """Test querying with metadata filters."""
        mock_response = Mock(status_code=200)
        mock_response.json.return_value = []
        mock_request.return_value = mock_response

        client = EndeeClient()
        filters = {"category": {"$eq": "technology"}}
        client.query("test_index", [0.1, 0.2, 0.3], top_k=10, filters=filters)

        call_args = mock_request.call_args
        assert call_args[1]["json"]["filters"] == filters

    @patch("requests.Session.request")
    def test_get_vector_success(self, mock_request):
        """Test retrieving a vector by ID."""
        mock_response = Mock(status_code=200)
        mock_response.json.return_value = {
            "id": "doc1",
            "vector": [0.1, 0.2, 0.3],
            "meta": {"title": "Doc 1"},
        }
        mock_request.return_value = mock_response

        client = EndeeClient()
        vector = client.get_vector("test_index", "doc1")

        assert vector["id"] == "doc1"
        assert vector["meta"]["title"] == "Doc 1"

    @patch("requests.Session.request")
    def test_get_vector_not_found(self, mock_request):
        """Test retrieving non-existent vector returns None."""
        mock_response = Mock(status_code=404)
        mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=mock_response
        )
        mock_request.return_value = mock_response

        client = EndeeClient()
        vector = client.get_vector("test_index", "nonexistent")

        assert vector is None

    @patch("requests.Session.request")
    def test_delete_vectors(self, mock_request):
        """Test deleting vectors by IDs."""
        mock_response = Mock(status_code=200)
        mock_response.json.return_value = {"deleted": 2}
        mock_request.return_value = mock_response

        client = EndeeClient()
        result = client.delete_vectors("test_index", ["doc1", "doc2"])

        assert result["deleted"] == 2
        call_args = mock_request.call_args
        assert call_args[1]["json"]["ids"] == ["doc1", "doc2"]


class TestEndeeClientContextManager:
    """Test context manager functionality."""

    @patch("requests.Session.close")
    def test_context_manager(self, mock_close):
        """Test client can be used as context manager."""
        with EndeeClient() as client:
            assert client is not None

        # Session should be closed on exit
        mock_close.assert_called_once()

    def test_close_method(self):
        """Test explicit close method."""
        client = EndeeClient()
        client.close()
        # Just verify it doesn't raise an exception
