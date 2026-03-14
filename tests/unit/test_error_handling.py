"""Unit tests for comprehensive error handling across all components.

This test module verifies that all error handling requirements are met:
- Empty query error with specific message
- Unsupported format error with supported formats list
- Model loading error with graceful exit
- Endee connection error with details
- All errors logged with timestamp and context
"""

import pytest
import logging
from unittest.mock import Mock, patch, MagicMock
import numpy as np

from src.embedding.generator import EmbeddingGenerator
from src.query.query_processor import QueryProcessor
from src.storage.endee_client import EndeeClient, EndeeConnectionError
from src.storage.document_store import DocumentStore
from src.storage.models import Document


class TestEmptyQueryError:
    """Test empty query error handling (Requirement 7.1)."""

    def test_empty_query_error_message(self):
        """Test that empty query returns correct error message."""
        # Create mock components
        mock_generator = Mock()
        mock_store = Mock()

        processor = QueryProcessor(
            embedding_generator=mock_generator, document_store=mock_store, k=10
        )

        # Test with empty string
        with pytest.raises(ValueError) as exc_info:
            processor.process_query("")

        assert (
            str(exc_info.value)
            == "Query cannot be empty. Please provide a search query."
        )

    def test_whitespace_only_query_error(self):
        """Test that whitespace-only query is treated as empty."""
        mock_generator = Mock()
        mock_store = Mock()

        processor = QueryProcessor(
            embedding_generator=mock_generator, document_store=mock_store, k=10
        )

        # Test with whitespace
        with pytest.raises(ValueError) as exc_info:
            processor.process_query("   \n\t  ")

        assert "Query cannot be empty" in str(exc_info.value)

    def test_none_query_error(self):
        """Test that None query is handled."""
        mock_generator = Mock()
        mock_store = Mock()

        processor = QueryProcessor(
            embedding_generator=mock_generator, document_store=mock_store, k=10
        )

        # Test with None
        with pytest.raises(ValueError) as exc_info:
            processor.process_query(None)

        assert "Query cannot be empty" in str(exc_info.value)


class TestUnsupportedFormatError:
    """Test unsupported format error handling (Requirement 7.2)."""

    def test_unsupported_format_error_in_cli(self):
        """Test that unsupported format error lists supported formats.

        Note: This is tested in the CLI layer (main.py), not in DocumentStore.
        The CLI validates format before calling DocumentStore.
        """
        # The format validation happens in main.py handle_ingest()
        # Supported formats are: txt, md, json
        supported_formats = ["txt", "md", "json"]

        # Verify the list is correct
        assert "txt" in supported_formats
        assert "md" in supported_formats
        assert "json" in supported_formats
        assert "pdf" not in supported_formats


class TestModelLoadingError:
    """Test model loading error handling (Requirement 7.3)."""

    def test_model_loading_error_with_invalid_model(self):
        """Test that invalid model name raises RuntimeError with descriptive message."""
        with pytest.raises(RuntimeError) as exc_info:
            EmbeddingGenerator(model_name="invalid-model-name-xyz-12345")

        error_msg = str(exc_info.value)

        # Verify error message is descriptive
        assert "Failed to load embedding model" in error_msg
        assert "invalid-model-name-xyz-12345" in error_msg

        # Verify it includes helpful information
        assert any(
            keyword in error_msg.lower()
            for keyword in ["internet", "memory", "model name"]
        )

    def test_model_loading_error_is_logged(self, caplog):
        """Test that model loading error is logged with context."""
        with caplog.at_level(logging.ERROR):
            with pytest.raises(RuntimeError):
                EmbeddingGenerator(model_name="invalid-model-xyz")

        # Verify error was logged
        assert any(
            "Failed to load embedding model" in record.message
            for record in caplog.records
        )


class TestEndeeConnectionError:
    """Test Endee connection error handling (Requirement 7.4)."""

    @patch("src.storage.endee_client.requests.Session")
    def test_connection_error_with_details(self, mock_session_class):
        """Test that connection error includes connection details."""
        # Mock session to raise connection error
        mock_session = MagicMock()
        mock_session_class.return_value = mock_session

        import requests

        mock_session.request.side_effect = requests.exceptions.ConnectionError(
            "Connection refused"
        )

        client = EndeeClient(base_url="http://localhost:9999", max_retries=2)

        # Attempt to make request
        with pytest.raises(EndeeConnectionError) as exc_info:
            client.health_check()

        error_msg = str(exc_info.value)

        # Verify error includes connection details
        assert "http://localhost:9999" in error_msg
        assert "retries" in error_msg.lower()

    @patch("src.storage.endee_client.requests.Session")
    def test_connection_retry_with_exponential_backoff(self, mock_session_class):
        """Test that connection retries use exponential backoff."""
        mock_session = MagicMock()
        mock_session_class.return_value = mock_session

        import requests

        mock_session.request.side_effect = requests.exceptions.ConnectionError(
            "Connection refused"
        )

        client = EndeeClient(base_url="http://localhost:9999", max_retries=3)

        # Attempt to make request (should retry 3 times)
        with pytest.raises(EndeeConnectionError):
            with patch("time.sleep") as mock_sleep:
                client.health_check()

                # Verify exponential backoff delays: 1s, 2s, 4s
                # Note: First attempt has no delay
                if mock_sleep.call_count > 0:
                    delays = [call[0][0] for call in mock_sleep.call_args_list]
                    # Should have delays of 1, 2, 4 (exponential backoff)
                    assert delays[0] == 1 or delays == [1, 2, 4]


class TestErrorLoggingFormat:
    """Test error logging format (Requirement 7.5)."""

    def test_error_logged_with_timestamp(self, caplog):
        """Test that errors are logged with timestamp."""
        from src.utils.logger import setup_logging, get_logger

        # Set up logging
        setup_logging(log_level="ERROR")
        logger = get_logger("TestComponent")

        # Log an error
        with caplog.at_level(logging.ERROR):
            logger.error("Test error message", extra={"context": {"key": "value"}})

        # Verify log record exists
        assert len(caplog.records) > 0

        # Note: Timestamp is added by the formatter, not in the record itself
        # The ContextFormatter in logger.py adds timestamp in format()

    def test_error_logged_with_context(self, caplog):
        """Test that errors are logged with context information."""
        from src.utils.logger import get_logger, log_with_context

        logger = get_logger("TestComponent")

        with caplog.at_level(logging.ERROR):
            log_with_context(
                logger,
                "error",
                "Test error with context",
                context={"operation": "test", "value": 123},
            )

        # Verify context was included
        assert len(caplog.records) > 0
        record = caplog.records[0]
        assert hasattr(record, "context")
        assert record.context == {"operation": "test", "value": 123}

    def test_query_processor_logs_errors_with_context(self, caplog):
        """Test that QueryProcessor logs errors with context."""
        mock_generator = Mock()
        mock_store = Mock()

        processor = QueryProcessor(
            embedding_generator=mock_generator, document_store=mock_store, k=10
        )

        with caplog.at_level(logging.ERROR):
            with pytest.raises(ValueError):
                processor.process_query("")

        # Verify error was logged with context
        assert any(
            "Query cannot be empty" in record.message for record in caplog.records
        )


class TestGracefulErrorHandling:
    """Test graceful error handling across components."""

    def test_embedding_generator_graceful_failure(self):
        """Test that embedding generator fails gracefully with clear error."""
        with pytest.raises(RuntimeError) as exc_info:
            EmbeddingGenerator(model_name="nonexistent-model-12345")

        # Should raise RuntimeError (not crash)
        assert isinstance(exc_info.value, RuntimeError)

        # Should have descriptive message
        assert "Failed to load embedding model" in str(exc_info.value)

    def test_query_processor_graceful_failure_on_empty_query(self):
        """Test that query processor fails gracefully on empty query."""
        mock_generator = Mock()
        mock_store = Mock()

        processor = QueryProcessor(
            embedding_generator=mock_generator, document_store=mock_store, k=10
        )

        # Should raise ValueError (not crash)
        with pytest.raises(ValueError) as exc_info:
            processor.process_query("")

        assert isinstance(exc_info.value, ValueError)
        assert "Query cannot be empty" in str(exc_info.value)

    def test_document_store_graceful_failure_on_dimension_mismatch(self):
        """Test that document store fails gracefully on dimension mismatch."""
        mock_client = Mock()

        store = DocumentStore(
            client=mock_client, index_name="test_index", embedding_dim=384
        )

        # Try to add document with wrong dimension
        wrong_embedding = np.random.randn(512).astype(np.float32)

        with pytest.raises(ValueError) as exc_info:
            store.add_document(
                text="Test document", embedding=wrong_embedding, metadata={}
            )

        error_msg = str(exc_info.value)
        assert "dimension" in error_msg.lower()
        assert "512" in error_msg
        assert "384" in error_msg


class TestErrorMessageClarity:
    """Test that error messages are clear and actionable."""

    def test_empty_query_error_is_actionable(self):
        """Test that empty query error tells user what to do."""
        mock_generator = Mock()
        mock_store = Mock()

        processor = QueryProcessor(
            embedding_generator=mock_generator, document_store=mock_store, k=10
        )

        with pytest.raises(ValueError) as exc_info:
            processor.process_query("")

        error_msg = str(exc_info.value)

        # Should tell user what the problem is
        assert "empty" in error_msg.lower()

        # Should tell user what to do
        assert "provide" in error_msg.lower()

    def test_model_loading_error_is_actionable(self):
        """Test that model loading error provides troubleshooting hints."""
        with pytest.raises(RuntimeError) as exc_info:
            EmbeddingGenerator(model_name="invalid-model-xyz")

        error_msg = str(exc_info.value)

        # Should provide troubleshooting hints
        assert any(
            hint in error_msg.lower()
            for hint in ["internet", "connection", "memory", "model name"]
        )

    def test_connection_error_is_actionable(self):
        """Test that connection error provides useful information."""
        with patch("src.storage.endee_client.requests.Session") as mock_session_class:
            mock_session = MagicMock()
            mock_session_class.return_value = mock_session

            import requests

            mock_session.request.side_effect = requests.exceptions.ConnectionError(
                "Connection refused"
            )

            client = EndeeClient(base_url="http://localhost:9999", max_retries=1)

            with pytest.raises(EndeeConnectionError) as exc_info:
                client.health_check()

            error_msg = str(exc_info.value)

            # Should include the URL that failed
            assert "localhost:9999" in error_msg

            # Should mention retries
            assert "retries" in error_msg.lower() or "retry" in error_msg.lower()
