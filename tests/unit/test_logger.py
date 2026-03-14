"""Unit tests for logging infrastructure."""

import logging
from pathlib import Path
import pytest
from utils.logger import setup_logging, get_logger, log_with_context, ContextFormatter


def test_setup_logging_console_only(capsys):
    """Test logging setup with console output only."""
    setup_logging(log_level="INFO")
    logger = get_logger("TestComponent")

    logger.info("Test message")

    captured = capsys.readouterr()
    assert "Test message" in captured.out
    assert "[INFO]" in captured.out
    assert "[TestComponent]" in captured.out


def test_setup_logging_with_file(tmp_path):
    """Test logging setup with file output."""
    log_file = tmp_path / "test.log"
    setup_logging(log_level="DEBUG", log_file=str(log_file))

    logger = get_logger("TestComponent")
    logger.debug("Debug message")
    logger.info("Info message")

    # Verify log file was created and contains messages
    assert log_file.exists()
    log_content = log_file.read_text()
    assert "Debug message" in log_content
    assert "Info message" in log_content


def test_get_logger():
    """Test getting a logger instance."""
    logger = get_logger("TestComponent")
    assert logger.name == "endee_ai.TestComponent"
    assert isinstance(logger, logging.Logger)


def test_log_with_context(capsys):
    """Test logging with context information."""
    setup_logging(log_level="INFO")
    logger = get_logger("TestComponent")

    context = {"user_id": "123", "action": "search"}

    log_with_context(logger, "info", "User performed action", context)

    captured = capsys.readouterr()
    assert "User performed action" in captured.out
    assert "user_id=123" in captured.out
    assert "action=search" in captured.out


def test_context_formatter_basic():
    """Test ContextFormatter with basic message."""
    formatter = ContextFormatter()
    record = logging.LogRecord(
        name="endee_ai.TestComponent",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg="Test message",
        args=(),
        exc_info=None,
    )

    formatted = formatter.format(record)
    assert "[INFO]" in formatted
    assert "[TestComponent]" in formatted
    assert "Test message" in formatted


def test_context_formatter_with_context():
    """Test ContextFormatter with context information."""
    formatter = ContextFormatter()
    record = logging.LogRecord(
        name="endee_ai.TestComponent",
        level=logging.ERROR,
        pathname="",
        lineno=0,
        msg="Error occurred",
        args=(),
        exc_info=None,
    )
    record.context = {"error_code": "E001", "retry_count": 3}

    formatted = formatter.format(record)
    assert "[ERROR]" in formatted
    assert "Error occurred" in formatted
    assert "Context:" in formatted
    assert "error_code=E001" in formatted
    assert "retry_count=3" in formatted


def test_logging_levels():
    """Test different logging levels."""
    setup_logging(log_level="DEBUG")
    logger = get_logger("TestComponent")

    # All these should work without errors
    logger.debug("Debug message")
    logger.info("Info message")
    logger.warning("Warning message")
    logger.error("Error message")
    logger.critical("Critical message")


def test_log_file_directory_creation(tmp_path):
    """Test that log directory is created if it doesn't exist."""
    log_file = tmp_path / "logs" / "nested" / "test.log"
    setup_logging(log_level="INFO", log_file=str(log_file))

    logger = get_logger("TestComponent")
    logger.info("Test message")

    # Verify directory and file were created
    assert log_file.parent.exists()
    assert log_file.exists()
