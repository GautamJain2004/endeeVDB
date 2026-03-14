"""Logging infrastructure with timestamp and context formatting."""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any


class ContextFormatter(logging.Formatter):
    """Custom formatter that includes timestamp and context information.

    This formatter enhances log records with:
    - Timestamp in YYYY-MM-DD HH:MM:SS format
    - Component name extracted from logger name
    - Optional context dictionary for structured logging
    - Exception traceback if present
    """

    def format(self, record: logging.LogRecord) -> str:
        """Format log record with timestamp and context.

        Creates a formatted log string with timestamp, log level, component name,
        message, optional context, and exception information if present.

        Args:
            record: Log record to format

        Returns:
            Formatted log string with all relevant information
        """
        # Add timestamp in human-readable format
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Get component name from logger name (last part after dots)
        # e.g., "endee_ai.DocumentStore" -> "DocumentStore"
        component = record.name.split(".")[-1] if "." in record.name else record.name

        # Build base message with timestamp, level, component, and message
        base_msg = (
            f"[{timestamp}] [{record.levelname}] [{component}] {record.getMessage()}"
        )

        # Add context if available (structured logging support)
        # Context is added as a dictionary in the extra parameter
        if hasattr(record, "context") and record.context:
            context_str = ", ".join(f"{k}={v}" for k, v in record.context.items())
            base_msg += f"\nContext: {{{context_str}}}"

        # Add exception info if present (for error logging)
        if record.exc_info:
            base_msg += f"\n{self.formatException(record.exc_info)}"

        return base_msg


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Set up logging infrastructure for the application.

    Configures the root logger with console and optional file handlers.
    Uses the custom ContextFormatter for enhanced log formatting with
    timestamps and structured context information.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file. If None, logs only to console.
                  Parent directories are created automatically if needed.
    """
    # Create logs directory if log_file is specified
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

    # Create formatter with timestamp and context support
    formatter = ContextFormatter()

    # Set up root logger with specified level
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))

    # Remove existing handlers to avoid duplicate logs
    root_logger.handlers.clear()

    # Console handler - outputs to stdout
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler if specified - outputs to log file
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance for a specific component.

    Args:
        name: Name of the component (e.g., 'DocumentStore', 'QueryProcessor')

    Returns:
        Logger instance
    """
    return logging.getLogger(f"endee_ai.{name}")


def log_with_context(
    logger: logging.Logger,
    level: str,
    message: str,
    context: Optional[Dict[str, Any]] = None,
) -> None:
    """Log a message with optional context information.

    This function provides structured logging by attaching context dictionaries
    to log records. The context is formatted by ContextFormatter for readable output.

    Args:
        logger: Logger instance to use for logging
        level: Log level (debug, info, warning, error, critical) - case insensitive
        message: Log message text
        context: Optional dictionary of context information (e.g., {"user_id": 123, "action": "login"})

    Example:
        >>> log_with_context(logger, "info", "User logged in", {"user_id": 123, "ip": "192.168.1.1"})
    """
    # Get the appropriate logging function based on level
    log_func = getattr(logger, level.lower())

    if context:
        # Create a LogRecord with context attached as extra data
        # The ContextFormatter will extract and format this context
        extra = {"context": context}
        log_func(message, extra=extra)
    else:
        # Simple log without context
        log_func(message)
