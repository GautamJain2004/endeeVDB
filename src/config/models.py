"""Configuration data models for the Endee AI Semantic Search System."""

from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class SystemConfig:
    """System configuration data model.

    Attributes:
        embedding_model: Name of the embedding model to use
        embedding_dimension: Dimensionality of embeddings (384-1536)
        default_k: Default number of search results to return (1-100)
        max_k: Maximum number of search results allowed (1-100)
        db_path: Path to the Endee database file
        index_name: Name of the vector index
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Path to the log file
    """

    embedding_model: str
    embedding_dimension: int
    default_k: int
    max_k: int
    db_path: str
    index_name: str
    log_level: str
    log_file: str

    def validate(self) -> bool:
        """Validate configuration parameters.

        Returns:
            True if all parameters are valid

        Raises:
            ValueError: If any parameter is invalid
        """
        # Validate embedding dimension
        if not (384 <= self.embedding_dimension <= 1536):
            raise ValueError(
                f"Invalid embedding dimension: {self.embedding_dimension}. "
                f"Must be between 384 and 1536"
            )

        # Validate K values
        if not (1 <= self.default_k <= 100):
            raise ValueError(
                f"Invalid default_k: {self.default_k}. Must be between 1 and 100"
            )

        if not (1 <= self.max_k <= 100):
            raise ValueError(f"Invalid max_k: {self.max_k}. Must be between 1 and 100")

        if self.default_k > self.max_k:
            raise ValueError(
                f"default_k ({self.default_k}) cannot be greater than "
                f"max_k ({self.max_k})"
            )

        # Validate log level
        valid_log_levels = ["DEBUG", "INFO", "WARNING", "ERROR"]
        if self.log_level.upper() not in valid_log_levels:
            raise ValueError(
                f"Invalid log level: {self.log_level}. "
                f"Must be one of {valid_log_levels}"
            )

        # Validate required string fields are not empty
        if not self.embedding_model:
            raise ValueError("embedding_model cannot be empty")

        if not self.db_path:
            raise ValueError("db_path cannot be empty")

        if not self.index_name:
            raise ValueError("index_name cannot be empty")

        if not self.log_file:
            raise ValueError("log_file cannot be empty")

        return True

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary format.

        Returns:
            Dictionary representation of the configuration
        """
        return {
            "embedding": {
                "model_name": self.embedding_model,
                "dimension": self.embedding_dimension,
            },
            "search": {"default_k": self.default_k, "max_k": self.max_k},
            "endee": {"db_path": self.db_path, "index_name": self.index_name},
            "logging": {"level": self.log_level, "file": self.log_file},
        }
