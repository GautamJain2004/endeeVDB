"""Configuration manager for loading and managing system configuration."""

import os
from typing import Any, Dict, Optional

import yaml

from .models import SystemConfig


class ConfigurationManager:
    """Manages system configuration loading and access.

    Loads configuration from YAML files and provides access to configuration
    values with default fallbacks.
    """

    # Default configuration values
    DEFAULTS = {
        "embedding": {"model_name": "all-MiniLM-L6-v2", "dimension": 384},
        "search": {"default_k": 10, "max_k": 100},
        "endee": {"db_path": "./data/endee.db", "index_name": "semantic_search"},
        "logging": {"level": "INFO", "file": "./logs/system.log"},
    }

    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize configuration manager.

        Args:
            config_path: Path to the configuration YAML file

        Raises:
            FileNotFoundError: If config file doesn't exist and no defaults available
            ValueError: If configuration is invalid
        """
        self.config_path = config_path
        self._config_data: Dict[str, Any] = {}
        self._system_config: Optional[SystemConfig] = None

        # Load configuration
        self._load_config()

        # Create SystemConfig instance
        self._system_config = self._create_system_config()

        # Validate configuration
        self._system_config.validate()

    def _load_config(self) -> None:
        """Load configuration from YAML file with defaults fallback."""
        # Start with defaults
        self._config_data = self._deep_copy_dict(self.DEFAULTS)

        # Try to load from file
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    file_config = yaml.safe_load(f)

                if file_config:
                    # Merge file config with defaults
                    self._merge_config(self._config_data, file_config)
            except yaml.YAMLError as e:
                raise ValueError(f"Invalid YAML in config file: {e}")
            except Exception as e:
                raise ValueError(f"Error reading config file: {e}")

    def _merge_config(self, base: Dict[str, Any], override: Dict[str, Any]) -> None:
        """Recursively merge override config into base config.

        This method performs a deep merge where nested dictionaries are merged
        recursively rather than replaced entirely. This allows partial overrides
        of configuration sections while preserving unspecified defaults.

        Args:
            base: Base configuration dictionary (modified in place)
            override: Override configuration dictionary
        """
        for key, value in override.items():
            # Check if both base and override have dict values for this key
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                # Recursively merge nested dictionaries to preserve defaults
                self._merge_config(base[key], value)
            else:
                # For non-dict values or new keys, override completely
                base[key] = value

    def _deep_copy_dict(self, d: Dict[str, Any]) -> Dict[str, Any]:
        """Create a deep copy of a dictionary.

        This manual deep copy implementation avoids issues with copy.deepcopy()
        for configuration dictionaries that may contain non-picklable objects.

        Args:
            d: Dictionary to copy

        Returns:
            Deep copy of the dictionary
        """
        result = {}
        for key, value in d.items():
            if isinstance(value, dict):
                # Recursively copy nested dictionaries
                result[key] = self._deep_copy_dict(value)
            else:
                # For non-dict values, direct assignment is sufficient
                # (assumes immutable values like strings, numbers, etc.)
                result[key] = value
        return result

    def _create_system_config(self) -> SystemConfig:
        """Create SystemConfig instance from loaded configuration.

        Returns:
            SystemConfig instance
        """
        return SystemConfig(
            embedding_model=self._config_data["embedding"]["model_name"],
            embedding_dimension=self._config_data["embedding"]["dimension"],
            default_k=self._config_data["search"]["default_k"],
            max_k=self._config_data["search"]["max_k"],
            db_path=self._config_data["endee"]["db_path"],
            index_name=self._config_data["endee"]["index_name"],
            log_level=self._config_data["logging"]["level"],
            log_file=self._config_data["logging"]["file"],
        )

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key path.

        Supports nested keys using dot notation (e.g., "embedding.model_name").
        This allows accessing deeply nested configuration values with a simple
        string path rather than multiple dictionary lookups.

        Args:
            key: Configuration key (supports dot notation for nested keys)
            default: Default value if key not found

        Returns:
            Configuration value or default

        Example:
            >>> config.get("embedding.model_name")  # Returns "all-MiniLM-L6-v2"
            >>> config.get("nonexistent.key", "fallback")  # Returns "fallback"
        """
        # Split the key path by dots to handle nested access
        keys = key.split(".")
        value = self._config_data

        # Traverse the nested dictionary structure
        for k in keys:
            if isinstance(value, dict) and k in value:
                # Move deeper into the nested structure
                value = value[k]
            else:
                # Key not found at this level, return default
                return default

        return value

    @property
    def embedding_model(self) -> str:
        """Get embedding model name."""
        assert self._system_config is not None
        return self._system_config.embedding_model

    @property
    def embedding_dimension(self) -> int:
        """Get embedding dimension."""
        assert self._system_config is not None
        return self._system_config.embedding_dimension

    @property
    def search_k(self) -> int:
        """Get default number of search results."""
        assert self._system_config is not None
        return self._system_config.default_k

    @property
    def max_k(self) -> int:
        """Get maximum number of search results."""
        assert self._system_config is not None
        return self._system_config.max_k

    @property
    def endee_config(self) -> Dict[str, Any]:
        """Get Endee database configuration."""
        assert self._system_config is not None
        return {
            "db_path": self._system_config.db_path,
            "index_name": self._system_config.index_name,
        }

    @property
    def log_level(self) -> str:
        """Get logging level."""
        assert self._system_config is not None
        return self._system_config.log_level

    @property
    def log_file(self) -> str:
        """Get log file path."""
        assert self._system_config is not None
        return self._system_config.log_file

    @property
    def config(self) -> SystemConfig:
        """Get the SystemConfig instance."""
        assert self._system_config is not None
        return self._system_config

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ConfigurationManager":
        """Create ConfigurationManager from a dictionary.

        Useful for testing and programmatic configuration.

        Args:
            config_dict: Configuration dictionary

        Returns:
            ConfigurationManager instance
        """
        # Create a temporary YAML file
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_dict, f)
            temp_path = f.name

        try:
            manager = cls(temp_path)
        finally:
            # Clean up temporary file
            os.unlink(temp_path)

        return manager
