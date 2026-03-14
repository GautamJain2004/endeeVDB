"""Unit tests for configuration management."""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

from src.config import ConfigurationManager, SystemConfig


class TestSystemConfig:
    """Tests for SystemConfig data model."""

    def test_valid_config(self):
        """Test that valid configuration passes validation."""
        config = SystemConfig(
            embedding_model="all-MiniLM-L6-v2",
            embedding_dimension=384,
            default_k=10,
            max_k=100,
            db_path="./data/endee.db",
            index_name="semantic_search",
            log_level="INFO",
            log_file="./logs/system.log",
        )
        assert config.validate() is True

    def test_invalid_embedding_dimension_too_low(self):
        """Test that embedding dimension below 384 raises ValueError."""
        config = SystemConfig(
            embedding_model="all-MiniLM-L6-v2",
            embedding_dimension=100,  # Too low
            default_k=10,
            max_k=100,
            db_path="./data/endee.db",
            index_name="semantic_search",
            log_level="INFO",
            log_file="./logs/system.log",
        )
        with pytest.raises(ValueError, match="Invalid embedding dimension"):
            config.validate()

    def test_invalid_embedding_dimension_too_high(self):
        """Test that embedding dimension above 1536 raises ValueError."""
        config = SystemConfig(
            embedding_model="all-MiniLM-L6-v2",
            embedding_dimension=2000,  # Too high
            default_k=10,
            max_k=100,
            db_path="./data/endee.db",
            index_name="semantic_search",
            log_level="INFO",
            log_file="./logs/system.log",
        )
        with pytest.raises(ValueError, match="Invalid embedding dimension"):
            config.validate()

    def test_invalid_default_k_too_low(self):
        """Test that default_k below 1 raises ValueError."""
        config = SystemConfig(
            embedding_model="all-MiniLM-L6-v2",
            embedding_dimension=384,
            default_k=0,  # Too low
            max_k=100,
            db_path="./data/endee.db",
            index_name="semantic_search",
            log_level="INFO",
            log_file="./logs/system.log",
        )
        with pytest.raises(ValueError, match="Invalid default_k"):
            config.validate()

    def test_invalid_default_k_too_high(self):
        """Test that default_k above 100 raises ValueError."""
        config = SystemConfig(
            embedding_model="all-MiniLM-L6-v2",
            embedding_dimension=384,
            default_k=150,  # Too high
            max_k=100,
            db_path="./data/endee.db",
            index_name="semantic_search",
            log_level="INFO",
            log_file="./logs/system.log",
        )
        with pytest.raises(ValueError, match="Invalid default_k"):
            config.validate()

    def test_invalid_max_k_too_low(self):
        """Test that max_k below 1 raises ValueError."""
        config = SystemConfig(
            embedding_model="all-MiniLM-L6-v2",
            embedding_dimension=384,
            default_k=10,
            max_k=0,  # Too low
            db_path="./data/endee.db",
            index_name="semantic_search",
            log_level="INFO",
            log_file="./logs/system.log",
        )
        with pytest.raises(ValueError, match="Invalid max_k"):
            config.validate()

    def test_invalid_max_k_too_high(self):
        """Test that max_k above 100 raises ValueError."""
        config = SystemConfig(
            embedding_model="all-MiniLM-L6-v2",
            embedding_dimension=384,
            default_k=10,
            max_k=150,  # Too high
            db_path="./data/endee.db",
            index_name="semantic_search",
            log_level="INFO",
            log_file="./logs/system.log",
        )
        with pytest.raises(ValueError, match="Invalid max_k"):
            config.validate()

    def test_default_k_greater_than_max_k(self):
        """Test that default_k > max_k raises ValueError."""
        config = SystemConfig(
            embedding_model="all-MiniLM-L6-v2",
            embedding_dimension=384,
            default_k=50,
            max_k=30,  # Less than default_k
            db_path="./data/endee.db",
            index_name="semantic_search",
            log_level="INFO",
            log_file="./logs/system.log",
        )
        with pytest.raises(
            ValueError, match="default_k.*cannot be greater than.*max_k"
        ):
            config.validate()

    def test_invalid_log_level(self):
        """Test that invalid log level raises ValueError."""
        config = SystemConfig(
            embedding_model="all-MiniLM-L6-v2",
            embedding_dimension=384,
            default_k=10,
            max_k=100,
            db_path="./data/endee.db",
            index_name="semantic_search",
            log_level="INVALID",  # Invalid level
            log_file="./logs/system.log",
        )
        with pytest.raises(ValueError, match="Invalid log level"):
            config.validate()

    def test_empty_embedding_model(self):
        """Test that empty embedding_model raises ValueError."""
        config = SystemConfig(
            embedding_model="",  # Empty
            embedding_dimension=384,
            default_k=10,
            max_k=100,
            db_path="./data/endee.db",
            index_name="semantic_search",
            log_level="INFO",
            log_file="./logs/system.log",
        )
        with pytest.raises(ValueError, match="embedding_model cannot be empty"):
            config.validate()

    def test_to_dict(self):
        """Test conversion to dictionary format."""
        config = SystemConfig(
            embedding_model="all-MiniLM-L6-v2",
            embedding_dimension=384,
            default_k=10,
            max_k=100,
            db_path="./data/endee.db",
            index_name="semantic_search",
            log_level="INFO",
            log_file="./logs/system.log",
        )

        result = config.to_dict()

        assert result["embedding"]["model_name"] == "all-MiniLM-L6-v2"
        assert result["embedding"]["dimension"] == 384
        assert result["search"]["default_k"] == 10
        assert result["search"]["max_k"] == 100
        assert result["endee"]["db_path"] == "./data/endee.db"
        assert result["endee"]["index_name"] == "semantic_search"
        assert result["logging"]["level"] == "INFO"
        assert result["logging"]["file"] == "./logs/system.log"


class TestConfigurationManager:
    """Tests for ConfigurationManager."""

    def test_load_from_file(self, tmp_path):
        """Test loading configuration from YAML file."""
        config_file = tmp_path / "config.yaml"
        config_data = {
            "embedding": {"model_name": "test-model", "dimension": 512},
            "search": {"default_k": 20, "max_k": 50},
            "endee": {"db_path": "./test.db", "index_name": "test_index"},
            "logging": {"level": "DEBUG", "file": "./test.log"},
        }

        with open(config_file, "w") as f:
            yaml.dump(config_data, f)

        manager = ConfigurationManager(str(config_file))

        assert manager.embedding_model == "test-model"
        assert manager.embedding_dimension == 512
        assert manager.search_k == 20
        assert manager.max_k == 50
        assert manager.endee_config["db_path"] == "./test.db"
        assert manager.endee_config["index_name"] == "test_index"
        assert manager.log_level == "DEBUG"
        assert manager.log_file == "./test.log"

    def test_load_with_defaults(self, tmp_path):
        """Test that missing parameters use default values."""
        config_file = tmp_path / "config.yaml"
        # Only specify some parameters
        config_data = {"embedding": {"model_name": "custom-model"}}

        with open(config_file, "w") as f:
            yaml.dump(config_data, f)

        manager = ConfigurationManager(str(config_file))

        # Custom value
        assert manager.embedding_model == "custom-model"

        # Default values
        assert manager.embedding_dimension == 384
        assert manager.search_k == 10
        assert manager.max_k == 100
        assert manager.endee_config["db_path"] == "./data/endee.db"
        assert manager.log_level == "INFO"

    def test_load_nonexistent_file_uses_defaults(self):
        """Test that nonexistent file uses all default values."""
        manager = ConfigurationManager("nonexistent.yaml")

        assert manager.embedding_model == "all-MiniLM-L6-v2"
        assert manager.embedding_dimension == 384
        assert manager.search_k == 10
        assert manager.max_k == 100
        assert manager.endee_config["db_path"] == "./data/endee.db"
        assert manager.log_level == "INFO"

    def test_get_method_with_dot_notation(self, tmp_path):
        """Test get method with dot notation for nested keys."""
        config_file = tmp_path / "config.yaml"
        config_data = {"embedding": {"model_name": "test-model", "dimension": 512}}

        with open(config_file, "w") as f:
            yaml.dump(config_data, f)

        manager = ConfigurationManager(str(config_file))

        assert manager.get("embedding.model_name") == "test-model"
        assert manager.get("embedding.dimension") == 512
        assert manager.get("nonexistent.key", "default") == "default"

    def test_invalid_yaml_raises_error(self, tmp_path):
        """Test that invalid YAML raises ValueError."""
        config_file = tmp_path / "config.yaml"

        with open(config_file, "w") as f:
            f.write("invalid: yaml: content: [")

        with pytest.raises(ValueError, match="Invalid YAML"):
            ConfigurationManager(str(config_file))

    def test_from_dict(self):
        """Test creating ConfigurationManager from dictionary."""
        config_dict = {
            "embedding": {"model_name": "dict-model", "dimension": 768},
            "search": {"default_k": 15, "max_k": 75},
            "endee": {"db_path": "./dict.db", "index_name": "dict_index"},
            "logging": {"level": "WARNING", "file": "./dict.log"},
        }

        manager = ConfigurationManager.from_dict(config_dict)

        assert manager.embedding_model == "dict-model"
        assert manager.embedding_dimension == 768
        assert manager.search_k == 15
        assert manager.max_k == 75
