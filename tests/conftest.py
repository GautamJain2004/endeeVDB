"""Shared pytest fixtures and configuration."""

import pytest
from pathlib import Path
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture
def temp_data_dir(tmp_path):
    """Create a temporary data directory for tests.

    Args:
        tmp_path: pytest temporary directory fixture

    Returns:
        Path to temporary data directory
    """
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    return data_dir


@pytest.fixture
def temp_config_file(tmp_path):
    """Create a temporary configuration file for tests.

    Args:
        tmp_path: pytest temporary directory fixture

    Returns:
        Path to temporary config file
    """
    config_file = tmp_path / "config.yaml"
    config_content = """
embedding:
  model_name: "all-MiniLM-L6-v2"
  dimension: 384

search:
  default_k: 10
  max_k: 100

endee:
  db_path: "./data/test.db"
  index_name: "test_index"

logging:
  level: "INFO"
  file: "./logs/test.log"
"""
    config_file.write_text(config_content)
    return config_file
