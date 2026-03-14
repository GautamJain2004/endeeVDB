# Module Structure Documentation

## Overview

This document describes the organization of the Endee AI Semantic Search System codebase. The project follows Python best practices with a clear module structure, consistent naming conventions, and proper exports.

## Directory Structure

```
src/
├── __init__.py              # Main package initialization
├── config/                  # Configuration management
│   ├── __init__.py         # Exports: ConfigurationManager, SystemConfig
│   ├── manager.py          # ConfigurationManager class
│   └── models.py           # SystemConfig dataclass
├── embedding/              # Embedding generation
│   ├── __init__.py         # Exports: EmbeddingGenerator
│   └── generator.py        # EmbeddingGenerator class
├── query/                  # Query processing
│   ├── __init__.py         # Exports: QueryProcessor
│   └── query_processor.py  # QueryProcessor class
├── repository/             # GitHub repository management
│   ├── __init__.py         # Exports: RepositoryManager
│   └── repository_manager.py  # RepositoryManager class
├── storage/                # Document storage and retrieval
│   ├── __init__.py         # Exports: DocumentStore, Document, SearchResult, EndeeClient, EndeeConnectionError
│   ├── document_store.py   # DocumentStore class
│   ├── endee_client.py     # EndeeClient class and EndeeConnectionError
│   └── models.py           # Document and SearchResult dataclasses
└── utils/                  # Utility functions
    ├── __init__.py         # Exports: setup_logging, get_logger, log_with_context
    └── logger.py           # Logging infrastructure
```

## Module Descriptions

### config
**Purpose**: Configuration management for the system

**Exports**:
- `ConfigurationManager`: Loads and manages system configuration from YAML files
- `SystemConfig`: Dataclass representing system configuration

**Key Features**:
- YAML configuration file loading
- Default value handling
- Configuration validation
- Type-safe configuration access

### embedding
**Purpose**: Text embedding generation using sentence-transformers

**Exports**:
- `EmbeddingGenerator`: Converts text into vector embeddings

**Key Features**:
- Pre-trained model loading (all-MiniLM-L6-v2)
- Single and batch embedding generation
- GPU acceleration support
- Configurable embedding dimensions (384-1536)

### query
**Purpose**: Search query processing and result ranking

**Exports**:
- `QueryProcessor`: Handles search queries and returns ranked results

**Key Features**:
- Query validation
- Embedding-based similarity search
- Configurable result count (K parameter)
- Result ranking by similarity score

### repository
**Purpose**: GitHub repository operations

**Exports**:
- `RepositoryManager`: Manages GitHub operations for Endee repository

**Key Features**:
- Repository starring
- Repository forking
- Repository cloning
- GitHub API integration

### storage
**Purpose**: Document storage and retrieval using Endee vector database

**Exports**:
- `DocumentStore`: Main interface for document operations
- `Document`: Dataclass representing a document
- `SearchResult`: Dataclass representing a search result
- `EndeeClient`: Low-level Endee API client
- `EndeeConnectionError`: Exception for connection failures

**Key Features**:
- Document CRUD operations
- Batch insertion
- Similarity search
- Index persistence and loading
- Unique ID generation
- Exponential backoff retry logic

### utils
**Purpose**: Utility functions and logging infrastructure

**Exports**:
- `setup_logging`: Initialize logging system
- `get_logger`: Get a logger instance for a component
- `log_with_context`: Log messages with structured context

**Key Features**:
- Timestamp formatting
- Context-aware logging
- File and console output
- Configurable log levels

## Naming Conventions

The codebase follows consistent Python naming conventions:

### Classes
- **PascalCase**: `ConfigurationManager`, `EmbeddingGenerator`, `DocumentStore`, `QueryProcessor`, `RepositoryManager`, `EndeeClient`
- **Dataclasses**: `SystemConfig`, `Document`, `SearchResult`
- **Exceptions**: `EndeeConnectionError`

### Functions and Methods
- **snake_case**: `setup_logging()`, `get_logger()`, `generate_embedding()`, `add_document()`, `search_similar()`

### Variables
- **snake_case**: `embedding_dim`, `doc_id`, `query_embedding`, `search_results`
- **Constants**: `DEFAULTS` (UPPER_CASE in ConfigurationManager)

### Files and Directories
- **snake_case**: `document_store.py`, `query_processor.py`, `repository_manager.py`, `endee_client.py`

### Private Members
- **Leading underscore**: `_documents`, `_generate_unique_id()`, `_make_request()`

## Import Patterns

### Within the Package
Modules use relative imports to reference other modules:

```python
# From embedding/generator.py
from ..utils.logger import get_logger, log_with_context

# From query/query_processor.py
from ..embedding.generator import EmbeddingGenerator
from ..storage.document_store import DocumentStore
from ..storage.models import SearchResult
```

### From External Code
External code imports from the package using absolute imports:

```python
# Import from submodules
from src.config import ConfigurationManager, SystemConfig
from src.embedding import EmbeddingGenerator
from src.storage import DocumentStore, Document, SearchResult
from src.query import QueryProcessor
from src.repository import RepositoryManager
from src.utils import setup_logging, get_logger
```

## __init__.py Files

Each module has an `__init__.py` file that:
1. Provides a docstring describing the module
2. Imports the main classes/functions from submodules
3. Defines `__all__` to explicitly list public exports

Example from `src/storage/__init__.py`:
```python
"""Document storage and retrieval module."""

from .endee_client import EndeeClient, EndeeConnectionError
from .models import Document, SearchResult
from .document_store import DocumentStore

__all__ = [
    "EndeeClient",
    "EndeeConnectionError",
    "Document",
    "SearchResult",
    "DocumentStore"
]
```

## Module Dependencies

```
config/
  └─ (no internal dependencies)

utils/
  └─ (no internal dependencies)

embedding/
  └─ utils/

repository/
  └─ (no internal dependencies)

storage/
  └─ (no internal dependencies between storage modules)

query/
  ├─ embedding/
  └─ storage/
```

## Validation

### Requirements Validated

This module structure satisfies the following requirements:

**Requirement 10.1**: "THE System SHALL organize code into logical modules (embedding, storage, query, configuration)"
- ✅ Code is organized into 6 logical modules: config, embedding, storage, query, repository, utils

**Requirement 10.3**: "THE System SHALL follow consistent naming conventions throughout the codebase"
- ✅ Classes use PascalCase
- ✅ Functions and variables use snake_case
- ✅ Files and directories use snake_case
- ✅ Private members use leading underscore
- ✅ Constants use UPPER_CASE

### Module Organization Checklist

- ✅ Each module has a clear, single responsibility
- ✅ All modules have `__init__.py` files
- ✅ All `__init__.py` files have docstrings
- ✅ All `__init__.py` files define `__all__`
- ✅ Imports are properly organized (relative within package, absolute from outside)
- ✅ No circular dependencies
- ✅ Consistent file naming (snake_case)
- ✅ Consistent class naming (PascalCase)
- ✅ Consistent function naming (snake_case)
- ✅ Consistent variable naming (snake_case)

## Summary

The Endee AI Semantic Search System follows a well-organized module structure with:
- **6 logical modules** with clear responsibilities
- **Consistent naming conventions** throughout
- **Proper exports** via `__init__.py` files
- **Clean dependencies** without circular imports
- **Type hints** for better code clarity
- **Comprehensive documentation** in docstrings

This structure makes the codebase maintainable, extensible, and easy to understand for developers.
