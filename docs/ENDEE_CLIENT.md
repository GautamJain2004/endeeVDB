# Endee Client Integration

This document describes the Endee vector database client wrapper implementation for the semantic search system.

## Overview

The `EndeeClient` class provides a Python interface to interact with the Endee vector database via its HTTP API. It handles connection management, automatic retry logic with exponential backoff, and provides methods for all core vector database operations.

## Architecture

```
┌─────────────────────────────────────────┐
│         Python Application              │
│  (Document Store, Query Processor)      │
└──────────────┬──────────────────────────┘
               │
               │ HTTP API
               │
┌──────────────▼──────────────────────────┐
│         EndeeClient Wrapper             │
│  - Connection Management                │
│  - Retry Logic (Exponential Backoff)    │
│  - Request/Response Handling            │
└──────────────┬──────────────────────────┘
               │
               │ REST API
               │
┌──────────────▼──────────────────────────┐
│         Endee Server (C++)              │
│  - HNSW Index                           │
│  - Vector Storage                       │
│  - Similarity Search                    │
└─────────────────────────────────────────┘
```

## Features

### 1. Connection Management

- Configurable base URL and authentication token
- Session-based HTTP connections for connection pooling
- Automatic header management for authentication
- Configurable timeout settings

### 2. Retry Logic with Exponential Backoff

The client implements robust retry logic for connection failures:

- **Attempt 1**: Immediate (no delay)
- **Attempt 2**: 1 second delay (2^0)
- **Attempt 3**: 2 seconds delay (2^1)
- **Attempt 4**: 4 seconds delay (2^2)

**Important**: 4xx client errors are NOT retried, only connection and server errors (5xx).

### 3. HNSW Index Configuration

The client supports full configuration of HNSW (Hierarchical Navigable Small World) indexes:

- **M parameter**: Number of connections per layer (default: 16)
  - Higher values = better recall, more memory
  - Recommended range: 8-64
  
- **ef_construction**: Size of dynamic candidate list during construction (default: 200)
  - Higher values = better index quality, slower construction
  - Recommended range: 100-500

- **Distance metrics**: 
  - `cosine`: Cosine similarity (default)
  - `l2`: Euclidean distance
  - `ip`: Inner product

- **Quantization precision**:
  - `FLOAT32`: Full precision (default)
  - `FLOAT16`: Half precision
  - `INT16`: 16-bit integer quantization
  - `INT8`: 8-bit integer quantization
  - `BINARY`: Binary quantization

## Usage

### Basic Connection

```python
from src.storage.endee_client import EndeeClient

# Connect to local Endee server
client = EndeeClient(
    base_url="http://localhost:8080",
    max_retries=3,
    timeout=30
)

# Check server health
if client.health_check():
    print("Server is healthy!")
```

### With Authentication

```python
client = EndeeClient(
    base_url="http://localhost:8080",
    auth_token="your_secret_token",
    max_retries=3
)
```

### Creating an Index

```python
# Create index with default HNSW parameters (M=16, ef_construction=200)
client.create_index(
    name="semantic_search",
    dimension=384,  # For all-MiniLM-L6-v2 embeddings
    space_type="cosine"
)

# Create index with custom HNSW parameters
client.create_index(
    name="high_recall_index",
    dimension=768,
    space_type="cosine",
    m=32,  # More connections for better recall
    ef_construction=400,  # Higher quality construction
    precision="INT8"  # Use quantization for memory efficiency
)
```

### Inserting Vectors

```python
import numpy as np

# Insert vectors with metadata
vectors = [
    {
        "id": "doc1",
        "vector": np.random.randn(384).astype(np.float32),
        "meta": {
            "title": "Introduction to ML",
            "category": "technology"
        }
    },
    {
        "id": "doc2",
        "vector": np.random.randn(384).astype(np.float32),
        "meta": {
            "title": "Deep Learning Guide",
            "category": "technology"
        }
    }
]

client.upsert_vectors("semantic_search", vectors)
```

### Querying for Similar Vectors

```python
# Simple query
query_vector = np.random.randn(384).astype(np.float32)
results = client.query(
    index_name="semantic_search",
    vector=query_vector,
    top_k=10
)

for result in results:
    print(f"ID: {result['id']}, Score: {result['score']}")
    print(f"Title: {result['meta']['title']}")

# Query with filters
results = client.query(
    index_name="semantic_search",
    vector=query_vector,
    top_k=5,
    filters={"category": {"$eq": "technology"}}
)
```

### Index Management

```python
# List all indexes
indexes = client.list_indexes()
for idx in indexes:
    print(f"Index: {idx['name']}, Dimension: {idx['dimension']}")

# Get index information
info = client.get_index_info("semantic_search")
print(f"Vector count: {info['count']}")

# Delete an index
client.delete_index("old_index")
```

### Context Manager

```python
# Automatically close connection on exit
with EndeeClient() as client:
    client.create_index("temp_index", dimension=384)
    # ... do work ...
# Connection automatically closed
```

## Error Handling

### Connection Errors

```python
from src.storage.endee_client import EndeeConnectionError

try:
    client = EndeeClient(max_retries=3)
    client.health_check()
except EndeeConnectionError as e:
    print(f"Failed to connect after retries: {e}")
    # Handle connection failure
```

### HTTP Errors

```python
import requests

try:
    client.create_index("duplicate_name", dimension=384)
except requests.exceptions.HTTPError as e:
    if e.response.status_code == 409:
        print("Index already exists")
    else:
        print(f"HTTP error: {e}")
```

## Configuration

### Requirements 4.1, 4.2, 4.6 Implementation

The EndeeClient satisfies the following requirements:

**Requirement 4.1**: Initialize Endee database instance with appropriate configuration
- ✓ Configurable base URL, authentication, timeout
- ✓ Session-based connection management

**Requirement 4.2**: Create Vector_Index with dimensions matching embedding model
- ✓ `create_index()` method with dimension parameter
- ✓ HNSW configuration (M=16, ef_construction=200)
- ✓ Cosine similarity distance metric

**Requirement 4.6**: Handle connection errors and retry up to 3 times with exponential backoff
- ✓ Automatic retry logic with exponential backoff (1s, 2s, 4s)
- ✓ Configurable max_retries parameter
- ✓ Detailed error logging
- ✓ EndeeConnectionError exception for failed connections

## Performance Considerations

### Connection Pooling

The client uses `requests.Session` for connection pooling, which reuses TCP connections across multiple requests for better performance.

### Batch Operations

For inserting multiple vectors, use `upsert_vectors()` with a list of vectors rather than calling it multiple times. This reduces network overhead.

```python
# Good: Single batch insert
client.upsert_vectors("index", [vec1, vec2, vec3, ...])

# Bad: Multiple individual inserts
for vec in vectors:
    client.upsert_vectors("index", [vec])  # Inefficient!
```

### Numpy Array Conversion

The client automatically converts numpy arrays to lists for JSON serialization. This happens transparently:

```python
# Both work the same way
client.upsert_vectors("index", [{"id": "1", "vector": np.array([...])}])
client.upsert_vectors("index", [{"id": "1", "vector": [0.1, 0.2, ...]}])
```

## Testing

The client includes comprehensive unit tests covering:

- Initialization and configuration
- Retry logic with exponential backoff
- Health checks
- Index operations (create, list, get info, delete)
- Vector operations (upsert, query, get, delete)
- Context manager functionality
- Error handling

Run tests:

```bash
pytest tests/unit/test_endee_client.py -v
```

## Example

See `examples/endee_client_example.py` for a complete working example demonstrating:

1. Server health check
2. Index creation with HNSW configuration
3. Vector insertion with metadata
4. Similarity search
5. Filtered queries
6. Error handling

Run the example:

```bash
# Start Endee server first
docker run --ulimit nofile=100000:100000 -p 8080:8080 -v ./endee-data:/data endeeio/endee-server:latest

# Run example
python examples/endee_client_example.py
```

## API Reference

### EndeeClient

#### Constructor

```python
EndeeClient(
    base_url: str = "http://localhost:8080",
    auth_token: Optional[str] = None,
    max_retries: int = 3,
    timeout: int = 30
)
```

#### Methods

- `health_check() -> bool`: Check server health
- `create_index(name, dimension, space_type, m, ef_construction, precision) -> Dict`: Create HNSW index
- `list_indexes() -> List[Dict]`: List all indexes
- `get_index_info(name) -> Dict`: Get index information
- `delete_index(name) -> Dict`: Delete an index
- `upsert_vectors(index_name, vectors) -> Dict`: Insert/update vectors
- `query(index_name, vector, top_k, filters) -> List[Dict]`: Search for similar vectors
- `get_vector(index_name, vector_id) -> Optional[Dict]`: Retrieve vector by ID
- `delete_vectors(index_name, vector_ids) -> Dict`: Delete vectors
- `close()`: Close HTTP session

### Exceptions

- `EndeeConnectionError`: Raised when connection fails after all retries

## References

- [Endee Documentation](https://docs.endee.io/)
- [Endee GitHub Repository](https://github.com/endee-io/endee)
- [HNSW Algorithm Paper](https://arxiv.org/abs/1603.09320)
