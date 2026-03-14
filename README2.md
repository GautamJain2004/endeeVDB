# Endee AI Semantic Search System - Technical Workflow Guide

## Table of Contents
1. [Project Overview](#project-overview)
2. [What is Semantic Search?](#what-is-semantic-search)
3. [System Architecture](#system-architecture)
4. [Complete Workflow Explanation](#complete-workflow-explanation)
5. [How Endee Vector Database is Used](#how-endee-vector-database-is-used)
6. [Technical Concepts Explained](#technical-concepts-explained)
7. [Data Flow Diagrams](#data-flow-diagrams)

---

## Project Overview

This project is a semantic search system that allows users to search through documents based on meaning rather than exact keyword matches. It uses Endee as the vector database to store and retrieve document embeddings efficiently.

**Real-world example:** If you search for "How do neural networks learn?", the system will find documents about gradient descent, backpropagation, and optimization algorithms—even if those exact words aren't in your query. This is because it understands the semantic meaning (the concept) behind your question.

---

## What is Semantic Search?

### Traditional Keyword Search vs Semantic Search

**Traditional Keyword Search:**
- Looks for exact word matches
- Query: "car" only finds documents with the word "car"
- Misses documents with "automobile", "vehicle", or "sedan"
- Cannot understand context or meaning

**Semantic Search (What This Project Does):**
- Understands the meaning behind words
- Query: "car" finds documents about automobiles, vehicles, transportation
- Understands that "neural networks learn" relates to "gradient descent" and "backpropagation"
- Captures context and relationships between concepts

### How Does It Work?

The system converts text into **vectors** (lists of numbers) that represent the meaning of the text. Similar meanings produce similar vectors. This allows the system to find documents that are conceptually related, not just textually identical.

---

## System Architecture

The system has 5 main components that work together:

### 1. Command Line Interface (CLI)
**What it does:** Provides commands for users to interact with the system

**Available commands:**
- `setup` - Prepares the Endee repository (star, fork, clone)
- `ingest` - Adds documents to the search system
- `search` - Searches for documents using natural language
- `demo` - Runs a demonstration with sample data

### 2. Repository Manager
**What it does:** Handles GitHub operations for the Endee repository

**Operations:**
- Stars the official Endee repository on GitHub
- Forks the repository to your GitHub account
- Clones the forked repository to your local machine

**Why this matters:** The project requirements mandate that you must star, fork, and use the forked version of Endee. This component automates that process.

### 3. Embedding Generator
**What it does:** Converts text into numerical vectors (embeddings)

**Technical details:**
- Uses a pre-trained AI model called "all-MiniLM-L6-v2"
- This model runs **locally on your machine** 
- The model is downloaded once from Hugging Face (a model repository) and cached locally
- After the first download, everything runs offline
- Converts any text into a 384-dimensional vector
- Each dimension captures a different aspect of the text's meaning
- The model is open-source and freely available
- It's a small model (~80MB) that runs efficiently on CPU
- No external service calls = faster, more private, no API costs
- Everything happens on your local machine

**Example:** The text "machine learning" might become a vector like [0.23, -0.45, 0.67, ..., 0.12] with 384 numbers total.

### 4. Document Store
**What it does:** Manages storing and retrieving documents

**Responsibilities:**
- Stores document text and metadata
- Stores document embeddings in Endee
- Retrieves documents by ID
- Searches for similar documents
- Persists the index to disk for later use

### 5. Query Processor
**What it does:** Orchestrates the search process

**Process:**
- Takes a user's search query
- Converts it to an embedding using the Embedding Generator
- Searches for similar embeddings in the Document Store
- Returns ranked results based on similarity

---

## Complete Workflow Explanation

### Workflow 1: Initial Setup

**Step 1: User runs the setup command**
- User executes: `python main.py setup --github-token <token>`

**Step 2: Repository Manager performs GitHub operations**
- Connects to GitHub using the provided authentication token
- Stars the official Endee repository (https://github.com/endee-io/endee)
- Forks the repository to the user's GitHub account
- Clones the forked repository to the local machine at `dependencies/endee/`

**Step 3: System is ready**
- The forked Endee repository is now available locally
- The system can now use Endee as the vector database

**Why this workflow exists:** The project requirements mandate that all candidates must star, fork, and use the forked version of Endee to ensure uniformity and authenticity.

---

### Workflow 2: Document Ingestion (Adding Documents)

**Step 1: User provides documents**
- User runs: `python main.py ingest --file document.txt`
- Or: `python main.py ingest --directory ./documents/`

**Step 2: System reads the document text**
- The CLI reads the file(s) from disk
- Extracts the text content
- Prepares metadata (filename, source, timestamp)

**Step 3: Embedding Generator converts text to vectors**
- The text is sent to the Embedding Generator
- The pre-trained AI model processes the text
- Outputs a 384-dimensional vector that represents the text's meaning
- This vector is called an "embedding"

**Technical explanation - What is an embedding?**
An embedding is a list of numbers that captures the semantic meaning of text. Similar texts produce similar embeddings. For example:
- "dog" and "puppy" have similar embeddings (close in vector space)
- "dog" and "car" have very different embeddings (far apart in vector space)

**Step 4: Document Store saves everything**
- The original text is stored in memory (Python dictionary)
- The embedding vector is sent to Endee Vector Database
- Endee stores the vector in its HNSW index (explained later)
- A unique ID is generated for the document (UUID format)

**Step 5: Confirmation**
- System reports success
- Document count is updated
- User can now search for this document

**What happens behind the scenes in Endee:**
- Endee receives the 384-dimensional vector
- It adds the vector to its HNSW index structure
- The index is optimized for fast similarity search
- Endee can now quickly find vectors similar to any query vector

---

### Workflow 3: Searching for Documents

**Step 1: User submits a search query**
- User runs: `python main.py search "How do neural networks learn?" --k 5`
- The query is natural language (not keywords)
- `--k 5` means "return the top 5 most relevant results"

**Step 2: Query Processor validates the query**
- Checks that the query is not empty
- Checks that K is within valid range (1-100)
- If invalid, returns an error message

**Step 3: Embedding Generator converts query to vector**
- The query text "How do neural networks learn?" is processed
- The AI model generates a 384-dimensional embedding
- This query embedding represents the meaning of the question

**Step 4: Document Store searches Endee for similar vectors**
- The query embedding is sent to Endee Vector Database
- Endee uses its HNSW index to find the K most similar document embeddings
- Similarity is measured using cosine similarity (explained below)

**Technical explanation - Cosine Similarity:**
Cosine similarity measures how similar two vectors are by calculating the angle between them:
- Score of 1.0 = vectors point in exactly the same direction (very similar)
- Score of 0.0 = vectors are perpendicular (unrelated)
- Score of -1.0 = vectors point in opposite directions (opposite meanings)

The system uses cosine similarity because it works well for high-dimensional vectors and captures semantic similarity effectively.

**Step 5: Endee returns similar document IDs and scores**
- Endee searches its HNSW index (very fast, sub-linear time complexity)
- Returns a list of document IDs ranked by similarity score
- Example: [("doc_123", 0.87), ("doc_456", 0.82), ("doc_789", 0.79), ...]

**Step 6: Document Store retrieves full documents**
- For each document ID returned by Endee
- Retrieves the original text and metadata from memory
- Creates SearchResult objects with all information

**Step 7: Query Processor ranks and returns results**
- Results are already sorted by similarity score (highest first)
- Formats the results for display
- Returns to the CLI

**Step 8: CLI displays results to user**
- Shows each result with:
  - Rank (1, 2, 3, ...)
  - Document text (or excerpt)
  - Similarity score (0.0 to 1.0)
  - Metadata (source, filename, etc.)

**Example output:**
```
Search Results for: "How do neural networks learn?"

[1] Score: 0.87 - Document about gradient descent optimization...
[2] Score: 0.82 - Document about backpropagation algorithm...
[3] Score: 0.79 - Document about neural network training...
```

**Why the results are relevant:**
Even though the query doesn't contain the words "gradient descent" or "backpropagation", the system finds these documents because:
- The query embedding captures the concept of "learning"
- The document embeddings capture the concepts of "optimization" and "training"
- These concepts are semantically related in the vector space
- Endee efficiently finds the closest matches

---

### Workflow 4: Demo Workflow (Quick Start)

**Step 1: User runs demo command**
- User executes: `python main.py demo --load-samples`

**Step 2: System loads 60 sample documents**
- Reads all text files from `data/samples/` directory
- 50 documents about AI/ML topics (machine learning, deep learning, NLP, etc.)
- 10 documents about diverse topics (climate change, quantum computing, history, etc.)

**Step 3: Batch ingestion process**
- For each document:
  - Reads the text content
  - Generates embedding (384-dimensional vector)
  - Stores in Endee Vector Database
  - Stores original text in memory
- Shows progress: [1/60] (1.7%) filename.txt ✓

**Step 4: Index is persisted to disk**
- All document data is saved to `data/index_semantic_search.pkl`
- This allows the system to reload documents without re-ingesting
- Saves time on subsequent runs

**Step 5: User can now search**
- System is ready with 60 searchable documents
- User can run search commands
- Example queries are provided in `data/example_queries.md`

**Step 6: Running example queries**
- User can test with pre-defined queries like:
  - "How do neural networks learn and improve their accuracy?"
  - "What techniques help computers understand human language?"
  - "My model memorizes training data instead of generalizing"

**Step 7: System demonstrates semantic understanding**
- Query about "neural networks learning" finds documents about gradient descent
- Query about "computers understanding language" finds NLP documents
- Query about "memorizing training data" finds overfitting documents
- All without exact keyword matches!

---

## How Endee Vector Database is Used

### What is Endee?

Endee is an open-source vector database specifically designed for storing and querying high-dimensional vectors efficiently. It's optimized for AI/ML applications that need fast similarity search.

**Official Repository:** https://github.com/endee-io/endee

### Why Use a Vector Database?

**Problem:** Regular databases (like MySQL or PostgreSQL) are designed for exact matches:
- Find all users where name = "John"
- Find all products where price < 100

**Challenge:** Vector similarity search is different:
- Find all documents whose meaning is similar to this query
- Requires comparing high-dimensional vectors (384 dimensions)
- Needs to be fast even with thousands or millions of vectors

**Solution:** Vector databases like Endee are specifically built for this:
- Optimized data structures for vector storage
- Fast similarity search algorithms
- Efficient indexing for high-dimensional data

### Architecture: Client-Server Model

This project uses a **client-server architecture** with the Endee Python SDK:

```
┌─────────────────────────────────────┐
│   Python Application (Client)       │
│                                     │
│   ┌─────────────────────────────┐  │
│   │  Endee Python SDK           │  │
│   │  (pip install endee)        │  │
│   └──────────┬──────────────────┘  │
│              │ HTTP/REST API       │
└──────────────┼─────────────────────┘
               │
               ▼
┌──────────────────────────────────────┐
│   Endee Server (Docker Container)    │
│                                      │
│   ┌──────────────────────────────┐  │
│   │  Vector Database Engine      │  │
│   │  - HNSW Index                │  │
│   │  - Vector Storage            │  │
│   │  - Similarity Search         │  │
│   └──────────────────────────────┘  │
│                                      │
│   Data persisted to:                 │
│   ./endee-data:/data (Docker volume)│
└──────────────────────────────────────┘
```

**Key Points:**
- **Endee Server** runs in a Docker container on port 8080
- **Python Application** uses the official Endee SDK to communicate with the server
- **Communication** happens via HTTP REST API
- **Data** is persisted in a Docker volume on your host machine

### How This Project Uses Endee

#### 1. Connection and Initialization

**When the system starts:**
```python
from endee import Endee

# Initialize client (connects to http://localhost:8080 by default)
client = Endee()

# For custom URL or authentication:
client = Endee(auth_token="your_token")  # Optional authentication
client.set_base_url("http://localhost:8080/api/v1")  # Custom URL
```

**Connection features:**
- Automatic connection to Endee server
- Health check to verify server is running
- Clear error messages if server is unavailable

**Why retry logic matters:** Network connections can be temporarily unavailable. The SDK handles retries automatically.

#### 2. Index Creation

**What is an index?**
An index is a data structure that organizes data for fast retrieval. Think of it like a book's index—instead of reading every page to find a topic, you look it up in the index.

**Creating an index with the SDK:**
```python
from endee import Precision

client.create_index(
    name="semantic_search",      # Index name
    dimension=384,                # Vector dimensions
    space_type="cosine",          # Similarity metric
    M=16,                         # HNSW connections per node
    ef_con=200,                   # Construction parameter
    precision=Precision.INT16     # Quantization precision
)
```

**Index configuration in this project:**
- **Name:** "semantic_search"
- **Dimensions:** 384 (matches the embedding model output)
- **Distance metric:** Cosine similarity
- **M parameter:** 16 (number of connections per node in the HNSW graph)
- **ef_con:** 200 (size of the dynamic candidate list during construction)
- **Precision:** INT16 (balances accuracy and performance)

**Technical explanation - HNSW Index:**

HNSW is like a multi-level highway system:
- **Bottom layer:** Contains all vectors (like local roads connecting all houses)
- **Middle layers:** Contain subset of vectors (like highways connecting major cities)
- **Top layer:** Contains very few vectors (like interstate highways)

When searching:
1. Start at the top layer (interstate)
2. Navigate to the general area quickly
3. Drop down to middle layers (highways)
4. Refine the search
5. Drop to bottom layer (local roads)
6. Find the exact nearest neighbors

This makes search very fast: O(log n) instead of O(n), where n is the number of vectors.

#### 3. Vector Insertion (Upsert)

**When a document is ingested:**
```python
# Get the index
index = client.get_index(name="semantic_search")

# Upsert vectors (update or insert)
index.upsert([
    {
        "id": "doc1",
        "vector": embedding.tolist(),  # Convert numpy array to list
        "meta": {
            "text": "Document text...",
            "metadata": {"source": "file.txt"},
            "timestamp": "2024-01-15T10:30:00"
        }
    }
])
```

**What happens inside Endee:**
- The new vector is inserted into the bottom layer of the HNSW graph
- Connections are created to nearby vectors (based on similarity)
- The vector may be promoted to higher layers (probabilistically)
- The index structure is updated to maintain search efficiency

**Why this is fast:**
- Endee uses optimized C++ code for vector operations
- HNSW insertion is O(log n) complexity
- Batch operations are supported for efficiency

#### 4. Similarity Search (Query)

**When a user searches:**
```python
# Get the index
index = client.get_index(name="semantic_search")

# Query for similar vectors
results = index.query(
    vector=query_embedding.tolist(),  # Query vector
    top_k=10                          # Number of results
)

# Results format:
# [
#     {
#         "id": "doc1",
#         "similarity": 0.87,  # Cosine similarity score
#         "distance": 0.13,    # Distance (1 - similarity)
#         "meta": {...},       # Document metadata
#         "vector": []         # Empty by default (save bandwidth)
#     },
#     ...
# ]
```

**Search process inside Endee:**

**Step 1: Entry point selection**
- Start at the top layer of the HNSW graph
- Select an entry point (usually a random or designated node)

**Step 2: Greedy search at top layer**
- Navigate the graph by following edges
- Move to neighbors that are closer to the query vector
- Continue until no closer neighbors are found

**Step 3: Drop to next layer**
- Move down one layer in the hierarchy
- Continue greedy search with more nodes available

**Step 4: Repeat until bottom layer**
- Keep dropping layers and refining the search
- At the bottom layer, all vectors are available

**Step 5: Return top K results**
- Maintain a priority queue of the K closest vectors found
- Return their IDs and similarity scores

**Why this is fast:**
- Only explores a small portion of the graph (not all vectors)
- Logarithmic time complexity: O(log n)
- For 10,000 documents, might only check ~100 vectors
- Target: <500ms for queries on 10,000 documents

**Technical explanation - Approximate vs Exact Search:**

HNSW provides **approximate nearest neighbor search**:
- **Exact search:** Compares query to every single vector (slow but perfect)
- **Approximate search:** Uses the graph structure to find very close matches (fast but might miss the absolute closest)

The trade-off is worth it:
- 99%+ accuracy in finding the true nearest neighbors
- 100x-1000x faster than exact search
- Perfect for real-world applications where speed matters

#### 5. Index Persistence

**Server-side persistence (Endee):**
- Endee server automatically persists all index data
- Data stored in Docker volume: `./endee-data:/data`
- Survives container restarts
- No manual save/load required

**Client-side persistence (Application):**
- Document Store saves document metadata to disk
- File: `data/index_semantic_search.pkl` (Python pickle format)
- Contains: document texts, metadata, IDs (but not embeddings)
- Embeddings are stored in Endee server

**When the system starts up:**
1. Connects to Endee server
2. Checks if index exists (via SDK)
3. Loads document metadata from pickle file
4. Ready to search (vectors already in Endee)

**Why this architecture:**
- **Endee handles vectors:** Optimized for vector storage and search
- **Application handles metadata:** Flexible Python data structures
- **Best of both worlds:** Fast vector search + rich metadata

**Technical explanation - Incremental Updates:**

The system supports adding new documents without rebuilding the entire index:
- New documents are simply inserted into the existing HNSW graph
- The graph structure adapts to accommodate new vectors
- No need to re-insert old documents
- This is much faster than rebuilding from scratch

#### 6. Error Handling

**Connection failures:**
- If Endee server is not running, clear error message
- SDK provides helpful error messages
- Application guides user to start the server

**Common errors and solutions:**

**Error:** "Failed to connect to Endee server"
**Solution:** Start the Endee Docker container:
```bash
docker start endee-server
# Or if not created yet:
docker run --ulimit nofile=100000:100000 -p 8080:8080 -v ./endee-data:/data --name endee-server --restart unless-stopped endeeio/endee-server:latest
```

**Error:** "Index not found"
**Solution:** The index will be created automatically on first use

**Error:** "Dimension mismatch"
**Solution:** Ensure query embedding has same dimensions as index (384)

### Endee SDK vs Custom HTTP Client

**Previous approach (custom HTTP client):**
- Manual HTTP requests to Endee API
- Custom error handling and retry logic
- Need to understand API endpoints and payloads
- More code to maintain

**Current approach (official SDK):**
```python
from endee import Endee, Precision

client = Endee()
client.create_index(name="test", dimension=384, space_type="cosine", M=16, ef_con=200, precision=Precision.INT16)
index = client.get_index(name="test")
index.upsert([{"id": "1", "vector": [...], "meta": {...}}])
results = index.query(vector=[...], top_k=10)
```

**Benefits:**
- ✅ Clean, Pythonic API
- ✅ Built-in error handling
- ✅ Type hints and IDE support
- ✅ Maintained by Endee team
- ✅ Automatic retries and connection management
- ✅ Less code to write and maintain

### Key SDK Parameters Explained

**Precision Options:**
- `Precision.FLOAT32` - Full precision (highest accuracy, most memory)
- `Precision.FLOAT16` - Half precision (good balance)
- `Precision.INT16` - Integer quantization (default, good performance)
- `Precision.INT8` - 8-bit quantization (fastest, least memory)
- `Precision.BINARY2` - Binary quantization (extreme compression)

**This project uses INT16** for a good balance of accuracy and performance.

**Space Types:**
- `"cosine"` - Cosine similarity (angle between vectors) - **Used in this project**
- `"l2"` - Euclidean distance (straight-line distance)
- `"ip"` - Inner product (dot product)

**HNSW Parameters:**
- `M` - Connections per node (higher = better accuracy, more memory)
- `ef_con` - Construction parameter (higher = better index quality, slower build)
- `ef_search` - Search parameter (can be tuned at query time for accuracy/speed trade-off)

---

## Technical Concepts Explained

### 1. Vector Embeddings

**What are they?**
Vectors are lists of numbers that represent the meaning of text in a mathematical form that computers can process.

**How are they created?**
- A pre-trained AI model (neural network) processes the text
- The model runs **locally on your computer** (no API calls, no internet needed after initial setup)
- The model has learned patterns from millions of text examples during training
- It outputs a fixed-size vector (384 numbers in this project)
- Each number captures a different aspect of meaning

**First-time setup:**
- When you first run the system, it downloads the model from Hugging Face (~80MB)
- The model is cached in your home directory (e.g., `~/.cache/huggingface/`)
- All subsequent runs use the cached model (no download, no internet needed)
- This is a one-time download that happens automatically

**Example:**
- Text: "The cat sat on the mat"
- Embedding: [0.23, -0.45, 0.67, 0.12, ..., -0.34] (384 numbers total)

**Why 384 dimensions?**
- More dimensions = more nuanced meaning representation
- Fewer dimensions = faster computation
- 384 is a good balance for most applications
- The model "all-MiniLM-L6-v2" was trained to output 384 dimensions

**Properties of embeddings:**
- Similar meanings → similar vectors (close in space)
- Different meanings → different vectors (far apart in space)
- Mathematical operations preserve semantic relationships
- Example: vector("king") - vector("man") + vector("woman") ≈ vector("queen")

### 2. Cosine Similarity

**What is it?**
A measure of how similar two vectors are, based on the angle between them.

**Formula concept (no math):**
- Imagine two arrows pointing in space
- If they point in the same direction: very similar (score close to 1.0)
- If they point perpendicular: unrelated (score close to 0.0)
- If they point opposite directions: opposite meaning (score close to -1.0)

**Why use cosine similarity?**
- Works well for high-dimensional vectors
- Focuses on direction, not magnitude (length of vector doesn't matter)
- Captures semantic similarity effectively
- Fast to compute

**In this project:**
- All similarity scores are between 0.0 and 1.0
- Higher score = more similar documents
- Typical relevant results have scores > 0.5
- Scores < 0.3 are usually not very relevant

### 3. HNSW (Hierarchical Navigable Small World)

**What is it?**
A graph-based data structure for fast approximate nearest neighbor search in high-dimensional spaces.

**Key concepts:**

**Graph structure:**
- Nodes = vectors (document embeddings)
- Edges = connections between similar vectors
- Multiple layers = hierarchy for fast navigation

**Navigable Small World:**
- "Small World" = you can reach any node from any other node in a small number of steps
- "Navigable" = there's a clear path to follow to reach your destination
- Like "six degrees of separation" but for vectors

**Hierarchical:**
- Multiple layers of the graph
- Top layers: sparse, long-range connections (highways)
- Bottom layer: dense, short-range connections (local roads)

**Why it's fast:**
- Doesn't compare query to every vector
- Uses graph structure to navigate efficiently
- Logarithmic time complexity: O(log n)
- Approximate but highly accurate (99%+ recall)

**Parameters explained:**

**M (number of connections):**
- Each node connects to M neighbors
- Higher M = more connections = better accuracy but slower
- This project uses M=16 (good balance)

**ef_construction (construction parameter):**
- Size of the dynamic candidate list during index building
- Higher ef_construction = better quality index but slower to build
- This project uses ef_construction=200

**ef_search (search parameter):**
- Size of the dynamic candidate list during search
- Higher ef_search = more accurate but slower search
- Can be tuned based on accuracy/speed requirements

### 4. Batch Processing

**What is it?**
Processing multiple items together instead of one at a time.

**Why it matters:**
- Much faster than processing individually
- Reduces overhead (setup/teardown costs)
- Better utilizes hardware (GPU, CPU parallelism)

**In this project:**
- Embedding generation: Process multiple documents at once
- Vector insertion: Insert multiple vectors in one operation
- 5-10x faster than sequential processing

**Example:**
- Sequential: Process 100 documents one by one = 100 seconds
- Batch: Process 100 documents in batches of 10 = 15 seconds

### 5. Persistence and Serialization

**Persistence:**
Saving data to disk so it survives when the program stops.

**Serialization:**
Converting data structures (objects, arrays) into a format that can be saved to disk and loaded back later.

**In this project:**
- Uses Python's pickle format for serialization
- Saves to: `data/index_semantic_search.pkl`
- Contains: all documents, embeddings, metadata
- Allows quick restart without re-ingesting

**Why pickle format?**
- Native Python serialization
- Handles complex data structures (dictionaries, objects, numpy arrays)
- Fast to save and load
- Good for local storage (not for sharing between systems)

### 6. LRU Cache (Least Recently Used Cache)

**What is it?**
A cache that stores recent query results to speed up repeated searches.

**How it works:**
- When a query is executed, the result is cached
- If the same query is executed again, return cached result (instant)
- Cache has limited size (e.g., 100 queries)
- When full, removes the least recently used entry

**Why it helps:**
- Users often repeat similar queries
- Cached results are instant (no Endee search needed)
- Improves user experience
- Reduces load on the vector database

**In this project:**
- Query Processor uses LRU cache
- Caches query results
- Especially useful in demo mode with example queries

---

## Data Flow Diagrams

### Document Ingestion Flow

```
User Input (text file)
    ↓
[CLI reads file]
    ↓
Raw text content
    ↓
[Embedding Generator]
    ↓
384-dimensional vector
    ↓
[Document Store]
    ├→ Store text in memory (Python dict)
    └→ Send vector to Endee
        ↓
    [Endee Vector Database]
        ├→ Add to HNSW index
        └→ Assign unique ID
            ↓
        Success confirmation
            ↓
        [Document Store]
            ↓
        Return document ID to user
```

### Search Query Flow

```
User Query ("How do neural networks learn?")
    ↓
[Query Processor validates]
    ↓
Valid query text
    ↓
[Embedding Generator]
    ↓
Query embedding (384-dim vector)
    ↓
[Document Store]
    ↓
[Endee Vector Database]
    ├→ Search HNSW index
    ├→ Find K nearest neighbors
    └→ Calculate similarity scores
        ↓
    List of (document_id, score) pairs
        ↓
    [Document Store]
        ├→ Retrieve document text from memory
        └→ Create SearchResult objects
            ↓
        [Query Processor]
            ├→ Rank by similarity score
            └→ Format results
                ↓
            [CLI displays to user]
                ↓
            Ranked search results with scores
```

### System Initialization Flow

```
System Start
    ↓
[Load Configuration]
    ├→ Read config.yaml
    ├→ Set embedding model
    ├→ Set search parameters
    └→ Set Endee connection details
        ↓
    [Initialize Components]
        ├→ Create Embedding Generator
        │   └→ Load AI model (all-MiniLM-L6-v2)
        ├→ Create Endee Client
        │   ├→ Connect to Endee
        │   └→ Create/load HNSW index
        ├→ Create Document Store
        │   ├→ Check for persisted index
        │   └→ Load documents if available
        └→ Create Query Processor
            └→ Initialize LRU cache
                ↓
            System Ready
```

### Endee HNSW Search Flow

```
Query Vector arrives
    ↓
[Start at top layer of HNSW graph]
    ↓
Select entry point node
    ↓
[Greedy search at current layer]
    ├→ Check current node's neighbors
    ├→ Calculate similarity to query
    ├→ Move to most similar neighbor
    └→ Repeat until local minimum
        ↓
    Found best node at this layer
        ↓
    [Drop to next layer down]
        ↓
    More nodes available
        ↓
    [Continue greedy search]
        ↓
    Refine the search
        ↓
    [Repeat until bottom layer]
        ↓
    All vectors accessible
        ↓
    [Final greedy search]
        ↓
    Find K nearest neighbors
        ↓
    [Return results]
        ├→ Document IDs
        └→ Similarity scores
            ↓
        Results ready for retrieval
```

---

## Summary

This semantic search system demonstrates how modern AI/ML applications use vector databases for intelligent information retrieval:

1. **Text is converted to vectors** using pre-trained AI models (embeddings)
2. **Vectors are stored in Endee** using an efficient HNSW index structure
3. **Searches find similar vectors** using cosine similarity in high-dimensional space
4. **Results are ranked by relevance** based on semantic similarity, not keyword matching
5. **The system is fast and scalable** thanks to Endee's optimized vector search algorithms

The key innovation is that **meaning is represented mathematically**, allowing computers to understand and compare concepts rather than just matching text strings. This enables powerful semantic search capabilities that feel more natural and intelligent to users.
