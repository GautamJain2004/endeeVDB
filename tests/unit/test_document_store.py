"""
Unit tests for DocumentStore class.

Tests CRUD operations, batch insertion, search, and document counting.
"""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock, patch
from datetime import datetime

from src.storage import DocumentStore, Document, SearchResult, EndeeClient


@pytest.fixture
def mock_endee_client():
    """Create a mock EndeeClient for testing."""
    client = Mock(spec=EndeeClient)
    client.upsert_vectors = Mock(return_value={"status": "success"})
    client.query = Mock(return_value=[])
    return client


@pytest.fixture
def document_store(mock_endee_client):
    """Create a DocumentStore instance with mock client."""
    return DocumentStore(
        client=mock_endee_client, index_name="test_index", embedding_dim=384
    )


class TestDocumentStoreInitialization:
    """Test DocumentStore initialization."""

    def test_initialization_with_defaults(self, mock_endee_client):
        """Test initialization with default parameters."""
        store = DocumentStore(client=mock_endee_client)

        assert store.client == mock_endee_client
        assert store.index_name == "semantic_search"
        assert store.embedding_dim == 384
        assert store.get_document_count() == 0

    def test_initialization_with_custom_params(self, mock_endee_client):
        """Test initialization with custom parameters."""
        store = DocumentStore(
            client=mock_endee_client, index_name="custom_index", embedding_dim=768
        )

        assert store.index_name == "custom_index"
        assert store.embedding_dim == 768


class TestAddDocument:
    """Test add_document method."""

    def test_add_document_success(self, document_store, mock_endee_client):
        """Test successful document addition."""
        text = "This is a test document"
        embedding = np.random.randn(384).astype(np.float32)
        metadata = {"title": "Test Doc", "category": "test"}

        doc_id = document_store.add_document(text, embedding, metadata)

        # Verify ID was generated
        assert doc_id is not None
        assert isinstance(doc_id, str)
        assert len(doc_id) == 32  # UUID hex string length

        # Verify Endee was called
        mock_endee_client.upsert_vectors.assert_called_once()
        call_args = mock_endee_client.upsert_vectors.call_args
        assert call_args[0][0] == "test_index"
        vectors = call_args[0][1]
        assert len(vectors) == 1
        assert vectors[0]["id"] == doc_id
        assert np.array_equal(vectors[0]["vector"], embedding)

        # Verify document can be retrieved
        retrieved = document_store.get_document(doc_id)
        assert retrieved is not None
        assert retrieved.text == text
        assert np.array_equal(retrieved.embedding, embedding)
        assert retrieved.metadata == metadata

    def test_add_document_with_custom_id(self, document_store, mock_endee_client):
        """Test adding document with custom ID."""
        text = "Test document"
        embedding = np.random.randn(384).astype(np.float32)
        custom_id = "custom_doc_123"

        doc_id = document_store.add_document(text, embedding, doc_id=custom_id)

        assert doc_id == custom_id
        retrieved = document_store.get_document(custom_id)
        assert retrieved is not None

    def test_add_document_wrong_dimension(self, document_store):
        """Test adding document with wrong embedding dimension."""
        text = "Test document"
        embedding = np.random.randn(512).astype(np.float32)  # Wrong dimension

        with pytest.raises(ValueError, match="doesn't match expected dimension"):
            document_store.add_document(text, embedding)

    def test_add_document_endee_failure(self, document_store, mock_endee_client):
        """Test handling of Endee insertion failure."""
        text = "Test document"
        embedding = np.random.randn(384).astype(np.float32)

        # Make Endee fail
        mock_endee_client.upsert_vectors.side_effect = Exception("Endee error")

        with pytest.raises(Exception, match="Endee error"):
            document_store.add_document(text, embedding)

        # Verify document was not stored in memory
        assert document_store.get_document_count() == 0


class TestAddDocumentsBatch:
    """Test add_documents_batch method."""

    def test_batch_add_success(self, document_store, mock_endee_client):
        """Test successful batch document addition."""
        documents = [
            {
                "text": f"Document {i}",
                "embedding": np.random.randn(384).astype(np.float32),
                "metadata": {"index": i},
            }
            for i in range(5)
        ]

        doc_ids = document_store.add_documents_batch(documents)

        # Verify IDs were generated
        assert len(doc_ids) == 5
        assert all(isinstance(doc_id, str) for doc_id in doc_ids)
        assert len(set(doc_ids)) == 5  # All unique

        # Verify Endee was called once with all vectors
        mock_endee_client.upsert_vectors.assert_called_once()
        call_args = mock_endee_client.upsert_vectors.call_args
        vectors = call_args[0][1]
        assert len(vectors) == 5

        # Verify all documents can be retrieved
        for doc_id in doc_ids:
            retrieved = document_store.get_document(doc_id)
            assert retrieved is not None

        assert document_store.get_document_count() == 5

    def test_batch_add_with_custom_ids(self, document_store, mock_endee_client):
        """Test batch addition with custom IDs."""
        documents = [
            {
                "text": f"Document {i}",
                "embedding": np.random.randn(384).astype(np.float32),
                "doc_id": f"custom_{i}",
            }
            for i in range(3)
        ]

        doc_ids = document_store.add_documents_batch(documents)

        assert doc_ids == ["custom_0", "custom_1", "custom_2"]

    def test_batch_add_wrong_dimension(self, document_store):
        """Test batch addition with wrong embedding dimension."""
        documents = [
            {
                "text": "Document 1",
                "embedding": np.random.randn(384).astype(np.float32),
            },
            {
                "text": "Document 2",
                "embedding": np.random.randn(512).astype(np.float32),  # Wrong
            },
        ]

        with pytest.raises(ValueError, match="doesn't match expected dimension"):
            document_store.add_documents_batch(documents)

    def test_batch_add_endee_failure(self, document_store, mock_endee_client):
        """Test handling of Endee batch insertion failure."""
        documents = [
            {
                "text": f"Document {i}",
                "embedding": np.random.randn(384).astype(np.float32),
            }
            for i in range(3)
        ]

        # Make Endee fail
        mock_endee_client.upsert_vectors.side_effect = Exception("Endee error")

        with pytest.raises(Exception, match="Endee error"):
            document_store.add_documents_batch(documents)

        # Verify no documents were stored in memory
        assert document_store.get_document_count() == 0


class TestGetDocument:
    """Test get_document method."""

    def test_get_existing_document(self, document_store):
        """Test retrieving an existing document."""
        text = "Test document"
        embedding = np.random.randn(384).astype(np.float32)
        metadata = {"key": "value"}

        doc_id = document_store.add_document(text, embedding, metadata)
        retrieved = document_store.get_document(doc_id)

        assert retrieved is not None
        assert retrieved.doc_id == doc_id
        assert retrieved.text == text
        assert np.array_equal(retrieved.embedding, embedding)
        assert retrieved.metadata == metadata

    def test_get_nonexistent_document(self, document_store):
        """Test retrieving a non-existent document."""
        retrieved = document_store.get_document("nonexistent_id")
        assert retrieved is None


class TestSearchSimilar:
    """Test search_similar method."""

    def test_search_success(self, document_store, mock_endee_client):
        """Test successful similarity search."""
        # Add some documents
        for i in range(3):
            text = f"Document {i}"
            embedding = np.random.randn(384).astype(np.float32)
            document_store.add_document(text, embedding, {"index": i})

        # Mock Endee query response
        mock_endee_client.query.return_value = [
            {"id": list(document_store._documents.keys())[0], "score": 0.95},
            {"id": list(document_store._documents.keys())[1], "score": 0.85},
        ]

        # Perform search
        query_embedding = np.random.randn(384).astype(np.float32)
        results = document_store.search_similar(query_embedding, k=2)

        # Verify results
        assert len(results) == 2
        assert all(isinstance(r, SearchResult) for r in results)
        assert results[0].similarity_score == 0.95
        assert results[1].similarity_score == 0.85
        assert results[0].rank == 1
        assert results[1].rank == 2

        # Verify Endee was called correctly
        mock_endee_client.query.assert_called_once()
        call_args = mock_endee_client.query.call_args
        assert call_args[1]["index_name"] == "test_index"
        assert call_args[1]["top_k"] == 2

    def test_search_wrong_dimension(self, document_store):
        """Test search with wrong embedding dimension."""
        query_embedding = np.random.randn(512).astype(np.float32)  # Wrong

        with pytest.raises(ValueError, match="doesn't match expected dimension"):
            document_store.search_similar(query_embedding, k=10)

    def test_search_empty_index(self, document_store, mock_endee_client):
        """Test search on empty index."""
        mock_endee_client.query.return_value = []

        query_embedding = np.random.randn(384).astype(np.float32)
        results = document_store.search_similar(query_embedding, k=10)

        assert len(results) == 0

    def test_search_with_metadata_fallback(self, document_store, mock_endee_client):
        """Test search when document not in memory (uses Endee metadata)."""
        # Mock Endee query response with metadata
        mock_endee_client.query.return_value = [
            {
                "id": "doc_123",
                "score": 0.90,
                "meta": {"text": "Fallback document", "metadata": {"source": "endee"}},
            }
        ]

        query_embedding = np.random.randn(384).astype(np.float32)
        results = document_store.search_similar(query_embedding, k=1)

        assert len(results) == 1
        assert results[0].doc_id == "doc_123"
        assert results[0].text == "Fallback document"
        assert results[0].metadata == {"source": "endee"}


class TestGetDocumentCount:
    """Test get_document_count method."""

    def test_count_empty_store(self, document_store):
        """Test count on empty store."""
        assert document_store.get_document_count() == 0

    def test_count_after_additions(self, document_store):
        """Test count after adding documents."""
        # Add single document
        embedding = np.random.randn(384).astype(np.float32)
        document_store.add_document("Doc 1", embedding)
        assert document_store.get_document_count() == 1

        # Add batch
        documents = [
            {"text": f"Doc {i}", "embedding": np.random.randn(384).astype(np.float32)}
            for i in range(3)
        ]
        document_store.add_documents_batch(documents)
        assert document_store.get_document_count() == 4


class TestUniqueIDGeneration:
    """Test unique ID generation."""

    def test_ids_are_unique(self, document_store):
        """Test that generated IDs are unique."""
        embedding = np.random.randn(384).astype(np.float32)

        doc_ids = []
        for i in range(100):
            doc_id = document_store.add_document(f"Doc {i}", embedding.copy())
            doc_ids.append(doc_id)

        # All IDs should be unique
        assert len(set(doc_ids)) == 100

    def test_batch_ids_are_unique(self, document_store):
        """Test that batch-generated IDs are unique."""
        documents = [
            {"text": f"Doc {i}", "embedding": np.random.randn(384).astype(np.float32)}
            for i in range(50)
        ]

        doc_ids = document_store.add_documents_batch(documents)

        # All IDs should be unique
        assert len(set(doc_ids)) == 50


class TestPersistence:
    """Test persist and load methods."""

    def test_persist_success(self, document_store, tmp_path):
        """Test successful index persistence."""
        # Set persistence path to temp directory
        document_store.persistence_path = str(tmp_path / "test_index.pkl")

        # Add some documents
        for i in range(3):
            text = f"Document {i}"
            embedding = np.random.randn(384).astype(np.float32)
            document_store.add_document(text, embedding, {"index": i})

        # Persist
        result = document_store.persist()

        assert result is True
        assert (tmp_path / "test_index.pkl").exists()

    def test_persist_creates_directory(self, document_store, tmp_path):
        """Test that persist creates directory if it doesn't exist."""
        # Set persistence path to non-existent directory
        new_dir = tmp_path / "new_dir" / "subdir"
        document_store.persistence_path = str(new_dir / "test_index.pkl")

        # Add a document
        embedding = np.random.randn(384).astype(np.float32)
        document_store.add_document("Test", embedding)

        # Persist
        result = document_store.persist()

        assert result is True
        assert new_dir.exists()
        assert (new_dir / "test_index.pkl").exists()

    def test_persist_with_backup(self, document_store, tmp_path):
        """Test that persist backs up existing file."""
        document_store.persistence_path = str(tmp_path / "test_index.pkl")

        # Create initial index
        embedding = np.random.randn(384).astype(np.float32)
        document_store.add_document("Doc 1", embedding)
        document_store.persist()

        # Add another document and persist again
        document_store.add_document("Doc 2", embedding)
        result = document_store.persist(backup_existing=True)

        assert result is True
        assert (tmp_path / "test_index.pkl").exists()
        assert (tmp_path / "test_index.pkl.backup").exists()

    def test_load_success(self, document_store, tmp_path, mock_endee_client):
        """Test successful index loading."""
        document_store.persistence_path = str(tmp_path / "test_index.pkl")

        # Add documents and persist
        test_docs = []
        for i in range(3):
            text = f"Document {i}"
            embedding = np.random.randn(384).astype(np.float32)
            metadata = {"index": i}
            doc_id = document_store.add_document(text, embedding, metadata)
            test_docs.append((doc_id, text, embedding, metadata))

        document_store.persist()

        # Create new store and load
        new_store = DocumentStore(
            client=mock_endee_client,
            index_name="test_index",
            embedding_dim=384,
            persistence_path=str(tmp_path / "test_index.pkl"),
        )

        result = new_store.load()

        assert result is True
        assert new_store.get_document_count() == 3

        # Verify documents were restored
        for doc_id, text, embedding, metadata in test_docs:
            retrieved = new_store.get_document(doc_id)
            assert retrieved is not None
            assert retrieved.text == text
            assert np.allclose(retrieved.embedding, embedding)
            assert retrieved.metadata == metadata

    def test_load_no_file(self, document_store, tmp_path):
        """Test loading when no index file exists."""
        document_store.persistence_path = str(tmp_path / "nonexistent.pkl")

        result = document_store.load()

        assert result is False
        assert document_store.get_document_count() == 0

    def test_load_corrupted_file(self, document_store, tmp_path):
        """Test loading corrupted index file."""
        index_path = tmp_path / "corrupted_index.pkl"
        document_store.persistence_path = str(index_path)

        # Create corrupted file
        with open(index_path, "wb") as f:
            f.write(b"corrupted data that is not valid pickle")

        result = document_store.load()

        assert result is False
        assert document_store.get_document_count() == 0
        # Verify corrupted file was backed up
        assert (tmp_path / "corrupted_index.pkl.corrupted").exists()

    def test_load_dimension_mismatch(self, document_store, tmp_path, mock_endee_client):
        """Test loading index with mismatched embedding dimension."""
        # Create index with 384 dimensions
        store_384 = DocumentStore(
            client=mock_endee_client,
            index_name="test_index",
            embedding_dim=384,
            persistence_path=str(tmp_path / "test_index.pkl"),
        )

        embedding = np.random.randn(384).astype(np.float32)
        store_384.add_document("Test", embedding)
        store_384.persist()

        # Try to load with 768 dimensions
        store_768 = DocumentStore(
            client=mock_endee_client,
            index_name="test_index",
            embedding_dim=768,
            persistence_path=str(tmp_path / "test_index.pkl"),
        )

        result = store_768.load()

        assert result is False
        assert store_768.get_document_count() == 0

    def test_persistence_roundtrip(self, document_store, tmp_path, mock_endee_client):
        """Test complete persist and load cycle."""
        document_store.persistence_path = str(tmp_path / "test_index.pkl")

        # Add various documents
        test_data = [
            ("Simple text", {"type": "simple"}),
            ("Text with special chars: @#$%", {"type": "special"}),
            ("Very long text " * 100, {"type": "long"}),
        ]

        original_docs = {}
        for text, metadata in test_data:
            embedding = np.random.randn(384).astype(np.float32)
            doc_id = document_store.add_document(text, embedding, metadata)
            original_docs[doc_id] = (text, embedding, metadata)

        # Persist
        assert document_store.persist() is True

        # Load in new store
        new_store = DocumentStore(
            client=mock_endee_client,
            index_name="test_index",
            embedding_dim=384,
            persistence_path=str(tmp_path / "test_index.pkl"),
        )
        assert new_store.load() is True

        # Verify all documents match
        assert new_store.get_document_count() == len(original_docs)
        for doc_id, (text, embedding, metadata) in original_docs.items():
            retrieved = new_store.get_document(doc_id)
            assert retrieved is not None
            assert retrieved.text == text
            assert np.allclose(retrieved.embedding, embedding)
            assert retrieved.metadata == metadata

    def test_incremental_update_support(
        self, document_store, tmp_path, mock_endee_client
    ):
        """Test that new documents can be added after loading without reindexing."""
        document_store.persistence_path = str(tmp_path / "test_index.pkl")

        # Add initial documents
        embedding1 = np.random.randn(384).astype(np.float32)
        doc_id1 = document_store.add_document("Doc 1", embedding1)
        document_store.persist()

        # Load in new store
        new_store = DocumentStore(
            client=mock_endee_client,
            index_name="test_index",
            embedding_dim=384,
            persistence_path=str(tmp_path / "test_index.pkl"),
        )
        new_store.load()

        # Add new document (incremental update)
        embedding2 = np.random.randn(384).astype(np.float32)
        doc_id2 = new_store.add_document("Doc 2", embedding2)

        # Verify both documents exist
        assert new_store.get_document_count() == 2
        assert new_store.get_document(doc_id1) is not None
        assert new_store.get_document(doc_id2) is not None

        # Persist again
        new_store.persist()

        # Load in another store to verify incremental update was persisted
        final_store = DocumentStore(
            client=mock_endee_client,
            index_name="test_index",
            embedding_dim=384,
            persistence_path=str(tmp_path / "test_index.pkl"),
        )
        final_store.load()

        assert final_store.get_document_count() == 2
        assert final_store.get_document(doc_id1) is not None
        assert final_store.get_document(doc_id2) is not None
