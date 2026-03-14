"""
End-to-end integration tests for the Endee AI Semantic Search System.

These tests verify complete workflows including:
- Document ingestion and retrieval
- Search operations
- Error recovery scenarios
- System resilience

**Validates: All Requirements**
"""

import pytest
import numpy as np
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch
import time

from src.config import ConfigurationManager
from src.embedding import EmbeddingGenerator
from src.storage import DocumentStore, EndeeClient
from src.query import QueryProcessor


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test data."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def test_config(temp_dir):
    """Create a test configuration."""
    config_data = {
        "embedding": {"model_name": "all-MiniLM-L6-v2", "dimension": 384},
        "search": {"default_k": 10, "max_k": 100},
        "endee": {
            "db_path": str(temp_dir / "test_endee.db"),
            "index_name": "test_index",
        },
        "logging": {"level": "INFO", "file": str(temp_dir / "test.log")},
    }
    
    config_path = temp_dir / "test_config.yaml"
    import yaml
    with open(config_path, "w") as f:
        yaml.dump(config_data, f)
    
    return ConfigurationManager(str(config_path))



@pytest.fixture
def mock_endee_client():
    """Create a mock EndeeClient for testing."""
    with patch("src.storage.document_store.EndeeClient") as mock_client_class:
        mock_client = Mock(spec=EndeeClient)
        mock_client_class.return_value = mock_client
        
        # Mock successful responses
        mock_client.create_index.return_value = True
        mock_client.upsert_vectors.return_value = True
        mock_client.query.return_value = []
        mock_client.health_check.return_value = True
        
        yield mock_client


@pytest.fixture
def embedding_generator():
    """Create an embedding generator for tests."""
    return EmbeddingGenerator(model_name="all-MiniLM-L6-v2")


@pytest.fixture
def document_store(test_config, mock_endee_client):
    """Create a document store for tests."""
    return DocumentStore(
        client=mock_endee_client,
        index_name="test_index",
        embedding_dim=test_config.embedding_dimension,
    )


class TestCompleteDocumentIngestionAndRetrieval:
    """Test complete document ingestion and retrieval workflows."""

    def test_single_document_ingestion_and_retrieval(
        self, embedding_generator, document_store
    ):
        """Test ingesting a single document and retrieving it.
        
        **Validates: Requirements 2.1, 2.2, 2.4, 2.5**
        """
        # Prepare test document
        text = "Machine learning is a subset of artificial intelligence."
        metadata = {"title": "ML Introduction", "category": "AI"}
        
        # Generate embedding
        embedding = embedding_generator.generate_embedding(text)
        
        # Verify embedding properties
        assert embedding.shape[0] == 384
        assert np.all(np.isfinite(embedding))
        
        # Store document
        doc_id = document_store.add_document(
            doc_id=None, text=text, embedding=embedding, metadata=metadata
        )
        
        # Verify document ID is generated
        assert doc_id is not None
        assert isinstance(doc_id, str)
        assert len(doc_id) > 0
        
        # Retrieve document
        retrieved = document_store.get_document(doc_id)
        
        # Verify retrieved document matches original
        assert retrieved is not None
        assert retrieved.text == text
        assert np.allclose(retrieved.embedding, embedding)
        assert retrieved.metadata == metadata
        assert retrieved.doc_id == doc_id


    def test_batch_document_ingestion(self, embedding_generator, document_store):
        """Test ingesting multiple documents in batch.
        
        **Validates: Requirements 2.1, 2.2, 2.4, 2.5**
        """
        # Prepare test documents
        documents = [
            {
                "text": f"Document {i} about topic {i % 3}",
                "metadata": {"index": i, "topic": i % 3},
            }
            for i in range(20)
        ]
        
        # Generate embeddings for all documents
        for doc in documents:
            doc["embedding"] = embedding_generator.generate_embedding(doc["text"])
        
        # Store documents in batch
        doc_ids = document_store.add_documents_batch(documents)
        
        # Verify all documents were stored
        assert len(doc_ids) == 20
        assert len(set(doc_ids)) == 20  # All IDs are unique
        assert document_store.get_document_count() == 20
        
        # Verify all documents can be retrieved
        for doc_id, original_doc in zip(doc_ids, documents):
            retrieved = document_store.get_document(doc_id)
            assert retrieved is not None
            assert retrieved.text == original_doc["text"]
            assert retrieved.metadata == original_doc["metadata"]

    def test_large_document_ingestion(self, embedding_generator, document_store):
        """Test ingesting a large document (>10KB).
        
        **Validates: Requirements 2.1, 2.2, 2.4**
        """
        # Create a large document (approximately 15KB)
        large_text = "This is a large document. " * 500
        metadata = {"size": "large", "length": len(large_text)}
        
        # Generate embedding
        embedding = embedding_generator.generate_embedding(large_text)
        
        # Store document
        doc_id = document_store.add_document(
            doc_id=None, text=large_text, embedding=embedding, metadata=metadata
        )
        
        # Retrieve and verify
        retrieved = document_store.get_document(doc_id)
        assert retrieved is not None
        assert retrieved.text == large_text
        assert retrieved.metadata == metadata


class TestCompleteSearchWorkflow:
    """Test complete search workflows from query to results."""

    def test_end_to_end_search_workflow(
        self, embedding_generator, document_store, test_config
    ):
        """Test complete workflow: ingest documents, search, retrieve results.
        
        **Validates: Requirements 2.1, 2.2, 3.1, 3.2, 3.3, 3.4**
        """
        # Step 1: Ingest test documents
        documents = [
            {"text": "Machine learning algorithms learn from data", "metadata": {"topic": "ML"}},
            {"text": "Deep learning uses neural networks with multiple layers", "metadata": {"topic": "DL"}},
            {"text": "Natural language processing analyzes human language", "metadata": {"topic": "NLP"}},
            {"text": "Computer vision enables machines to see and understand images", "metadata": {"topic": "CV"}},
            {"text": "Reinforcement learning trains agents through rewards", "metadata": {"topic": "RL"}},
        ]
        
        for doc in documents:
            doc["embedding"] = embedding_generator.generate_embedding(doc["text"])
        
        doc_ids = document_store.add_documents_batch(documents)
        assert len(doc_ids) == 5
        
        # Step 2: Create query processor
        query_processor = QueryProcessor(
            embedding_generator=embedding_generator,
            document_store=document_store,
            k=3
        )
        
        # Step 3: Execute search query
        query = "neural networks and deep learning"
        results = query_processor.process_query(query)
        
        # Step 4: Verify results
        assert len(results) <= 3  # Should return at most K results
        assert len(results) > 0  # Should return at least one result
        
        # Verify result structure
        for result in results:
            assert hasattr(result, 'doc_id')
            assert hasattr(result, 'text')
            assert hasattr(result, 'similarity_score')
            assert hasattr(result, 'metadata')
            assert 0 <= result.similarity_score <= 1
        
        # Verify results are ranked by similarity
        for i in range(len(results) - 1):
            assert results[i].similarity_score >= results[i + 1].similarity_score
        
        # The most relevant document should be about deep learning
        assert "deep learning" in results[0].text.lower() or "neural" in results[0].text.lower()

    def test_search_with_different_k_values(
        self, embedding_generator, document_store
    ):
        """Test search with different K values.
        
        **Validates: Requirements 3.3, 8.2**
        """
        # Ingest 10 documents
        documents = [
            {
                "text": f"Document {i} about artificial intelligence and machine learning",
                "metadata": {"index": i},
                "embedding": embedding_generator.generate_embedding(
                    f"Document {i} about artificial intelligence and machine learning"
                )
            }
            for i in range(10)
        ]
        
        document_store.add_documents_batch(documents)
        
        query_processor = QueryProcessor(
            embedding_generator=embedding_generator,
            document_store=document_store
        )
        
        # Test with K=1
        query_processor.set_k(1)
        results = query_processor.process_query("artificial intelligence")
        assert len(results) == 1
        
        # Test with K=5
        query_processor.set_k(5)
        results = query_processor.process_query("artificial intelligence")
        assert len(results) == 5
        
        # Test with K=10
        query_processor.set_k(10)
        results = query_processor.process_query("artificial intelligence")
        assert len(results) == 10
        
        # Test with K > document count
        query_processor.set_k(20)
        results = query_processor.process_query("artificial intelligence")
        assert len(results) == 10  # Should return all available documents

    def test_search_with_no_results(self, embedding_generator, document_store):
        """Test search when no similar documents exist.
        
        **Validates: Requirements 3.2**
        """
        # Ingest documents about one topic
        documents = [
            {
                "text": "Python programming language syntax and features",
                "metadata": {"topic": "programming"},
                "embedding": embedding_generator.generate_embedding(
                    "Python programming language syntax and features"
                )
            }
        ]
        
        document_store.add_documents_batch(documents)
        
        query_processor = QueryProcessor(
            embedding_generator=embedding_generator,
            document_store=document_store,
            k=5
        )
        
        # Search for completely unrelated topic
        # Note: Semantic search will still return results, but with low similarity
        results = query_processor.process_query("quantum physics and relativity")
        
        # Should complete without error
        assert isinstance(results, list)
        # May return results with low similarity scores
        if len(results) > 0:
            assert all(0 <= r.similarity_score <= 1 for r in results)


class TestErrorRecoveryScenarios:
    """Test error handling and recovery scenarios."""

    def test_empty_query_handling(self, embedding_generator, document_store):
        """Test handling of empty queries.
        
        **Validates: Requirements 7.1**
        """
        query_processor = QueryProcessor(
            embedding_generator=embedding_generator,
            document_store=document_store
        )
        
        # Test empty string
        with pytest.raises(ValueError, match="Query cannot be empty"):
            query_processor.process_query("")
        
        # Test whitespace only
        with pytest.raises(ValueError, match="Query cannot be empty"):
            query_processor.process_query("   ")

    def test_document_store_with_no_documents(
        self, embedding_generator, document_store
    ):
        """Test search on empty document store.
        
        **Validates: Requirements 3.2**
        """
        query_processor = QueryProcessor(
            embedding_generator=embedding_generator,
            document_store=document_store,
            k=5
        )
        
        # Search on empty store should return empty results
        results = query_processor.process_query("test query")
        assert isinstance(results, list)
        assert len(results) == 0

    def test_invalid_document_id_retrieval(self, document_store):
        """Test retrieving document with invalid ID.
        
        **Validates: Requirements 2.4**
        """
        # Try to retrieve non-existent document
        result = document_store.get_document("non_existent_id_12345")
        assert result is None

    def test_duplicate_document_handling(
        self, embedding_generator, document_store
    ):
        """Test handling of duplicate documents.
        
        **Validates: Requirements 2.5**
        """
        text = "This is a test document"
        embedding = embedding_generator.generate_embedding(text)
        metadata = {"test": True}
        
        # Add same document twice
        doc_id1 = document_store.add_document(
            doc_id=None, text=text, embedding=embedding, metadata=metadata
        )
        doc_id2 = document_store.add_document(
            doc_id=None, text=text, embedding=embedding, metadata=metadata
        )
        
        # Should generate different IDs
        assert doc_id1 != doc_id2
        
        # Both documents should be retrievable
        doc1 = document_store.get_document(doc_id1)
        doc2 = document_store.get_document(doc_id2)
        assert doc1 is not None
        assert doc2 is not None
        assert doc1.text == doc2.text


class TestSystemResilience:
    """Test system resilience and performance under various conditions."""

    def test_concurrent_document_additions(
        self, embedding_generator, document_store
    ):
        """Test adding documents concurrently (simulated).
        
        **Validates: Requirements 2.2, 2.5**
        """
        # Simulate concurrent additions by adding documents rapidly
        documents = []
        for i in range(50):
            text = f"Concurrent document {i}"
            embedding = embedding_generator.generate_embedding(text)
            documents.append({
                "text": text,
                "embedding": embedding,
                "metadata": {"index": i}
            })
        
        # Add all documents
        doc_ids = document_store.add_documents_batch(documents)
        
        # Verify all were added successfully
        assert len(doc_ids) == 50
        assert len(set(doc_ids)) == 50  # All unique
        assert document_store.get_document_count() == 50

    def test_search_performance_with_many_documents(
        self, embedding_generator, document_store
    ):
        """Test search performance with larger document set.
        
        **Validates: Requirements 3.5**
        """
        # Add 100 documents
        documents = []
        for i in range(100):
            text = f"Document {i} about machine learning, artificial intelligence, and data science"
            embedding = embedding_generator.generate_embedding(text)
            documents.append({
                "text": text,
                "embedding": embedding,
                "metadata": {"index": i}
            })
        
        document_store.add_documents_batch(documents)
        
        query_processor = QueryProcessor(
            embedding_generator=embedding_generator,
            document_store=document_store,
            k=10
        )
        
        # Measure search time
        start_time = time.time()
        results = query_processor.process_query("machine learning algorithms")
        elapsed_time = time.time() - start_time
        
        # Verify results
        assert len(results) == 10
        
        # Performance should be reasonable (< 2 seconds for 100 documents)
        # Note: For 10,000 documents, target is 500ms
        assert elapsed_time < 2.0, f"Search took {elapsed_time:.2f}s, expected < 2s"

    def test_special_characters_in_documents(
        self, embedding_generator, document_store
    ):
        """Test handling of special characters and Unicode.
        
        **Validates: Requirements 2.1, 2.2**
        """
        # Documents with special characters
        special_texts = [
            "Document with émojis 🚀 and spëcial çharacters",
            "Document with numbers: 123, 456.78, and symbols: @#$%",
            "Document with newlines\nand\ttabs",
            "Document with quotes: 'single' and \"double\"",
            "Document with Unicode: 你好世界 مرحبا العالم",
        ]
        
        for text in special_texts:
            embedding = embedding_generator.generate_embedding(text)
            doc_id = document_store.add_document(
                doc_id=None,
                text=text,
                embedding=embedding,
                metadata={"special": True}
            )
            
            # Verify retrieval
            retrieved = document_store.get_document(doc_id)
            assert retrieved is not None
            assert retrieved.text == text


class TestRepositoryToSearchWorkflow:
    """Test complete workflow from repository setup to search."""

    def test_complete_system_workflow(self, test_config, temp_dir):
        """Test the complete system workflow end-to-end.
        
        This test simulates a user's complete interaction with the system:
        1. Initialize components
        2. Ingest sample documents
        3. Perform searches
        4. Verify results
        
        **Validates: All Requirements**
        """
        # Step 1: Initialize all components
        embedding_generator = EmbeddingGenerator(
            model_name=test_config.embedding_model
        )
        
        with patch("src.storage.document_store.EndeeClient") as mock_client_class:
            mock_client = Mock(spec=EndeeClient)
            mock_client_class.return_value = mock_client
            mock_client.create_index.return_value = True
            mock_client.upsert_vectors.return_value = True
            mock_client.query.return_value = []
            mock_client.health_check.return_value = True
            
            document_store = DocumentStore(
                client=mock_client,
                index_name="test_index",
                embedding_dim=embedding_generator.embedding_dimension
            )
            
            query_processor = QueryProcessor(
                embedding_generator=embedding_generator,
                document_store=document_store,
                k=test_config.search_k
            )
            
            # Step 2: Ingest sample documents
            sample_documents = [
                "Machine learning is a method of data analysis that automates analytical model building.",
                "Deep learning is part of a broader family of machine learning methods based on artificial neural networks.",
                "Natural language processing is a subfield of linguistics, computer science, and artificial intelligence.",
                "Computer vision is an interdisciplinary scientific field that deals with how computers can gain understanding from images.",
                "Reinforcement learning is an area of machine learning concerned with how agents take actions in an environment.",
            ]
            
            for text in sample_documents:
                embedding = embedding_generator.generate_embedding(text)
                document_store.add_document(
                    doc_id=None,
                    text=text,
                    embedding=embedding,
                    metadata={"source": "sample"}
                )
            
            # Step 3: Verify document count
            assert document_store.get_document_count() == 5
            
            # Step 4: Perform searches
            queries = [
                "neural networks",
                "language understanding",
                "image recognition",
            ]
            
            for query in queries:
                results = query_processor.process_query(query)
                
                # Verify results structure
                assert isinstance(results, list)
                assert all(hasattr(r, 'text') for r in results)
                assert all(hasattr(r, 'similarity_score') for r in results)
                assert all(0 <= r.similarity_score <= 1 for r in results)
            
            # Step 5: Verify system is still functional after multiple operations
            final_count = document_store.get_document_count()
            assert final_count == 5
