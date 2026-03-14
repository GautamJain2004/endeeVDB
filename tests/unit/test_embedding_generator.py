"""Unit tests for EmbeddingGenerator."""

import pytest
import numpy as np
from src.embedding import EmbeddingGenerator


class TestEmbeddingGeneratorInitialization:
    """Tests for EmbeddingGenerator initialization."""

    def test_default_initialization(self):
        """Test initialization with default model."""
        generator = EmbeddingGenerator()

        assert generator.model_name == "all-MiniLM-L6-v2"
        assert generator.model is not None
        assert generator.embedding_dimension == 384

    def test_custom_model_initialization(self):
        """Test initialization with custom model name."""
        # Using the same model for testing to avoid downloading another model
        generator = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")

        assert generator.model_name == "all-MiniLM-L6-v2"
        assert generator.model is not None

    def test_invalid_model_raises_error(self):
        """Test that invalid model name raises RuntimeError."""
        with pytest.raises(RuntimeError) as exc_info:
            EmbeddingGenerator(model_name="invalid-model-name-12345")

        assert "Failed to load embedding model" in str(exc_info.value)


class TestSingleEmbeddingGeneration:
    """Tests for single text embedding generation."""

    @pytest.fixture
    def generator(self):
        """Create a generator instance for tests."""
        return EmbeddingGenerator()

    def test_generate_embedding_basic(self, generator):
        """Test basic embedding generation."""
        text = "This is a test document."
        embedding = generator.generate_embedding(text)

        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (384,)
        assert embedding.dtype == np.float32
        assert np.all(np.isfinite(embedding))

    def test_generate_embedding_long_text(self, generator):
        """Test embedding generation with long text."""
        text = "This is a longer test document. " * 100
        embedding = generator.generate_embedding(text)

        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (384,)
        assert np.all(np.isfinite(embedding))

    def test_generate_embedding_special_characters(self, generator):
        """Test embedding generation with special characters."""
        text = "Test with special chars: @#$%^&*()_+-=[]{}|;:',.<>?/~`"
        embedding = generator.generate_embedding(text)

        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (384,)
        assert np.all(np.isfinite(embedding))

    def test_generate_embedding_unicode(self, generator):
        """Test embedding generation with Unicode characters."""
        text = "Test with Unicode: 你好世界 مرحبا العالم Привет мир"
        embedding = generator.generate_embedding(text)

        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (384,)
        assert np.all(np.isfinite(embedding))

    def test_generate_embedding_empty_string_raises_error(self, generator):
        """Test that empty string raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            generator.generate_embedding("")

        assert "non-empty string" in str(exc_info.value)

    def test_generate_embedding_none_raises_error(self, generator):
        """Test that None raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            generator.generate_embedding(None)

        assert "non-empty string" in str(exc_info.value)

    def test_generate_embedding_non_string_raises_error(self, generator):
        """Test that non-string input raises ValueError."""
        with pytest.raises(ValueError):
            generator.generate_embedding(123)


class TestBatchEmbeddingGeneration:
    """Tests for batch embedding generation."""

    @pytest.fixture
    def generator(self):
        """Create a generator instance for tests."""
        return EmbeddingGenerator()

    def test_generate_batch_embeddings_basic(self, generator):
        """Test basic batch embedding generation."""
        texts = [
            "First document about machine learning.",
            "Second document about artificial intelligence.",
            "Third document about natural language processing.",
        ]
        embeddings = generator.generate_batch_embeddings(texts)

        assert isinstance(embeddings, np.ndarray)
        assert embeddings.shape == (3, 384)
        assert embeddings.dtype == np.float32
        assert np.all(np.isfinite(embeddings))

    def test_generate_batch_embeddings_single_text(self, generator):
        """Test batch generation with single text."""
        texts = ["Single document."]
        embeddings = generator.generate_batch_embeddings(texts)

        assert embeddings.shape == (1, 384)
        assert np.all(np.isfinite(embeddings))

    def test_generate_batch_embeddings_large_batch(self, generator):
        """Test batch generation with larger batch."""
        texts = [f"Document number {i} with some content." for i in range(50)]
        embeddings = generator.generate_batch_embeddings(texts)

        assert embeddings.shape == (50, 384)
        assert np.all(np.isfinite(embeddings))

    def test_generate_batch_embeddings_empty_list_raises_error(self, generator):
        """Test that empty list raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            generator.generate_batch_embeddings([])

        assert "non-empty list" in str(exc_info.value)

    def test_generate_batch_embeddings_with_empty_string_raises_error(self, generator):
        """Test that list with empty string raises ValueError."""
        texts = ["Valid text", "", "Another valid text"]

        with pytest.raises(ValueError) as exc_info:
            generator.generate_batch_embeddings(texts)

        assert "non-empty strings" in str(exc_info.value)

    def test_generate_batch_embeddings_with_non_string_raises_error(self, generator):
        """Test that list with non-string raises ValueError."""
        texts = ["Valid text", 123, "Another valid text"]

        with pytest.raises(ValueError):
            generator.generate_batch_embeddings(texts)

    def test_generate_batch_embeddings_not_list_raises_error(self, generator):
        """Test that non-list input raises ValueError."""
        with pytest.raises(ValueError):
            generator.generate_batch_embeddings("Not a list")


class TestEmbeddingDimension:
    """Tests for embedding_dimension property."""

    def test_embedding_dimension_property(self):
        """Test embedding_dimension property returns correct value."""
        generator = EmbeddingGenerator()

        dim = generator.embedding_dimension
        assert isinstance(dim, int)
        assert dim == 384
        assert 384 <= dim <= 1536  # Within expected range

    def test_embedding_dimension_consistency(self):
        """Test that all embeddings have consistent dimension."""
        generator = EmbeddingGenerator()

        # Generate multiple embeddings
        embedding1 = generator.generate_embedding("First text")
        embedding2 = generator.generate_embedding("Second text")
        batch = generator.generate_batch_embeddings(["Third", "Fourth"])

        # All should have the same dimension
        assert embedding1.shape[0] == generator.embedding_dimension
        assert embedding2.shape[0] == generator.embedding_dimension
        assert batch.shape[1] == generator.embedding_dimension


class TestErrorHandling:
    """Tests for error handling in EmbeddingGenerator."""

    def test_model_loading_failure_logs_error(self):
        """Test that model loading failure is properly logged."""
        with pytest.raises(RuntimeError) as exc_info:
            EmbeddingGenerator(model_name="definitely-not-a-real-model-xyz")

        error_msg = str(exc_info.value)
        assert "Failed to load embedding model" in error_msg
        assert "definitely-not-a-real-model-xyz" in error_msg

    def test_embedding_generation_error_handling(self):
        """Test error handling during embedding generation."""
        generator = EmbeddingGenerator()

        # Test with invalid input types
        with pytest.raises(ValueError):
            generator.generate_embedding(None)

        with pytest.raises(ValueError):
            generator.generate_embedding("")

        with pytest.raises(ValueError):
            generator.generate_embedding(12345)


class TestBatchPerformance:
    """Tests for batch processing performance characteristics."""

    def test_batch_faster_than_sequential(self):
        """Test that batch processing is faster than sequential processing."""
        import time

        generator = EmbeddingGenerator()
        texts = [f"Document {i} with some content for testing." for i in range(20)]

        # Sequential processing
        start_sequential = time.time()
        for text in texts:
            generator.generate_embedding(text)
        sequential_time = time.time() - start_sequential

        # Batch processing
        start_batch = time.time()
        generator.generate_batch_embeddings(texts)
        batch_time = time.time() - start_batch

        # Batch should be faster (allowing some margin for variance)
        # We expect at least 2x speedup, but being conservative with 1.5x
        assert (
            batch_time < sequential_time / 1.5
        ), f"Batch processing ({batch_time:.3f}s) should be faster than sequential ({sequential_time:.3f}s)"
