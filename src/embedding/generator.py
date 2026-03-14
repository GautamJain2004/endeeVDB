"""Embedding generator using sentence-transformers for text vectorization."""

from typing import List

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from utils.logger import get_logger, log_with_context


class EmbeddingGenerator:
    """Converts text into vector embeddings using pre-trained models.

    This class uses sentence-transformers library to generate embeddings
    for text documents. It supports both single text and batch processing,
    with optional GPU acceleration via PyTorch.

    Attributes:
        model_name: Name of the sentence-transformers model
        model: Loaded SentenceTransformer model instance
        _embedding_dimension: Dimensionality of generated embeddings
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize the embedding generator with specified model.

        Args:
            model_name: Name of the sentence-transformers model to use.
                       Default is "all-MiniLM-L6-v2" (384 dimensions).

        Raises:
            RuntimeError: If model loading fails due to network issues,
                         insufficient memory, or model not found.
        """
        self.model_name = model_name
        self.logger = get_logger("EmbeddingGenerator")

        try:
            log_with_context(
                self.logger,
                "info",
                f"Loading embedding model: {model_name}",
                {"model_name": model_name},
            )

            # Load the model with error handling
            self.model = SentenceTransformer(model_name)

            # Determine device (GPU if available, otherwise CPU)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(device)

            # Cache the embedding dimension
            self._embedding_dimension = self.model.get_sentence_embedding_dimension()

            log_with_context(
                self.logger,
                "info",
                f"Successfully loaded model on {device}",
                {
                    "model_name": model_name,
                    "dimension": self._embedding_dimension,
                    "device": device,
                },
            )

        except Exception as e:
            error_msg = f"Failed to load embedding model '{model_name}'"
            log_with_context(
                self.logger,
                "error",
                error_msg,
                {
                    "model_name": model_name,
                    "error": str(e),
                    "error_type": type(e).__name__,
                },
            )
            raise RuntimeError(
                f"{error_msg}: {str(e)}. "
                "Please check your internet connection, available memory, "
                "and verify the model name is correct."
            ) from e

    def generate_embedding(self, text: str) -> np.ndarray:
        """Generate embedding vector for a single text input.

        This method converts text into a dense vector representation using the
        pre-trained sentence transformer model. The resulting embedding captures
        semantic meaning and can be used for similarity comparisons.

        Args:
            text: Input text to convert to embedding

        Returns:
            NumPy array containing the embedding vector with shape (dimension,)
            All values are guaranteed to be finite (no NaN or Inf)

        Raises:
            ValueError: If text is empty or None
            RuntimeError: If embedding generation fails
        """
        if not text or not isinstance(text, str):
            raise ValueError("Text must be a non-empty string")

        try:
            # Generate embedding using the model
            # convert_to_numpy=True ensures we get a numpy array instead of tensor
            # show_progress_bar=False for cleaner output on single text
            embedding = self.model.encode(
                text, convert_to_numpy=True, show_progress_bar=False
            )

            # Validate that all values are finite (no NaN or Inf)
            # This is critical for downstream vector operations
            if not np.all(np.isfinite(embedding)):
                raise RuntimeError("Generated embedding contains non-finite values")

            # Convert to float32 for memory efficiency and compatibility
            return embedding.astype(np.float32)

        except Exception as e:
            error_msg = "Failed to generate embedding for text"
            log_with_context(
                self.logger,
                "error",
                error_msg,
                {
                    "text_length": len(text),
                    "error": str(e),
                    "error_type": type(e).__name__,
                },
            )
            raise RuntimeError(f"{error_msg}: {str(e)}") from e

    def generate_batch_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts efficiently.

        Batch processing is 5-10x faster than processing texts sequentially
        due to parallelization and optimized matrix operations. This method
        is recommended when processing multiple documents.

        Args:
            texts: List of text strings to convert to embeddings

        Returns:
            NumPy array with shape (num_texts, dimension) containing embeddings
            Each row corresponds to one input text in the same order

        Raises:
            ValueError: If texts list is empty or contains invalid entries
            RuntimeError: If batch embedding generation fails
        """
        if not texts or not isinstance(texts, list):
            raise ValueError("Texts must be a non-empty list")

        if not all(isinstance(t, str) and t for t in texts):
            raise ValueError("All texts must be non-empty strings")

        try:
            log_with_context(
                self.logger,
                "info",
                f"Generating embeddings for batch of {len(texts)} texts",
                {"batch_size": len(texts)},
            )

            # Generate embeddings in batch for efficiency
            # show_progress_bar only for large batches (>100 items)
            # batch_size=32 is optimal for most hardware configurations
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=len(texts) > 100,  # Show progress for large batches
                batch_size=32,  # Optimal batch size for performance
            )

            # Validate all embeddings have finite values
            # This ensures no NaN or Inf values that could break downstream operations
            if not np.all(np.isfinite(embeddings)):
                raise RuntimeError("Generated embeddings contain non-finite values")

            log_with_context(
                self.logger,
                "info",
                f"Successfully generated {len(embeddings)} embeddings",
                {"batch_size": len(texts), "embedding_shape": embeddings.shape},
            )

            # Convert to float32 for memory efficiency
            return embeddings.astype(np.float32)

        except Exception as e:
            error_msg = "Failed to generate batch embeddings"
            log_with_context(
                self.logger,
                "error",
                error_msg,
                {
                    "batch_size": len(texts),
                    "error": str(e),
                    "error_type": type(e).__name__,
                },
            )
            raise RuntimeError(f"{error_msg}: {str(e)}") from e

    @property
    def embedding_dimension(self) -> int:
        """Return the dimensionality of embeddings produced by this generator.

        Returns:
            Integer dimension of embedding vectors (e.g., 384 for all-MiniLM-L6-v2)
        """
        if self._embedding_dimension is None:
            raise RuntimeError("Embedding dimension not initialized")
        return self._embedding_dimension
