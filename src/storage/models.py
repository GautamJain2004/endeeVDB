"""
Data models for document storage and search results.

This module defines the core data structures used throughout the semantic search system:
- Document: Represents a document with its text, embedding, and metadata
- SearchResult: Represents a search result with similarity score and ranking
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict

import numpy as np


@dataclass
class Document:
    """
    Represents a document in the semantic search system.

    Attributes:
        doc_id: Unique identifier (UUID string)
        text: Original document text
        embedding: Vector embedding (numpy array)
        metadata: Additional metadata (title, source, etc.)
        timestamp: Ingestion timestamp
    """

    doc_id: str
    text: str
    embedding: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize document to dictionary for storage.

        Returns:
            Dictionary representation with embedding as list
        """
        return {
            "doc_id": self.doc_id,
            "text": self.text,
            "embedding": (
                self.embedding.tolist()
                if isinstance(self.embedding, np.ndarray)
                else self.embedding
            ),
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        """
        Deserialize document from dictionary.

        Args:
            data: Dictionary containing document data

        Returns:
            Document instance
        """
        return cls(
            doc_id=data["doc_id"],
            text=data["text"],
            embedding=np.array(data["embedding"], dtype=np.float32),
            metadata=data.get("metadata", {}),
            timestamp=(
                datetime.fromisoformat(data["timestamp"])
                if isinstance(data.get("timestamp"), str)
                else data.get("timestamp", datetime.now())
            ),
        )


@dataclass
class SearchResult:
    """
    Represents a search result from semantic search.

    Attributes:
        doc_id: Document identifier
        text: Document text
        similarity_score: Cosine similarity score (0-1)
        metadata: Document metadata
        rank: Result ranking (1-based)
    """

    doc_id: str
    text: str
    similarity_score: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    rank: int = 0

    def __lt__(self, other: "SearchResult") -> bool:
        """
        Compare search results by similarity score for sorting.

        Higher similarity scores are considered "less than" to enable
        descending sort order (highest scores first).

        Args:
            other: Another SearchResult to compare with

        Returns:
            True if this result should come before other in sorted order
        """
        return self.similarity_score > other.similarity_score
