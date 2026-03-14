"""Document storage and retrieval module."""

from .endee_client import EndeeClient, EndeeConnectionError
from .models import Document, SearchResult
from .document_store import DocumentStore

__all__ = [
    "EndeeClient",
    "EndeeConnectionError",
    "Document",
    "SearchResult",
    "DocumentStore",
]
