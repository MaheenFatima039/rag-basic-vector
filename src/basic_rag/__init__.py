"""Basic (naive) Retrieval-Augmented Generation: chunk → embed → vector search → generate."""
from .chunker import Chunk, chunk_documents
from .loader import Document, load_documents
from .pipeline import Answer, RAGPipeline, ingest
from .vector_store import VectorStore

__all__ = ["Answer", "Chunk", "Document", "RAGPipeline", "VectorStore", "chunk_documents", "ingest", "load_documents"]
