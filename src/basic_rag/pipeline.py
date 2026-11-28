"""Ties the steps together: ingest (load → chunk → embed → index) and query (embed → retrieve → generate)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunker import Chunk, chunk_documents
from .loader import load_documents
from .vector_store import VectorStore


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[tuple[Chunk, float]]


def ingest(data_dir: str | Path, index_dir: str | Path, embedder, chunk_size: int = 500, chunk_overlap: int = 80) -> VectorStore:
    docs = load_documents(data_dir)
    chunks = chunk_documents(docs, chunk_size, chunk_overlap)
    vectors = embedder.embed([c.text for c in chunks])
    store = VectorStore(vectors.shape[1])
    store.add(chunks, vectors)
    store.save(index_dir, getattr(embedder, "model_name", "unknown"))
    print(f"Loaded {len(docs)} documents -> {len(chunks)} chunks -> {vectors.shape[1]}-dim vectors ({store.backend} index)")
    return store


class RAGPipeline:
    def __init__(self, store: VectorStore, embedder, generator, top_k: int = 4):
        self.store, self.embedder, self.generator, self.top_k = store, embedder, generator, top_k

    def retrieve(self, question: str) -> list[tuple[Chunk, float]]:
        query_vector = self.embedder.embed([question])[0]
        return self.store.search(query_vector, self.top_k)

    def ask(self, question: str) -> Answer:
        hits = self.retrieve(question)
        answer = self.generator.generate(question, [c for c, _ in hits])
        return Answer(question, answer, hits)
