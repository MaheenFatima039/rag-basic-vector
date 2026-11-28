"""Step 4 – Indexing and retrieval.

Stores chunk vectors in a FAISS `IndexFlatIP` (exact inner-product search;
with normalised vectors this is cosine similarity). If FAISS is not
installed, a NumPy brute-force index with identical results is used instead.
The index and chunk texts are saved to disk so ingestion only runs once.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .chunker import Chunk

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover - depends on environment
    faiss = None


class VectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.chunks: list[Chunk] = []
        self._vectors = np.zeros((0, dim), dtype="float32")
        self._index = faiss.IndexFlatIP(dim) if faiss else None

    @property
    def backend(self) -> str:
        return "faiss" if self._index is not None else "numpy"

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.chunks.extend(chunks)
        self._vectors = np.vstack([self._vectors, vectors])
        if self._index is not None:
            self._index.add(vectors)

    def search(self, query_vector: np.ndarray, k: int = 4) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        k = min(k, len(self.chunks))
        q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype="float32")
        if self._index is not None:
            scores, ids = self._index.search(q, k)
            scores, ids = scores[0], ids[0]
        else:
            sims = self._vectors @ q[0]
            ids = np.argsort(-sims)[:k]
            scores = sims[ids]
        return [(self.chunks[int(i)], float(s)) for i, s in zip(ids, scores)]

    # ---------- persistence ----------
    def save(self, folder: str | Path, model_name: str) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self._vectors)
        meta = {"model": model_name, "dim": self.dim,
                "chunks": [{"id": c.id, "text": c.text, "metadata": c.metadata} for c in self.chunks]}
        (folder / "chunks.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path) -> tuple["VectorStore", str]:
        folder = Path(folder)
        if not (folder / "chunks.json").exists():
            raise FileNotFoundError(f"No index found in {folder}. Run `python ingest.py` first.")
        meta = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        store = cls(meta["dim"])
        chunks = [Chunk(**c) for c in meta["chunks"]]
        store.add(chunks, np.load(folder / "vectors.npy"))
        return store, meta["model"]
