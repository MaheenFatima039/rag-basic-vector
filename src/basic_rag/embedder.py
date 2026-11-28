"""Step 3 – Embedding.

Turns text into dense vectors with a Sentence-Transformers model
(default: all-MiniLM-L6-v2, 384 dimensions, runs on CPU). Vectors are
L2-normalised, so inner product == cosine similarity.
"""
from __future__ import annotations

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
        return np.asarray(vectors, dtype="float32")
