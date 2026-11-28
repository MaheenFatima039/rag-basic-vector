"""Offline tests: they use a tiny hashing embedder and a fake LLM, so they run in a second with no model downloads."""
import sys
from pathlib import Path

import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from basic_rag.chunker import chunk_documents  # noqa: E402
from basic_rag.generator import build_prompt  # noqa: E402
from basic_rag.loader import Document, load_documents  # noqa: E402
from basic_rag.pipeline import RAGPipeline, ingest  # noqa: E402
from basic_rag.vector_store import VectorStore  # noqa: E402


class HashEmbedder:
    """Bag-of-words hashing embedder - deterministic stand-in for a real model."""
    model_name = "hash-test"

    def embed(self, texts):
        out = np.zeros((len(texts), 256), dtype="float32")
        for i, t in enumerate(texts):
            for w in t.lower().replace("?", " ").replace(".", " ").split():
                out[i, zlib.crc32(w.encode()) % 256] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class EchoGenerator:
    def generate(self, question, chunks):
        return chunks[0].text if chunks else ""


def test_loader_reads_handbook():
    docs = load_documents(ROOT / "data" / "handbook")
    assert len(docs) == 6
    assert all(d.metadata["source"].endswith(".md") for d in docs)


def test_chunker_respects_size_and_overlap():
    doc = Document(text=" ".join(f"word{i}" for i in range(600)), metadata={"source": "x"})
    chunks = chunk_documents([doc], chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 3
    assert all(len(c.text) <= 200 + 40 + 1 for c in chunks)
    assert chunks[1].text.split()[0] in chunks[0].text  # overlap carried over


def test_end_to_end_retrieval(tmp_path):
    emb = HashEmbedder()
    store = ingest(ROOT / "data" / "handbook", tmp_path, emb, chunk_size=400, chunk_overlap=60)
    reloaded, model = VectorStore.load(tmp_path)
    assert model == "hash-test" and len(reloaded.chunks) == len(store.chunks)

    rag = RAGPipeline(reloaded, emb, EchoGenerator(), top_k=3)
    result = rag.ask("What is the hotel limit per night in major cities?")
    assert result.sources[0][0].metadata["source"] == "03_expenses.md"


def test_prompt_contains_context_and_question():
    chunk = chunk_documents([Document("Annual leave is 22 days.", {"source": "a.md", "title": "Leave"})])[0]
    prompt = build_prompt("How much leave?", [chunk])
    assert "Annual leave is 22 days." in prompt and "How much leave?" in prompt
