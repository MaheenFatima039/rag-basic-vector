"""Run a set of example questions in one go (models are loaded only once).

Usage:
    python demo.py                 # default example questions
    python demo.py --llm none      # retrieval only (fastest)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from basic_rag.embedder import Embedder  # noqa: E402
from basic_rag.generator import Generator  # noqa: E402
from basic_rag.pipeline import RAGPipeline  # noqa: E402
from basic_rag.vector_store import VectorStore  # noqa: E402

QUESTIONS = [
    "How many days of annual leave do full-time employees get?",
    "Who needs to approve an expense of $1,500?",
    "Which days am I expected in the office?",
    "How quickly must I report a lost laptop, and to whom?",
    "How long is the probation period?",
    "What is the CEO's favourite colour?",
]


def main() -> None:
    p = argparse.ArgumentParser(description="Run example questions through the basic RAG pipeline")
    p.add_argument("--index-dir", default="index")
    p.add_argument("--llm", choices=["hf", "groq", "openai", "none"], default="hf")
    p.add_argument("--top-k", type=int, default=4)
    a = p.parse_args()

    t0 = time.time()
    store, embed_model = VectorStore.load(a.index_dir)
    rag = RAGPipeline(store, Embedder(embed_model), Generator(a.llm), top_k=a.top_k)
    print(f"Models loaded in {time.time() - t0:.0f}s\n", flush=True)

    for q in QUESTIONS:
        t = time.time()
        r = rag.ask(q)
        print(f"Q: {r.question}\nA: {r.answer}", flush=True)
        for chunk, score in r.sources:
            print(f"   - {chunk.metadata['source']} (chunk {chunk.metadata['chunk']}, similarity {score:.3f})")
        print(f"   ({time.time() - t:.1f}s)\n", flush=True)


if __name__ == "__main__":
    main()
