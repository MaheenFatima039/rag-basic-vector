"""Ask questions against the indexed documents.

Usage:
    python query.py "How many days of annual leave do I get?"
    python query.py                      # interactive mode
    python query.py "..." --llm openai   # use an OpenAI-compatible API (see README)
    python query.py "..." --llm none     # retrieval only, no LLM
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from basic_rag.embedder import Embedder  # noqa: E402
from basic_rag.generator import Generator  # noqa: E402
from basic_rag.pipeline import RAGPipeline  # noqa: E402
from basic_rag.vector_store import VectorStore  # noqa: E402


def show(result, show_context: bool) -> None:
    print(f"\nQ: {result.question}\nA: {result.answer}\n")
    print("Sources:")
    for chunk, score in result.sources:
        print(f"  - {chunk.metadata['source']} (chunk {chunk.metadata['chunk']}, similarity {score:.3f})")
        if show_context:
            print("    " + chunk.text.replace("\n", "\n    ")[:600] + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the basic RAG pipeline")
    parser.add_argument("question", nargs="?", help="question to ask (omit for interactive mode)")
    parser.add_argument("--index-dir", default="index")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--llm", choices=["hf", "groq", "openai", "none"], default="hf")
    parser.add_argument("--llm-model", default=None, help="override the generator model name")
    parser.add_argument("--show-context", action="store_true", help="print the retrieved chunks")
    args = parser.parse_args()

    store, embed_model = VectorStore.load(args.index_dir)
    rag = RAGPipeline(store, Embedder(embed_model), Generator(args.llm, args.llm_model), top_k=args.top_k)

    if args.question:
        show(rag.ask(args.question), args.show_context)
        return
    print("Interactive mode - type a question, or 'exit' to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit", ""}:
            break
        show(rag.ask(question), args.show_context)


if __name__ == "__main__":
    main()
