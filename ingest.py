"""Build the vector index: load documents -> chunk -> embed -> save FAISS-ready index.

Usage:
    python ingest.py                       # uses data/handbook
    python ingest.py --data-dir my_docs --chunk-size 400 --chunk-overlap 60
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from basic_rag.embedder import DEFAULT_MODEL, Embedder  # noqa: E402
from basic_rag.pipeline import ingest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Index documents for the basic RAG pipeline")
    parser.add_argument("--data-dir", default="data/handbook", help="folder with .md/.txt/.pdf files")
    parser.add_argument("--index-dir", default="index", help="where to save the index")
    parser.add_argument("--embed-model", default=DEFAULT_MODEL)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    args = parser.parse_args()

    embedder = Embedder(args.embed_model)
    ingest(args.data_dir, args.index_dir, embedder, args.chunk_size, args.chunk_overlap)
    print(f"Index saved to '{args.index_dir}/'. Now run: python query.py \"your question\"")


if __name__ == "__main__":
    main()
