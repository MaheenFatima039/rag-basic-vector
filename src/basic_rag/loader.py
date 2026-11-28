"""Step 1 – Document loading.

Reads every .md, .txt and .pdf file in a folder and returns a list of
Document objects (text + metadata). PDF support uses pypdf.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".md", ".txt", ".pdf"}


@dataclass
class Document:
    text: str
    metadata: dict = field(default_factory=dict)


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader  # imported lazily so .md/.txt users don't need it

    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_documents(folder: str | Path) -> list[Document]:
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Document folder not found: {folder}")

    docs: list[Document] = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in SUPPORTED or not path.is_file():
            continue
        text = _read_pdf(path) if path.suffix.lower() == ".pdf" else path.read_text(encoding="utf-8")
        text = text.strip()
        if not text:
            continue
        title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.strip()), path.stem)
        docs.append(Document(text=text, metadata={"source": path.name, "title": title}))
    if not docs:
        raise ValueError(f"No supported documents ({', '.join(SUPPORTED)}) found in {folder}")
    return docs
