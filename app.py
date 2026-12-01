"""Streamlit web app for the Basic Vector RAG.

Run (any of these opens the app in your browser):
    python app.py
    streamlit run app.py
    double-click run_app.bat (Windows)

Put your Groq API key in a .env file (see .env.example) or paste it in the sidebar (free at https://console.groq.com/keys) for
high-quality answers from Llama, or use the local flan-t5 model with no key.
"""
import os
import sys
import time
from pathlib import Path


# ---------- run as an app: `python app.py` starts the Streamlit server and opens the browser ----------
def _inside_streamlit() -> bool:
    try:
        from streamlit import runtime
        return runtime.exists()
    except Exception:
        return False


if __name__ == "__main__" and not _inside_streamlit():
    import subprocess

    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]]))


def _load_env_file(path: Path) -> None:
    """Read KEY=VALUE lines from .env (e.g. GROQ_API_KEY) so the key doesn't have to be pasted every time."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                if value.strip():
                    os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


ROOT = Path(__file__).parent
_load_env_file(ROOT / ".env")

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))

from basic_rag.embedder import DEFAULT_MODEL, Embedder  # noqa: E402
from basic_rag.generator import GROQ_BASE_URL, GROQ_DEFAULT_MODEL, Generator  # noqa: E402
from basic_rag.pipeline import RAGPipeline, ingest  # noqa: E402
from basic_rag.vector_store import VectorStore  # noqa: E402

DATA_DIR, INDEX_DIR = ROOT / "data" / "handbook", ROOT / "index"
EXAMPLES = [
    "How many days of annual leave do full-time employees get?",
    "Who needs to approve an expense of $1,500?",
    "Which days am I expected in the office?",
    "How quickly must I report a lost laptop, and to whom?",
    "What does the company match for retirement contributions?",
]

st.set_page_config(page_title="Basic Vector RAG · HR Handbook", page_icon="📘", layout="wide")


# ---------- cached resources (loaded once per session) ----------
@st.cache_resource(show_spinner="Loading the embedding model and index…")
def load_store():
    embedder = Embedder(DEFAULT_MODEL)
    if not (INDEX_DIR / "chunks.json").exists():
        ingest(DATA_DIR, INDEX_DIR, embedder)
    store, _ = VectorStore.load(INDEX_DIR)
    return store, embedder


@st.cache_resource(show_spinner="Loading the answer model…")
def load_generator(backend: str, model: str | None, api_key: str | None):
    return Generator(backend, model, api_key=api_key)


@st.cache_data(ttl=3600, show_spinner=False)
def groq_models(api_key: str) -> list[str]:
    from openai import OpenAI

    ids = [m.id for m in OpenAI(base_url=GROQ_BASE_URL, api_key=api_key).models.list().data]
    chat = [i for i in ids if not any(x in i for x in ("whisper", "tts", "guard", "embed"))]
    return sorted(chat, key=lambda i: (i != GROQ_DEFAULT_MODEL, i))


# ---------- sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    choice = st.radio("Answer model", ["Groq (cloud, best quality)", "flan-t5 (local, no key)", "Retrieval only"])
    backend = {"Groq (cloud, best quality)": "groq", "flan-t5 (local, no key)": "hf", "Retrieval only": "none"}[choice]
    api_key, model = None, None
    if backend == "groq":
        api_key = st.text_input("Groq API key", value=os.getenv("GROQ_API_KEY", ""), type="password",
                                help="Free key from console.groq.com/keys. It stays in this browser session only.")
        if api_key and api_key == os.getenv("GROQ_API_KEY"):
            st.caption("✅ Key loaded from .env")
        if api_key:
            try:
                model = st.selectbox("Groq model", groq_models(api_key))
            except Exception as e:  # bad key or no internet
                st.error(f"Could not reach Groq: {e}")
                api_key = None
        else:
            st.info("Paste your Groq key to enable answers.")
    top_k = st.slider("Chunks retrieved (top-k)", 1, 8, 4)
    st.divider()
    st.caption("**Pipeline:** load → chunk (500 chars, 80 overlap) → MiniLM embeddings (384-d) → FAISS cosine search → LLM")
    if st.button("🗑️ Clear chat"):
        st.session_state.history = []

# ---------- main ----------
st.title("📘 Basic Vector RAG")
st.write("Ask anything about the **Northwind Analytics** employee handbook (a fictional company). "
         "The app retrieves the most similar passages with vector search and answers **only** from them.")

store, embedder = load_store()
ready = backend != "groq" or bool(api_key)
generator = load_generator(backend, model, api_key) if ready else None

st.session_state.setdefault("history", [])
cols = st.columns(len(EXAMPLES))
clicked = None
for col, q in zip(cols, EXAMPLES):
    if col.button(q, use_container_width=True):
        clicked = q

question = st.chat_input("Ask a question about the handbook…") or clicked
if question and ready:
    rag = RAGPipeline(store, embedder, generator, top_k=top_k)
    t = time.time()
    with st.spinner("Retrieving and answering…"):
        result = rag.ask(question)
    st.session_state.history.append({"q": question, "a": result.answer, "sources": result.sources,
                                     "secs": time.time() - t, "model": generator.model_name})
elif question:
    st.warning("Add your Groq API key in the sidebar first (or switch to the local model).")

for turn in reversed(st.session_state.history):
    with st.chat_message("user"):
        st.write(turn["q"])
    with st.chat_message("assistant"):
        st.write(turn["a"])
        st.caption(f"{turn['model']} · {turn['secs']:.1f}s")
        with st.expander(f"📄 {len(turn['sources'])} retrieved chunks"):
            st.dataframe(pd.DataFrame([{"source": c.metadata["source"], "chunk": c.metadata["chunk"],
                                        "similarity": round(s, 3)} for c, s in turn["sources"]]),
                         hide_index=True, use_container_width=True)
            for c, s in turn["sources"]:
                st.markdown(f"**{c.metadata['source']}** · chunk {c.metadata['chunk']} · similarity {s:.3f}")
                st.code(c.text, language=None, wrap_lines=True)
