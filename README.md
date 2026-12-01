# Basic Vector RAG: HR Handbook Q&A

A **naive (basic) Retrieval-Augmented Generation** system. It answers questions about a company employee handbook by retrieving the most relevant passages with dense vector search and passing them to a language model as context.

This repository is implementation **1 of 2** for the RAG assignment. The second implementation, *Hybrid RAG with BM25 + dense retrieval + cross-encoder reranking*, lives in a separate repository: [rag-hybrid-rerank](https://github.com/MaheenFatima039/rag-hybrid-rerank).

---

## ▶️ Run it as an app

![Basic Vector RAG app demo](docs/app_demo.gif)

*Screen recording of the app answering questions with a Groq-hosted LLM. Each answer comes with the retrieved chunks and their cosine similarity.*

| Answer + sources | Retirement question → benefits policy |
|---|---|
| ![Lost laptop answer](docs/app_lost_laptop.png) | ![Retirement answer](docs/app_retirement.png) |

### Start the app

**1. Install** (once):
```bash
pip install -r requirements.txt
```

**2. Add your Groq key** (once). Copy `.env.example` to a new file named `.env` and paste your free key from [console.groq.com/keys](https://console.groq.com/keys):
```
GROQ_API_KEY=gsk_your_key_here
```
`.env` is git-ignored, so the key never goes to GitHub. You can also paste the key in the app's sidebar instead.

**3. Open the app**, using any of these:
- **Windows:** double-click **`run_app.bat`**
- **Any OS:** `python app.py`
- or `streamlit run app.py`

The app opens in your browser at http://localhost:8501. In the sidebar, choose a Groq model; `llama-3.3-70b-versatile` gives the best answers. To run without a key, choose the local flan-t5 model or Retrieval only.


---

## Approach

Basic RAG is the classic "retrieve-then-read" pipeline:

```mermaid
flowchart LR
    subgraph Indexing["Indexing (offline, ingest.py)"]
        A[Documents<br/>.md / .txt / .pdf] --> B[Loader]
        B --> C[Recursive chunker<br/>500 chars, 80 overlap]
        C --> D[Embedding model<br/>all-MiniLM-L6-v2]
        D --> E[(FAISS index<br/>IndexFlatIP)]
    end
    subgraph Querying["Querying (online, query.py)"]
        Q[User question] --> QE[Embed question]
        QE --> S{Cosine similarity<br/>top-k search}
        E --> S
        S --> P[Prompt = instructions<br/>+ top-k chunks + question]
        P --> L[LLM<br/>flan-t5-base / OpenAI-compatible]
        L --> ANS[Answer + sources]
    end
```

| Stage | What happens | Where in the code |
|---|---|---|
| **1. Load** | Reads every `.md`, `.txt` and `.pdf` file and keeps the file name and title as metadata. | `src/basic_rag/loader.py` |
| **2. Chunk** | A recursive splitter breaks text on paragraphs, then lines, then sentences, then words, to make chunks of about 500 characters. Consecutive chunks overlap by 80 characters, so a fact that falls on a boundary isn't lost. | `src/basic_rag/chunker.py` |
| **3. Embed** | Each chunk becomes a 384-dimensional vector from `sentence-transformers/all-MiniLM-L6-v2`. The vectors are L2-normalised. | `src/basic_rag/embedder.py` |
| **4. Index** | The vectors go into a FAISS `IndexFlatIP`: an exact inner-product search, which equals cosine similarity for normalised vectors. The index and chunks are saved to `index/`. If FAISS isn't installed, a NumPy fallback gives identical results. | `src/basic_rag/vector_store.py` |
| **5. Retrieve** | The question is embedded with the same model, and the `top_k` (default 4) most similar chunks are returned. | `src/basic_rag/pipeline.py` |
| **6. Generate** | The chunks are placed in a grounded prompt ("answer ONLY from the context…"), and the LLM writes the answer. Sources are printed with their similarity scores. | `src/basic_rag/generator.py` |

**Strengths:** simple, fast, and it captures meaning, so "time off" matches "annual leave".
**Limitations:** exact keywords, codes and numbers aren't always matched well, and there's no second-pass relevance check. The hybrid RAG repository addresses both.

## Document collection

`data/handbook/` contains six policy documents for **Northwind Analytics**, a **fictional** company. They were written as sample data for this project.

| File | Topic |
|---|---|
| `01_leave_policy.md` | Annual, sick, parental, bereavement leave |
| `02_remote_work.md` | Hybrid schedule, working abroad, home-office allowance |
| `03_expenses.md` | Expense approval limits, travel, meals, mileage |
| `04_it_security.md` | Passwords, data classification, incident reporting |
| `05_onboarding.md` | First week, buddy programme, probation |
| `06_benefits.md` | Health, retirement match, bonus, wellbeing |

To use your own documents, drop `.md`, `.txt` or `.pdf` files into a folder and pass `--data-dir your_folder` to `ingest.py`.

## Project structure

```
rag-basic-vector/
├── data/handbook/          # document collection
├── src/basic_rag/
│   ├── loader.py           # 1. load documents
│   ├── chunker.py          # 2. recursive chunking with overlap
│   ├── embedder.py         # 3. sentence-transformers embeddings
│   ├── vector_store.py     # 4. FAISS index (+ NumPy fallback), save/load
│   ├── generator.py        # 6. prompt building + LLM back-ends
│   └── pipeline.py         # ingest() and RAGPipeline (5. retrieve + 6. generate)
├── tests/test_pipeline.py  # offline tests (no model downloads)
├── ingest.py               # CLI: build the index
├── app.py                  # Streamlit web app (Groq / local LLM)
├── run_app.bat / run_app.sh # double-click launchers for the app
├── .env.example            # template for your GROQ_API_KEY
├── docs/                   # screenshots and demo GIF
├── query.py                # CLI: ask questions
├── demo.py                 # run example questions in one go
└── requirements.txt
```

## Setup

You need **Python 3.10–3.12**. The first run downloads about 1 GB of models (the embedding model and flan-t5-base), and after that everything runs offline on CPU.

```bash
git clone https://github.com/MaheenFatima039/rag-basic-vector.git
cd rag-basic-vector

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### Dependencies

| Package | Purpose |
|---|---|
| `sentence-transformers` | Embedding model (all-MiniLM-L6-v2) |
| `faiss-cpu` | Vector index and similarity search |
| `transformers`, `torch`, `sentencepiece` | Local generator model (google/flan-t5-base) |
| `numpy` | Vector maths and the fallback index |
| `pypdf` | Reading PDF documents |
| `openai` | Groq and other OpenAI-compatible LLM APIs, including a local Ollama server |
| `streamlit` | The web app (`app.py`) |
| `pytest` *(optional)* | Running the tests |

## Running it

**1. Build the index** (run it once, and again whenever the documents change):

```bash
python ingest.py
```

```
Loaded 6 documents -> N chunks -> 384-dim vectors (faiss index)
Index saved to 'index/'. Now run: python query.py "your question"
```

**2. Ask questions:**

```bash
python query.py "How many days of annual leave do full-time employees get?"
python query.py "What is the hotel limit in London?" --show-context
python query.py            # interactive mode, type 'exit' to quit
python demo.py             # runs 6 example questions in one go (models load once)
```

The output shows the answer followed by the chunks it was based on:

```
Q: How many days of annual leave do full-time employees get?
A: <generated answer>

Sources:
  - 01_leave_policy.md (chunk 0, similarity 0.7xx)
  - ...
```

### Choosing the language model

| Option | Command | Notes |
|---|---|---|
| Local Hugging Face model *(default)* | `python query.py "..."` | `google/flan-t5-base`: free, no API key, CPU. Pick another seq2seq model with `--llm-model google/flan-t5-large` |
| OpenAI | `set LLM_API_KEY=sk-...` then `python query.py "..." --llm openai` | Default model is `gpt-4o-mini`. Change it with `--llm-model` or `LLM_MODEL` |
| Ollama (local, free) | `set LLM_BASE_URL=http://localhost:11434/v1` and `set LLM_MODEL=llama3.2`, then `--llm openai` | Run `ollama pull llama3.2` first |
| Groq (free key) | `set GROQ_API_KEY=gsk_...`, then `python query.py "..." --llm groq` | Default model `llama-3.3-70b-versatile`; change it with `--llm-model` |
| Other compatible APIs | Set `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`, then `--llm openai` | Any OpenAI-compatible endpoint works |
| Retrieval only | `python query.py "..." --llm none` | Returns the best passage, which is handy for checking retrieval |

(On macOS/Linux, use `export VAR=value` instead of `set VAR=value`.)

### Options

| Script | Flag | Default | Meaning |
|---|---|---|---|
| `ingest.py` | `--data-dir` | `data/handbook` | Folder of documents |
| | `--chunk-size` / `--chunk-overlap` | 500 / 80 | Chunking parameters, in characters |
| | `--embed-model` | all-MiniLM-L6-v2 | Any sentence-transformers model |
| `query.py` | `--top-k` | 4 | Number of chunks given to the LLM |
| | `--llm` | `hf` | `hf`, `openai` or `none` |
| | `--show-context` | off | Print the retrieved chunks |

## Example results

Output of `python demo.py` on a Windows laptop (CPU only, default models, about 1–2 seconds per question after a 22-second model load):

| Question | Answer (flan-t5-base) | Top source (similarity) |
|---|---|---|
| How many days of annual leave do full-time employees get? | 22 | 01_leave_policy.md (0.707) |
| Who needs to approve an expense of $1,500? | your line manager ⚠️ | 03_expenses.md (0.444) |
| Which days am I expected in the office? | Tuesdays and Thursdays | 02_remote_work.md (0.432) |
| How quickly must I report a lost laptop, and to whom? | IT service desk within 1 hour of discovering it | 04_it_security.md (0.479) |
| How long is the probation period? | 6 months | 05_onboarding.md (0.673) |
| What is the CEO's favourite colour? | I don't know | *(max similarity only 0.164)* |

**Observations:**
- Retrieval found the right policy document as the top source for every question.
- The unanswerable question got low similarity scores (below 0.17), and the model correctly said it didn't know.
- ⚠️ The $1,500 expense answer is incomplete. The policy requires the line manager **and** the department head. The right chunk was retrieved, but the small flan-t5-base model read the approval tiers only partly. This shows the limits of basic RAG with a small generator. A stronger generator (`--llm openai`, or `--llm-model google/flan-t5-large`) should handle multi-part answers like this better. The hybrid RAG repository addresses the retrieval side with reranking.

## Web app details

The app is described [at the top of this README](#️-run-it-as-an-app). A few more details:
- It reads `GROQ_API_KEY` from `.env` or the environment. You can also paste the key in the sidebar; it stays in your browser session and is never saved.
- After you enter a key, the model list loads live from Groq, so new Groq models show up automatically.
- `python query.py "your question" --llm groq` uses Groq from the command line too.

## Tests

```bash
pytest -q
```

The tests use a small hashing embedder and a fake LLM, so they run in under a second and need no downloads. They check loading, chunk sizes and overlap, saving and loading the index, and that an expense question retrieves the expense policy.

## Example questions to try

- How many days of sick leave do I get, and when do I need a doctor's note?
- Who needs to approve an expense of $1,500?
- Which days am I expected in the office?
- How quickly must I report a lost laptop, and to whom?
- How long is the probation period?
- What does the company match for retirement contributions?
- What is the CEO's favourite colour? *(not in the documents, so it should answer "I don't know")*

## License

MIT
