# 04 — Repository Map: Every Folder and File

**Reading time:** ~15 minutes  
**Prerequisites:** [01](01-problem-and-big-picture.md)–[03](03-tools-and-citations.md)  
**Goal:** know what lives where, what is source code vs. generated data, how modules depend on each other, and which file to open for any question.

---

## 1. Annotated tree

```text
hybrid-rag-assistant/
│
├── .env.example                     # Template for local secrets/config. Copy to .env, add GEMINI_API_KEY.
├── .gitignore                       # Ignores .env, .venv/, storage/, caches, editor files.
├── .streamlit/
│   └── config.toml                  # Dark-only theme, minimal toolbar, telemetry off.
├── README.md                        # User-facing setup/run documentation.
├── requirements.txt                 # Python dependencies; CPU-only PyTorch index configured.
├── app.py                           # Entry point: Streamlit UI + CLI + retrieval evaluation.
│
├── data/
│   └── manuals/                     # The searchable corpus (3 synthetic Markdown manuals).
│       ├── esp32_pinout_reference.md
│       ├── inverter_fault_guide.md
│       └── router_ospf_troubleshooting.md
│
├── docs/                            # This study guide (not imported by the app).
│   ├── README.md
│   ├── 01-problem-and-big-picture.md
│   ├── 02-neural-networks-and-embeddings.md
│   ├── 03-tools-and-citations.md
│   ├── 04-repository-map.md
│   ├── 05-code-walkthrough-foundations.md
│   ├── 06-code-walkthrough-generation-and-pipeline.md
│   ├── 07-code-walkthrough-app-and-tests.md
│   ├── 08-one-question-end-to-end.md
│   ├── 09-testing-evaluation-and-troubleshooting.md
│   └── 10-interview-preparation.md
│
├── eval/
│   └── demo_queries.json            # 14 labelled retrieval questions + expected sources/terms.
│
├── src/                             # All importable application logic (no Streamlit code here).
│   ├── __init__.py                  # Package marker + __version__.
│   ├── config.py                    # Settings dataclass, env/.env loading, validation, secret normalization.
│   ├── text_utils.py                # Tokenizer, stopwords, content terms, numeric token helpers.
│   ├── ingest.py                    # Markdown section parsing, chunk splitting, Chunk metadata, manual discovery.
│   ├── manual_store.py              # Safe list/read/save/delete of manuals for the UI data manager.
│   ├── hybrid_index.py              # BM25 + MiniLM embeddings + FAISS + RRF + persistence/cache.
│   ├── generator.py                 # Gemini client wrapper, prompts, response extraction, error translation.
│   ├── verifier.py                  # Sentence splitting, citation/numeric/term checks, reports, feedback.
│   └── pipeline.py                  # End-to-end orchestration: retrieve → generate → verify → repair.
│
├── tests/
│   └── test_hybrid_rag.py           # 29 offline tests (pytest): retrieval, verifier, pipeline, config, files, errors.
│
├── storage/                         # GENERATED at runtime, git-ignored.
│   └── index/
│       ├── index.faiss              # Serialized FAISS inner-product index.
│       └── metadata.json            # Fingerprint, embedding model, chunk metadata, timestamps.
│
├── .venv/                           # GENERATED local virtual environment, git-ignored.
└── .env                             # GENERATED local secret/config file, git-ignored.
```

What is **committed to Git**: source, tests, docs, manuals, evaluation data, configuration templates, Streamlit config.  
What is **generated locally and ignored**: `.env`, `.venv/`, `storage/`, `__pycache__/`, `.pytest_cache/`.

---

## 2. The two ways to run the project

### 2.1 Web UI — `streamlit run app.py`

```text
streamlit run app.py
        │
        ▼
 app.py runs as a Streamlit script
        │
        ├─ _in_streamlit() → get_script_run_ctx(...) is not None
        ├─ run_streamlit_app()
        │      ├─ load_settings()          (src/config.py)
        │      ├─ RAGPipeline(...)         (src/pipeline.py)
        │      │      ├─ HybridIndex.load_or_build(...)   (uses cached index or builds one)
        │      │      ├─ GeminiGenerator(...) or None      (if API key missing)
        │      │      └─ CitationVerifier(...)
        │      ├─ sidebar configuration + rebuild button
        │      ├─ Ask view: pending loading state → pipeline.answer() → result tabs
        │      └─ Data files view: manual_store operations → pipeline.rebuild_index()
        │
        └─ st.session_state keeps pipeline, results, query, pending state across reruns
```

### 2.2 Command line — `python app.py ...`

```text
python app.py "question"
        │
        ▼
 app.py runs as a normal Python program
        │
        ├─ _in_streamlit() → False
        ├─ run_cli(argv)
        │      ├─ parse arguments (--retrieval-only, --json, --eval, --rebuild, --no-repair, --top-k)
        │      ├─ load_settings() + RAGPipeline(...)
        │      ├─ --eval: evaluate_retrieval(pipeline, queries)
        │      ├─ --retrieval-only: pipeline.retrieve() + print/JSON
        │      └─ otherwise: pipeline.answer() + print/JSON
        │
        └─ exit code: 0 success, 1 configuration/eval failure, 2 generation error
```

`app.py` imports Streamlit **only inside `run_streamlit_app`**, so CLI runs do not pay Streamlit's import cost. `_in_streamlit` uses `get_script_run_ctx(suppress_warning=True)` so bare CLI runs do not print Streamlit warnings.

---

## 3. Module dependency graph

Arrows mean "imports / uses".

```text
                         ┌────────────────┐
                         │  app.py        │
                         │  UI + CLI      │
                         └───────┬────────┘
             ┌───────────────────┼─────────────────────┐
             ▼                   ▼                     ▼
      ┌─────────────┐     ┌─────────────┐       ┌────────────────┐
      │ pipeline.py │     │ manual_store│       │ config.py      │
      └──────┬──────┘     │    .py      │       └────────────────┘
             │            └──────┬──────┘                ▲
   ┌─────────┼──────────┐        │                       │
   ▼         ▼          ▼        ▼                       │
generator  verifier  hybrid_index  ingest.py ───────────┘
   │          │          │            │
   │          │          ├────────────┘ (Chunk, load_chunks, manual_files)
   │          │          ▼
   │          │     text_utils.py ◄──── generator.py (INSUFFICIENT_CONTEXT)
   │          │          ▲
   │          └──────────┘ (tokenization, content terms)
   ▼
config.py (normalise_api_key)

External libraries:
  ingest.py        → none beyond stdlib
  manual_store.py  → ingest.SUPPORTED_SUFFIXES
  text_utils.py    → stdlib only
  config.py        → python-dotenv
  hybrid_index.py  → faiss, numpy, rank_bm25, sentence_transformers (lazy), torch (lazy)
  generator.py     → google-genai (lazy)
  verifier.py      → generator.SourcePassage
  pipeline.py      → all of the above + config + text_utils
  app.py           → pipeline, config, generator, ingest, hybrid_index, manual_store, streamlit (inside UI only)
```

### Why `text_utils.py` and `manual_store.py` exist

The requested target structure listed seven modules in `src/`. Two extra modules were added for separation of concerns:

- `text_utils.py` is shared by **both** retrieval (`hybrid_index.py`) and verification (`verifier.py`). Duplicating tokenization in both would risk them drifting apart.
- `manual_store.py` isolates filesystem safety (filename validation, size limits, atomic writes, last-file protection) from Streamlit UI code, so it can be unit-tested without a browser.

---

## 4. What each file is for (one line each)

| File | Responsibility |
| --- | --- |
| `src/config.py` | Turns `.env` + environment variables into a validated immutable `Settings` object. |
| `src/text_utils.py` | Lowercase tokenizer, stopword list, unique content terms, numeric token detection, `INSUFFICIENT_CONTEXT` constant. |
| `src/ingest.py` | Discovers manuals, parses Markdown headings (ignoring code fences), splits long sections with overlap, emits `Chunk` objects with stable IDs. |
| `src/manual_store.py` | Lists/reads/creates/replaces/deletes manual files safely and enforces limits. |
| `src/hybrid_index.py` | Builds/saves/loads BM25 + FAISS; embeds chunks with MiniLM; runs hybrid search with RRF. |
| `src/generator.py` | Builds grounded prompts, calls Gemini via `google-genai`, extracts text, converts errors to friendly exceptions. |
| `src/verifier.py` | Splits answer into sentences, checks citations/numbers/term support, builds verification reports and repair feedback. |
| `src/pipeline.py` | Wires retrieval, generation, verification, and repair; returns `RAGResult`. |
| `app.py` | Streamlit UI (Ask + Data files views), CLI, retrieval evaluation, Markdown CSS theme injection. |
| `tests/test_hybrid_rag.py` | Offline test suite with fake embedder/generator, 29 tests. |
| `eval/demo_queries.json` | 14 labeled retrieval questions for `--eval` and the UI demo dropdown. |
| `data/manuals/*.md` | Searchable corpus. |
| `.streamlit/config.toml` | Dark-only theme, minimal toolbar, usage stats off. |
| `.env.example` | Documents every environment variable; placeholder API key. |
| `requirements.txt` | Dependencies with CPU-only PyTorch extra index. |
| `README.md` | User/operator documentation. |
| `docs/*` | This study guide. |

---

## 5. Runtime data flow: where each piece of data lives

| Data | Produced by | Stored in | Lifetime |
| --- | --- | --- | --- |
| Raw manuals | Repository | `data/manuals/*.md` | Until user edits/removes |
| Chunks | `ingest.load_chunks` | In memory (`HybridIndex.chunks`) and in `metadata.json` | Rebuilt when fingerprint changes |
| BM25 statistics | `_build_bm25` | In memory only | Rebuilt on load/build |
| Chunk embeddings | `SentenceTransformerEmbedder.encode` | `index.faiss` + in memory | Cached on disk |
| Corpus fingerprint | `corpus_fingerprint` | `metadata.json` | Recomputed on each startup check |
| Retrieved passages | `HybridIndex.search` | `RAGResult.sources` / session state | Per query |
| Prompt | `build_user_prompt` | Sent to Gemini, not stored | Per request |
| Answer + reports | `GeminiGenerator.generate`, `CitationVerifier.verify` | `RAGResult`, Streamlit `session_state["result"]` | Until next query/view change |
| Query text | Streamlit widget | `session_state["query_text"]` | Session |
| Pending loading state | `run_streamlit_app` | `session_state["pending_action"]`, `pending_query` | Cleared after rerun |
| API key | User's `.env` / shell | `Settings.gemini_api_key` | Loaded at pipeline creation; never displayed |
| Data manager flash | `_render_data_manager` | `session_state["data_flash"]` | Survives one rerun |
| Hugging Face weights | `huggingface_hub` download | `~/.cache/huggingface/...` (environment-dependent) | Across projects |

---

## 6. Which file should I open for…?

| Question / task | Open |
| --- | --- |
| Change default model, timeout, top-k, chunk size, threshold | `src/config.py`, `.env.example` (and optionally `.env`) |
| Understand tokenization or stopwords | `src/text_utils.py` |
| Change chunking or Markdown heading behavior | `src/ingest.py` |
| Restrict uploads / change file size limit / add file type | `src/manual_store.py`, `SUPPORTED_SUFFIXES` in `src/ingest.py`, `app.py` uploader |
| Change retrieval fusion, candidate count, vector index type | `src/hybrid_index.py` |
| Change prompt wording or citation rules | `SYSTEM_INSTRUCTION`, `build_user_prompt` in `src/generator.py` |
| Change how Gemini errors are handled | `translate_gemini_error` in `src/generator.py` |
| Change verification rules or threshold semantics | `src/verifier.py` (threshold value itself is in config) |
| Change repair-loop behavior or best-draft selection | `src/pipeline.py` |
| Change UI styling, dark theme, tabs, data manager layout | `app.py` (`_APP_CSS`, render helpers), `.streamlit/config.toml` |
| Change CLI options or eval output | `app.py` (`_build_parser`, `run_cli`, `evaluate_retrieval`) |
| Add a test | `tests/test_hybrid_rag.py` |
| Add evaluation questions | `eval/demo_queries.json` |
| Add or edit knowledge | **Data files** view in the UI, or upload/create in `data/manuals/` |

---

## 7. Startup sequence in detail

### First ever run (no cached index)

1. `load_settings()` reads `.env`, resolves paths, validates values.
2. `RAGPipeline.__init__` creates `SentenceTransformerEmbedder("all-MiniLM-L6-v2")` (nothing loaded yet) and calls `HybridIndex.load_or_build`.
3. `load_or_build` computes a corpus fingerprint, tries `HybridIndex.load`; no cache exists → rebuild.
4. `HybridIndex.build`:
   - `load_chunks` → 43 chunks from 3 manuals.
   - `embedder.encode([chunk.embedding_text ...])` → downloads/loads MiniLM if needed, encodes on CPU, returns `(43, 384)` float32 normalized matrix.
   - creates `faiss.IndexFlatIP(384)`, adds vectors.
   - builds `BM25Okapi` over the 43 chunks.
   - `persist` writes `index.faiss` and `metadata.json` atomically.
5. `GeminiGenerator` is constructed if the API key exists; if missing, pipeline stores `None` so retrieval still works.
6. Streamlit renders the Ask view.

### Later runs (valid cached index)

- Steps 1–2 same.
- `load_or_build` computes fingerprint, loads `metadata.json` + `index.faiss`, validates format version, embedding model name, fingerprint, chunk count, dimension, vector count.
- BM25 is rebuilt from chunk metadata in memory (fast).
- MiniLM is **not loaded** until the first query needs a query vector. Merely opening the app or listing manuals does not load PyTorch.
- If metadata/index is corrupt, fingerprint changed, or embedding model changed, the cache is ignored and rebuilt.

### First query in a new session

1. `HybridIndex.search` tokenizes query for BM25, computes BM25 scores.
2. Calls `embedder.encode([query])` → this is when MiniLM is loaded into memory (a few seconds once).
3. FAISS searches top candidates.
4. RRF merges; top 5 returned.
5. UI pending state then calls Gemini, verifies, possibly repairs, and reruns to show results.

---

## 8. Configuration files and generated artifacts

| Path | Tracked? | Purpose |
| --- | --- | --- |
| `.env.example` | Yes | Template and documentation of environment variables; placeholder key only |
| `.env` | No | Real API key and overrides (created by user) |
| `.streamlit/config.toml` | Yes | Dark-only theme, hidden toolbar, disable telemetry |
| `storage/index/index.faiss` | No | Persisted vector index |
| `storage/index/metadata.json` | No | Persisted fingerprint + chunk data + model/dimension info |
| `.venv/` | No | Virtual environment (~2 GB mostly CPU PyTorch) |
| `~/.cache/huggingface/` | No (outside repo) | Downloaded MiniLM model files (~90 MB) |
| `__pycache__/`, `.pytest_cache/` | No | Python/pytest caches |
| `docs/` | Yes (if committed) | Study guide; not imported at runtime |

---

## 9. Check your understanding

1. Which file would you edit to change `MAX_REPAIR_ATTEMPTS` default? Which file reads the environment value?
2. Why does `app.py` not import Streamlit at module top level?
3. Which module creates `Chunk` objects, and which module serializes them to disk?
4. Where are BM25 statistics stored on disk?
5. What happens to `index.faiss` if the user uploads a new manual through the UI?
6. Which files are imported by both `hybrid_index.py` and `verifier.py`?
7. Why is `manual_store.py` separate from `app.py`?
8. Which artifact is git-ignored even though it is required for fast startup?
9. In the dependency graph, which module depends on `generator.SourcePassage`?
10. What two checks make the persisted index safe to reuse after code or data changes?

<details>
<summary>Answers</summary>

1. The default in `src/config.py` (`Settings.max_repair_attempts = 1`); `Settings.from_env` reads `MAX_REPAIR_ATTEMPTS`.
2. To keep CLI startup fast and avoid Streamlit runtime warnings when running `python app.py`; Streamlit is imported inside `run_streamlit_app`.
3. `src/ingest.py` defines and creates `Chunk`; `src/hybrid_index.py` persists them into `metadata.json`.
4. Nowhere. BM25 is rebuilt in memory from chunks when an index is loaded or built.
5. The data manager writes the file, then calls `pipeline.rebuild_index()`, which rebuilds and overwrites `storage/index/index.faiss` and `metadata.json`.
6. `text_utils.py` is imported by both. (`generator.py` is imported by `verifier.py` only for the `SourcePassage` dataclass.)
7. To isolate filename/upload/delete safety from UI code and make it unit-testable without Streamlit; it also keeps `app.py` smaller.
8. `storage/index/` (index + metadata) and `.venv/` are ignored; the model cache is outside the repo.
9. `src/verifier.py` imports `SourcePassage` from `src/generator.py`.
10. A SHA-256 fingerprint of manual bytes + chunk settings, and compatibility checks (format version, embedding model name, dimension, counts) in `HybridIndex.load`.

</details>

---

**Previous:** [03 — Tools and Citations](03-tools-and-citations.md)  
**Next:** [05 — Code Walkthrough: Foundations](05-code-walkthrough-foundations.md)
