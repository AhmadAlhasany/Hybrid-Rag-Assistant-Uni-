# 03 — Tools, Libraries, and Citations

**Reading time:** ~25 minutes  
**Prerequisites:** [01](01-problem-and-big-picture.md), [02](02-neural-networks-and-embeddings.md)  
**Goal:** for every concept used in the repo, know which tool implements it, why that tool was chosen, and the official source you can cite.

Every entry below links to official documentation or the original paper. A consolidated reference list is at the end.

---

## 1. Tool-to-concept map (quick reference)

| Concept | Tool / resource | Where used in this repo |
| --- | --- | --- |
| Environment configuration | `python-dotenv`, `os.environ` | `src/config.py`, `.env.example` |
| Numeric arrays / vector math | NumPy | `src/hybrid_index.py` |
| CPU tensor runtime | PyTorch (CPU wheel) | Loaded by `sentence-transformers`; thread cap in `src/hybrid_index.py` |
| Pretrained embedding model | `all-MiniLM-L6-v2` via `sentence-transformers` | `SentenceTransformerEmbedder` |
| Model hosting/download | Hugging Face Hub / `huggingface_hub` | First-run download of MiniLM (cached locally) |
| Lexical ranking | `rank-bm25` (`BM25Okapi`) | `_build_bm25`, `HybridIndex.search` |
| Dense vector search | `faiss-cpu` (`IndexFlatIP`) | `HybridIndex.build/search/persist/load` |
| Rank fusion | RRF formula implemented directly | `HybridIndex.search` |
| Remote LLM generation | `google-genai` SDK → Gemini API | `GeminiGenerator` in `src/generator.py` |
| Web UI | Streamlit | `app.py` (`run_streamlit_app`, render helpers) |
| UI theme and toolbar config | Streamlit config (`.streamlit/config.toml`) | dark-only theme, `toolbarMode = "minimal"` |
| Automated tests | pytest | `tests/test_hybrid_rag.py` |
| HTTP client / timeouts / errors | `google-genai` + `httpx`-family stack (transitive) | configured in `GeminiGenerator._get_client`; mapped in `translate_gemini_error` |
| Text tokenization for search | Python `re` + custom stopword list | `src/text_utils.py` |
| File safety and atomic writes | Python `pathlib`, `os.replace`, `uuid` | `src/manual_store.py`, `src/hybrid_index.py` |
| Hashing / fingerprinting | Python `hashlib` (SHA-1 for chunk IDs, SHA-256 for index fingerprint) | `src/ingest.py`, `src/hybrid_index.py` |

---

## 2. Python and the standard library

The project requires **Python 3.10+**; 3.11+ is recommended because current releases of PyTorch, Streamlit, and Transformers require 3.11+ (pip selects older compatible wheels on 3.10). The code uses modern type hints such as `str | None`, `list[Chunk]`, and `from __future__ import annotations`.

Standard-library features used throughout:

- `dataclasses` (`@dataclass(frozen=True)`): compact immutable data containers such as `Chunk`, `Settings`, `SourcePassage`, `ClaimVerification`, `RAGResult`.  
  Docs: <https://docs.python.org/3/library/dataclasses.html>
- `pathlib.Path`: portable file and directory operations.  
  Docs: <https://docs.python.org/3/library/pathlib.html>
- `re`: tokenization, heading parsing, citation and sentence parsing.  
  Docs: <https://docs.python.org/3/library/re.html>
- `hashlib`: deterministic chunk IDs (SHA-1 prefix) and corpus fingerprint (SHA-256).  
  Docs: <https://docs.python.org/3/library/hashlib.html>
- `json`: the persisted metadata and CLI JSON output.
- `argparse`: CLI options in `app.py`.
- `logging`: library-style logging; `app.py` configures the level when CLI runs.
- `threading`: lazy, thread-safe client creation for `GeminiGenerator`.
- `time.perf_counter`: latency measurements.
- `collections.defaultdict`, `collections.abc.Sequence`: data structures and typing protocols.
- `os.replace`, `uuid.uuid4`: atomic file writes via a temporary file.

---

## 3. `python-dotenv` — secrets and configuration

- Project: <https://github.com/theskumar/python-dotenv>
- Used in: `src/config.py` (`load_dotenv`)

`.env` stores local configuration such as `GEMINI_API_KEY`. `load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)` reads it **without overriding real environment variables** — so a value exported in the shell or CI wins.

Why not hardcode the API key? Secrets in source control can leak; `.gitignore` excludes `.env`, `.env.example` contains only a placeholder, and `Settings.public_dict()` omits the key. `normalise_api_key` treats empty strings and obvious placeholders (`your_gemini_api_key_here`, `changeme`, etc.) as missing.

---

## 4. NumPy — arrays and vector operations

- Docs: <https://numpy.org/doc/stable/>

Used in `src/hybrid_index.py`:

- `np.asarray(self._bm25.get_scores(query_terms), dtype=np.float64)` wraps BM25 scores.
- `np.argsort(-lexical_scores, kind="stable")` ranks chunks by score; stable sorting keeps deterministic tie order.
- Embedding matrices are forced to contiguous `np.float32`: `np.ascontiguousarray(vectors, dtype=np.float32)`. FAISS expects float32, uses half the memory of float64, and contiguous memory is efficient.
- Shape checks (`matrix.ndim != 2`, `matrix.shape[1]`) catch bad embedder output early.

Do you need NumPy for the math intuition? No, but every vector matrix handed to FAISS is a NumPy array.

---

## 5. PyTorch (CPU-only) and Hugging Face

### 5.1 PyTorch

- Docs: <https://pytorch.org/docs/stable/index.html>
- CPU wheel index used by `requirements.txt`: <https://download.pytorch.org/whl/cpu/>

PyTorch is the tensor/deep-learning runtime that actually executes MiniLM's neural network forward passes. The project never imports `torch` at module top level: `SentenceTransformerEmbedder._load` imports it lazily when the embedding model is first loaded.

`requirements.txt` begins with:

```text
--extra-index-url https://download.pytorch.org/whl/cpu
```

This makes pip install `torch==...+cpu` instead of the multi-gigabyte CUDA-enabled build. The CPU wheel is still sizeable (hundreds of MB extracted), but no GPU or CUDA libraries are required.

Why limit threads? In `_load`:

```python
torch.set_num_threads(min(self.max_threads, max(1, os.cpu_count() or 1)))  # max_threads=4
torch.set_num_interop_threads(1)
```

This keeps CPU usage predictable on shared machines and servers. (`set_num_interop_threads` can only be called once before parallel work begins; a `RuntimeError` is caught and ignored.)

### 5.2 Hugging Face Hub and Transformers

- Hub docs: <https://huggingface.co/docs/hub/index>
- Transformers docs: <https://huggingface.co/docs/transformers/index>

When `SentenceTransformer("all-MiniLM-L6-v2", device="cpu")` runs for the first time, `huggingface_hub` downloads the model configuration, tokenizer, and weights (about 90 MB) into the local Hugging Face cache. Later runs reuse the cache. `app.py` sets environment defaults to keep logs quiet (`HF_HUB_DISABLE_PROGRESS_BARS`, `HF_HUB_VERBOSITY=error`, `TRANSFORMERS_VERBOSITY=error`, `TOKENIZERS_PARALLELISM=false`).

You can also set `HF_TOKEN` if you hit anonymous rate limits; this project does not require it.

---

## 6. `sentence-transformers` and `all-MiniLM-L6-v2`

- Sentence Transformers docs: <https://www.sbert.net/>
- Pretrained models overview: <https://www.sbert.net/docs/sentence_transformer/pretrained_models.html>
- Original paper: Reimers & Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks* (2019), [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)
- Model card: <https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2>
- MiniLM paper: Wang et al., *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers* (2020), [arXiv:2002.10957](https://arxiv.org/abs/2002.10957)

Used in `src/hybrid_index.py`:

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer(self.model_name, device="cpu")
vectors = model.encode(
    list(texts),
    batch_size=32,
    show_progress_bar=False,
    convert_to_numpy=True,
    normalize_embeddings=True,
)
```

Why `sentence-transformers`?

- It loads a Transformer encoder plus the correct **pooling** configuration and outputs one normalized vector per text, instead of raw per-token vectors.
- It is designed for semantic search and runs comfortably on CPU with the MiniLM family.
- It is widely used and well documented; the "bi-encoder" design lets us precompute chunk embeddings.

Why this model?

- Small (≈22.7M parameters), fast on CPU, 384-dimensional output.
- Good general-purpose semantic similarity for English technical text.
- Distilled from a larger Transformer via MiniLM-style self-attention distillation, giving a strong quality/size trade-off.

Name anatomy: **all**-MiniLM-**L6**-v**2** = 6-layer MiniLM, version 2, 384-d embeddings, max sequence length 256 word pieces.

---

## 7. `rank-bm25` — lexical retrieval

- GitHub: <https://github.com/dorianbrown/rank_bm25>
- PyPI: <https://pypi.org/project/rank-bm25/>
- BM25 source paper: Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009), [doi:10.1561/1500000019](https://doi.org/10.1561/1500000019)
- Background textbook (free online): Manning, Raghavan & Schütze, *Introduction to Information Retrieval* — <https://nlp.stanford.edu/IR-book/>

Used in `src/hybrid_index.py`:

```python
from rank_bm25 import BM25Okapi

corpus = [search_tokens(chunk.embedding_text) for chunk in chunks]
bm25 = BM25Okapi(corpus)

scores = bm25.get_scores(search_tokens(query))
```

Key implementation details:

- `BM25Okapi` expects a list of tokenized documents.
- Our `search_tokens` returns lowercased words/numbers with stopwords removed, preserving negations.
- `BM25Okapi` computes document frequencies and IDF values from the corpus at construction time.
- For a term that appears in every document, the classic IDF formula is negative. `rank-bm25` floors those values, but scores can still be zero or negative. The project only keeps candidates with **score > 0** so non-matches do not get arbitrary RRF credit.
- BM25 is built from the saved `chunks` whenever an index is loaded; it is not stored on disk because it is cheap to reconstruct.
- BM25 is in-memory and exact.

---

## 8. FAISS — dense vector indexing

- Wiki: <https://github.com/facebookresearch/faiss/wiki>
- Choosing an index: <https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index>
- Paper: Johnson, Douze & Jégou, *Billion-scale similarity search with GPUs* (2019), [arXiv:1702.08734](https://arxiv.org/abs/1702.08734)

Used in `src/hybrid_index.py`:

```python
import faiss

index = faiss.IndexFlatIP(dimension)   # exact inner-product index
index.add(matrix)                      # matrix: normalized float32 embeddings
scores, indices = index.search(query_vector, k)
faiss.write_index(index, path)
loaded = faiss.read_index(path)
```

Why FAISS?

- Battle-tested C++/Python similarity-search library.
- `IndexFlatIP` is exact and trivial for small corpora, while the same API can be swapped to IVF/HNSW later if the corpus grows.
- Stores and loads indexes easily.

Why `IndexFlatIP`?

- `Flat` = brute-force exact search, no approximation.
- `IP` = inner product; with L2-normalized vectors, inner product = cosine similarity.
- At 43 chunks (or even thousands), exact search is faster and simpler than tuning an approximate index.

Production note: `faiss-cpu` includes prebuilt CPU wheels. The index file is tiny here (≈116 KB for the whole `storage/index/` directory).

---

## 9. Reciprocal Rank Fusion (RRF)

- Paper: Cormack, Clarke & Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods* (SIGIR 2009), [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114)

There is no RRF library here; the formula is about ten lines in `HybridIndex.search`:

```python
score[index] += 1.0 / (self.rrf_k + rank)   # rrf_k = 60
```

Why implement directly? It is simple, transparent, easy to test, and avoids a dependency. Why RRF at all? BM25 scores and cosine similarities have incompatible scales; RRF uses only the rank positions from each retriever, making fusion scale-free.

---

## 10. Google Gemini via the `google-genai` SDK

- Python SDK documentation: <https://googleapis.github.io/python-genai/>
- Python SDK GitHub: <https://github.com/googleapis/python-genai>
- Gemini API developer docs: <https://ai.google.dev/gemini-api/docs>
- Models: <https://ai.google.dev/gemini-api/docs/models>
- Rate limits: <https://ai.google.dev/gemini-api/docs/rate-limits>
- Troubleshooting / error codes: <https://ai.google.dev/gemini-api/docs/troubleshooting>
- Get a free API key: <https://aistudio.google.com/apikey>

Used in `src/generator.py`:

```python
from google import genai
from google.genai import types

client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(
        timeout=int(timeout_seconds * 1000),              # milliseconds
        retry_options=types.HttpRetryOptions(attempts=1), # no hidden retries
    ),
)

response = client.models.generate_content(
    model=self.model,                       # default "gemini-3.5-flash-lite"
    contents=user_prompt,
    config=types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.1,
        max_output_tokens=2048,
    ),
)
```

Design choices explained:

- **Official SDK, not raw HTTP:** authentication, request schema, and response parsing are handled by Google's library.
- **Configurable model:** `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`; switching models requires no code changes.
- **Timeout in milliseconds:** `GEMINI_TIMEOUT_SECONDS` (default 45) is multiplied by 1000 for `HttpOptions.timeout`.
- **SDK retries disabled (`attempts=1`):** by default the SDK retries retryable statuses (408, 429, 500, 502, 503, 504, 529) up to five attempts with exponential backoff. That could silently wait minutes and spend quota. Setting attempts to 1 makes failures surface immediately to our own friendly error messages.
- **Error translation:** `translate_gemini_error` maps SDK/HTTP/network exceptions to custom exceptions: `RateLimitError` (429/quota), `GeneratorTimeoutError` (408/504/timeouts), `GeneratorAuthError` (401/403/invalid key), and `GeneratorError` (bad model 404, 5xx, empty response, blocked prompt, etc.).
- **Thinking parts:** `_extract_response_text` skips candidate parts marked `thought=True` and falls back to `prompt_feedback.block_reason` or finish reasons if no text exists, including a specific hint for `MAX_TOKENS`.
- **Free tier:** Google AI Studio offers a free tier for Gemini API keys with per-model rate limits. Limits change over time; see the rate-limits page. When quota is hit, the app returns a 429-friendly message rather than crashing.
- **No local generation:** the SDK sends HTTPS requests; Gemini itself runs remotely. Only MiniLM runs locally.

Why `gemini-3.5-flash-lite`? It is a lightweight, low-latency Gemini model suitable for short grounded answers, and at the time of writing this project's tests/live runs used it successfully. Set `GEMINI_MODEL=gemini-flash-latest` or another available model if your key has access to a different one.

---

## 11. Streamlit — the web UI

- Docs: <https://docs.streamlit.io/>
- Session state: <https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state>
- Forms: <https://docs.streamlit.io/develop/api-reference/execution-flow/st.form>
- File uploader: <https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader>
- Theming: <https://docs.streamlit.io/develop/concepts/configuration/theming>

Streamlit turns a Python script into a web app. Every interaction triggers a **rerun** of the script from top to bottom, and `st.session_state` survives between reruns.

Used features:

- `st.set_page_config`, `st.title`, `st.caption`, `st.sidebar`, `st.radio`, `st.selectbox`, `st.form`, `st.form_submit_button`, `st.text_area`, `st.tabs`, `st.expander`, `st.dataframe`, `st.file_uploader`, `st.code`, `st.checkbox`, `st.column`/`st.columns`, `st.spinner`, `st.rerun`, `st.stop`.
- `st.session_state` stores the pipeline instance, query text, current view, pending loading state, results, retrieval previews, and flash messages.
- `st.file_uploader` accepts `.md`, `.markdown`, `.txt`, and on current Streamlit versions `max_upload_size=1` (1 MB). The uploader is inside a form with `clear_on_submit=True`; the backend independently validates the same 1 MB limit.
- `.streamlit/config.toml` sets:
  - `[browser] gatherUsageStats = false`
  - `[client] toolbarMode = "minimal"` (hides Deploy/developer toolbar)
  - `[theme] base = "dark"` with custom colors, so the app is dark-only.
- `_APP_CSS` in `app.py` supplies Inter and JetBrains Mono fonts, tuned font sizes, dark surfaces, pill radio navigation, custom primary button styling (`kind="primaryFormSubmit"` in current Streamlit), and a spinner on disabled primary form buttons.
- The pending-action pattern makes loading states reliable: first rerun saves `pending_action`/`pending_query` and calls `st.rerun()`; the next run renders disabled buttons labelled "Generating answer…" / "Retrieving passages…" with a spinner and performs the blocking work; a final rerun restores buttons and shows the result.

Caveat: Streamlit's internal DOM attributes (`data-testid`, `kind` values) are not a stable public API. The CSS is written defensively with fallbacks where practical; if a future Streamlit release renames an attribute, styling may need adjustment even though functionality still works. The `max_upload_size` and `st.code(height=..., wrap_lines=...)` parameters are similarly guarded with `TypeError` fallbacks for older Streamlit versions.

---

## 12. pytest — automated tests

- Docs: <https://docs.pytest.org/en/stable/>

Used in `tests/test_hybrid_rag.py`:

- `pytest.fixture` for shared helpers (`hashing_embedder`, `built_index`, autouse environment cleanup).
- `tmp_path` / `tmp_path_factory` for isolated indexes and manual directories.
- `monkeypatch` to delete/set environment variables in config tests.
- `pytest.raises` for error paths.
- `pytest.approx` for floating-point RRF comparisons.
- Fixtures and tests never call Gemini or download MiniLM (except an optional SDK client construction test that makes no network request).
- `pytest.importorskip("google.genai")` guards the SDK client construction test.

No `pytest.ini` or `pyproject.toml` is needed; the test file inserts the project root into `sys.path` so plain `pytest` works from any directory.

---

## 13. Data and evaluation infrastructure

- **`eval/demo_queries.json`** — hand-written retrieval questions with `id`, `category`, `query`, `expected_source`, `expected_terms`. Evaluated by `evaluate_retrieval` in `app.py`.
- **`data/manuals/*.md`** — synthetic Markdown manuals. The ESP32 content follows Espressif's public ESP32-DevKitC V4 documentation: <https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32/esp32-devkitc/user_guide.html>; AuroraDrive and NimbusOS are fictional.
- **Git/GitHub** — repository hosting; `.gitignore` excludes `.env`, `.venv/`, `storage/`, caches, and editor files.

---

## 14. Consolidated references and citations

### Papers

1. Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
2. Vaswani et al. (2017). *Attention Is All You Need.* [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
3. Devlin et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
4. Reimers & Gurevych (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)
5. Wang et al. (2020). *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers.* [arXiv:2002.10957](https://arxiv.org/abs/2002.10957)
6. Robertson & Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* [doi:10.1561/1500000019](https://doi.org/10.1561/1500000019)
7. Cormack, Clarke & Büttcher (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114)
8. Johnson, Douze & Jégou (2019). *Billion-scale similarity search with GPUs.* [arXiv:1702.08734](https://arxiv.org/abs/1702.08734)

### Official documentation and project pages

9. Google Gen AI Python SDK: <https://googleapis.github.io/python-genai/>
10. Gemini API documentation: <https://ai.google.dev/gemini-api/docs>
11. Gemini API rate limits: <https://ai.google.dev/gemini-api/docs/rate-limits>
12. Google AI Studio API keys: <https://aistudio.google.com/apikey>
13. Sentence Transformers: <https://www.sbert.net/>
14. `all-MiniLM-L6-v2` model card: <https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2>
15. Hugging Face Hub docs: <https://huggingface.co/docs/hub/index>
16. Hugging Face Transformers docs: <https://huggingface.co/docs/transformers/index>
17. `rank-bm25`: <https://github.com/dorianbrown/rank_bm25>
18. FAISS wiki: <https://github.com/facebookresearch/faiss/wiki>
19. FAISS index selection guide: <https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index>
20. Streamlit docs: <https://docs.streamlit.io/>
21. Streamlit session state: <https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state>
22. Streamlit forms: <https://docs.streamlit.io/develop/api-reference/execution-flow/st.form>
23. Streamlit file uploader: <https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader>
24. Streamlit theming: <https://docs.streamlit.io/develop/concepts/configuration/theming>
25. PyTorch docs: <https://pytorch.org/docs/stable/index.html>
26. PyTorch CPU wheels: <https://download.pytorch.org/whl/cpu/>
27. NumPy docs: <https://numpy.org/doc/stable/>
28. python-dotenv: <https://github.com/theskumar/python-dotenv>
29. pytest docs: <https://docs.pytest.org/en/stable/>
30. *Introduction to Information Retrieval* (free online): <https://nlp.stanford.edu/IR-book/>
31. Jay Alammar, *The Illustrated Transformer*: <https://jalammar.github.io/illustrated-transformer/>
32. Espressif ESP32-DevKitC V4 user guide: <https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32/esp32-devkitc/user_guide.html>

> Links were checked during writing; DOI and some university pages may reject automated requests but open normally in a browser.

---

## 15. Check your understanding

1. Which library turns text into dense embeddings, and which library searches those embeddings?
2. Which two libraries power `grep`-style lexical matching here, and what does each contribute?
3. Why does `requirements.txt` include the PyTorch CPU index URL? What would happen without it?
4. What is the role of `python-dotenv` and why is `override=False` important?
5. Why does `GeminiGenerator` set `retry_options=types.HttpRetryOptions(attempts=1)`?
6. Which Streamlit feature allows results and the pending loading state to survive script reruns?
7. Which two environment variables quiet Hugging Face/Transformers logs in `app.py`?
8. What does `faiss.IndexFlatIP` mean, and why is it sufficient for 43 chunks?
9. Where is RRF implemented — in a library or in our code?
10. Which paper would you cite for sentence embeddings, and which for MiniLM distillation?

<details>
<summary>Answers</summary>

1. `sentence-transformers` (MiniLM) creates embeddings; `faiss-cpu` searches them.
2. `rank-bm25` computes BM25 scores; our `text_utils` tokenizer/stopword filter prepares tokens. `rank-bm25` handles IDF/TF/length normalization.
3. It points pip at CPU-only PyTorch wheels so a huge CUDA-enabled PyTorch and NVIDIA libraries are not downloaded; without it, installation on Linux pulls GPU dependencies.
4. It loads `.env` into environment variables. `override=False` keeps real shell/CI variables higher priority than the file.
5. To disable the SDK's default five exponential-backoff retries so our own errors appear immediately and quota is not silently spent.
6. `st.session_state`.
7. `HF_HUB_DISABLE_PROGRESS_BARS`, `HF_HUB_VERBOSITY` (and also `TRANSFORMERS_VERBOSITY`, `TOKENIZERS_PARALLELISM` for related warnings/threading).
8. Flat index using exact inner-product search. With 43 chunks and normalized 384-d vectors, brute force is tiny and exact.
9. In our code (`HybridIndex.search`), no extra library.
10. Sentence-BERT (Reimers & Gurevych, 2019) for sentence embeddings; Wang et al., 2020 for MiniLM distillation.

</details>

---

**Previous:** [02 — Neural Networks and Embeddings](02-neural-networks-and-embeddings.md)  
**Next:** [04 — Repository Map](04-repository-map.md)
