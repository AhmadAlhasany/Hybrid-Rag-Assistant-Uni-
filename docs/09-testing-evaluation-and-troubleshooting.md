# 09 — Testing, Evaluation, Operations, and Troubleshooting

**Reading time:** ~20–25 minutes  
**Prerequisites:** [08 — One Question End to End](08-one-question-end-to-end.md)  
**Goal:** be able to install, run, test, evaluate, debug, and extend the project — and explain the operational choices in an interview.

---

## 1. Setup and run commands

All commands assume the project root:

```bash
cd /home/ahmad/projects/Uni/hybrid-rag-assistant
```

### 1.1 First-time setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
# edit .env and set GEMINI_API_KEY=...
```

- `requirements.txt` uses `--extra-index-url https://download.pytorch.org/whl/cpu`, so pip installs CPU-only PyTorch. The virtual environment is about 2 GB on disk, mostly PyTorch's CPU libraries; no GPU is required.
- MiniLM (~90 MB) downloads from Hugging Face on the first embedding call and is cached by Hugging Face.
- Get a free API key at <https://aistudio.google.com/apikey>.

### 1.2 Run the web UI

```bash
streamlit run app.py
# or without activating the venv:
.venv/bin/python -m streamlit run app.py
```

Open <http://localhost:8501>.

| Symptom | Cause | Fix |
| --- | --- | --- |
| `streamlit: command not found` | Virtual environment not active; `streamlit` is in `.venv/bin`, not globally | `source .venv/bin/activate`, or run `.venv/bin/python -m streamlit run app.py` |
| Browser shows an old UI/config | Streamlit process started before `.env` or config change | Stop and restart Streamlit |

### 1.3 Run the CLI

```bash
# Retrieval only — no API key needed
python app.py --retrieval-only "Which ESP32 pins are input-only?"
python app.py --retrieval-only --json "Which ESP32 pins are input-only?"

# Full verified answer — needs GEMINI_API_KEY
python app.py "What causes F01 overcurrent on an AuroraDrive AD-400 and how do I diagnose it?"
python app.py --json "How do I clear the AD-400 fault history?"
python app.py --no-repair "What causes F01?"

# Rebuild index
python app.py --rebuild

# Retrieval evaluation
python app.py --eval
python app.py --eval eval/demo_queries.json --top-k 3
python app.py --eval --json
```

Exit codes:

| Code | Meaning |
| ---: | --- |
| 0 | Success (including all eval queries passing) |
| 1 | Configuration/settings error, ingestion/corpus error, index error, or one or more eval misses |
| 2 | Generation error (`GeneratorError` family: missing key, rate limit, timeout, auth, bad model, 5xx, empty response) |

Running `python app.py` with no arguments prints CLI help.

---

## 2. Tests

```bash
python -m pytest -q
```

At the time of writing: **29 passed in ~0.5–0.6 s**.

Properties of the suite:

- No network, no Gemini call, no API key, no MiniLM download. It uses `HashingEmbedder` (deterministic hashed bag-of-words) and `FakeGenerator` (scripted responses).
- Builds temporary indexes with `tmp_path` / `tmp_path_factory`.
- Clears config environment variables before each test so a developer's shell or `.env` cannot affect assertions.
- Covers ingestion/chunking, tokenization, hybrid search + RRF formula, all 14 demo queries, persistence/cache invalidation/corruption recovery, verifier pass/fail modes, Gemini error translation, SDK client construction (no network), config parsing/validation, manual store operations, pipeline repair and abstention behavior, and manual re-indexing.

See file 07 for the complete list of tests and what each proves.

### 2.1 What pytest does *not* cover

- Actual Gemini answer quality, latency, and live API compatibility.
- Actual MiniLM semantic quality beyond the demo query check.
- Streamlit rendering, CSS, browser layout, file uploader widget behavior.
- Install steps on another machine.

For those, use the evaluation, live run, and UI checks below.

---

## 3. Retrieval evaluation in detail

```bash
python app.py --eval
```

At the time of writing:

```text
Retrieval evaluation: 14/14 passed (source recall@5 14/14, term coverage 14/14)
  [PASS] inv-f01-cause: inverter_fault_guide.md (rank 1), terms 2/2
  ...
  [PASS] ospf-acl-multicast: router_ospf_troubleshooting.md (rank 1), terms 3/3
```

### 3.1 What is measured

For each query in `eval/demo_queries.json`:

1. Run hybrid retrieval for top `k` (default `RAG_TOP_K = 5`).
2. **Source hit:** at least one retrieved chunk comes from `expected_source`.
3. **Source rank:** the rank (1–5) of the first chunk from that source.
4. **Term coverage:** every `expected_terms` string appears (case-insensitive, whitespace-normalized substring) somewhere in the combined text of retrieved chunks from the expected source.
5. **Pass:** source hit AND all expected terms found.

Aggregate metrics:

- `source_hits / total`: source recall@k (fraction of queries whose expected manual appears in top k).
- `term_hits / total`: how many queries retrieved all required evidence terms.
- `passed / total`: both conditions for each query.

With the real MiniLM model, all 14 queries place the expected source at **rank 1** and retrieve all expected terms.

### 3.2 Why this is a *retrieval* evaluation, not an answer evaluation

It checks whether the right evidence is available to the generator, not whether Gemini writes a good sentence. Generation and citation quality are checked by the live verifier and test suite; the retrieval eval isolates the local retrieval half and needs no API key.

### 3.3 Adding an evaluation query

Append to `eval/demo_queries.json` under `"queries"`:

```json
{
  "id": "my-new-id",
  "category": "optional label",
  "query": "Your question here?",
  "expected_source": "one_of_the_three_manual_filenames.md",
  "expected_terms": ["exact phrase from the manual", "another term"]
}
```

Use short, stable phrases that actually appear in the manual (case-insensitive). The UI demo dropdown automatically includes the new query; tests assert the file still has 14 queries only because that is the bundled count — if you add queries, update the `== 14` assertion in `test_every_demo_query_retrieves_expected_source_and_terms` accordingly.

---

## 4. Configuration reference

Configuration is read once when a pipeline is created. Restart the UI/CLI to apply changes.

| Variable | Default | Meaning | Operational effect |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | none | API key | Without it, generation is disabled; retrieval, eval, data manager still work |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model name | Must support `generateContent` for your key; change if 404/unsupported |
| `GEMINI_TIMEOUT_SECONDS` | `45` | HTTP timeout, seconds | Converted to milliseconds in `HttpOptions.timeout`; 408/504/timeouts map to timeout error |
| `GEMINI_MAX_OUTPUT_TOKENS` | `2048` | Output cap | Increase if finish reason `MAX_TOKENS` cuts off answer |
| `GEMINI_TEMPERATURE` | `0.1` | Sampling randomness | Lower = more deterministic; must be 0–2 |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local embedding model | Changing invalidates cache; 384-d model expected by output shape |
| `RAG_TOP_K` | `5` | Passages sent to LLM/citations | More passages = more context, larger prompt, more potential distractors |
| `RAG_CANDIDATE_K` | `12` | Candidates per retriever before RRF | Must be ≥ top_k; larger = broader fusion candidates |
| `RAG_CHUNK_SIZE` | `1000` | Max characters per chunk | Part of fingerprint → rebuild; smaller = more precise chunks, more chunks |
| `RAG_CHUNK_OVERLAP` | `160` | Overlap chars | Part of fingerprint → rebuild; must be < chunk_size |
| `RAG_RRF_K` | `60` | RRF smoothing constant | No rebuild needed; larger = flatter rank weighting |
| `VERIFICATION_THRESHOLD` | `0.45` | Minimum content-term overlap | Higher = stricter verifier, more repair attempts |
| `MAX_REPAIR_ATTEMPTS` | `1` | Repair generations after fail | 0 = no repair; more = higher token usage/latency |
| `MANUALS_DIR` | `data/manuals` | Corpus directory | Relative to project root |
| `INDEX_DIR` | `storage/index` | Cache directory | Relative to project root |
| `LOG_LEVEL` | `WARNING` (CLI) | Python logging level | `INFO` shows cache/build details |

Validation ranges are enforced in `Settings.__post_init__`; invalid text or out-of-range values raise `ValueError` naming the variable (for example `RAG_TOP_K must be at least 1.`).

---

## 5. Index cache and invalidation operations

The index lives in `storage/index/`:

- `index.faiss` — FAISS vectors.
- `metadata.json` — format version, SHA-256 fingerprint, built_at, embedding model, dimension, chunk size/overlap, chunk count, full chunk metadata.

### When does it rebuild?

- Manual added/removed/edited (bytes or filename changed) → fingerprint changes.
- `RAG_CHUNK_SIZE` or `RAG_CHUNK_OVERLAP` changes → fingerprint changes.
- `EMBEDDING_MODEL` changes → metadata `embedding_model` mismatch.
- Cache missing or corrupt (bad JSON, unreadable FAISS, wrong counts/dimension).
- `--rebuild` or UI "Rebuild local index" or any data-manager mutation → forced rebuild.
- `RAG_RRF_K`, `GEMINI_MODEL`, `RAG_TOP_K`, thresholds → **no rebuild** (search/generation settings only).

### Manual operations

```bash
# Force rebuild from CLI
python app.py --rebuild

# Delete cache and let next run rebuild automatically
rm -rf storage/index

# Inspect metadata (no secrets are stored)
python - <<'PY'
import json
m = json.load(open("storage/index/metadata.json"))
print({k: m[k] for k in m if k != "chunks"})
print("chunks:", len(m["chunks"]))
PY
```

### Is it safe to commit the index?

No — it is git-ignored. It can be regenerated from manuals and code, and committing binary artifacts would bloat the repo. The Hugging Face model cache is outside the repo and also not committed.

---

## 6. Manual file manager rules

| Rule | Value / behavior |
| --- | --- |
| Supported types | `.md`, `.markdown`, `.txt` (case-insensitive suffix check) |
| Encoding | UTF-8 (BOM stripped via `utf-8-sig`); invalid bytes rejected |
| Maximum size | 1,000,000 bytes (~0.95 MiB); uploader UI also sets `max_upload_size=1` MB when supported |
| Filename | Last path component only; ≤120 chars; starts with letter/digit; letters, digits, dots, underscores, spaces, hyphens; must end in supported suffix |
| Hidden names | Leading dot rejected |
| Duplicates | Upload rejects unless "Replace files with the same name" is checked; new-file form never overwrites |
| Empty files | Rejected by both upload/new-file path (`content.strip()` empty) |
| Writes | Temporary file in the same directory + `os.replace` (atomic) |
| Delete | Requires UI confirmation; refuses to delete the last remaining manual |
| Scope | Manager lists/modifies only direct children of `data/manuals/`; ingestion still recursively reads supported files in subdirectories |
| After mutation | `pipeline.rebuild_index()` runs immediately; stored answer/preview is cleared because citations may be stale |

If a manual has an empty body after parsing (for example only whitespace), ingestion skips it with a warning. If no chunks remain overall, `IngestError` is raised and the rebuild fails with a user-facing message.

---

## 7. Error handling reference

### Setup / local retrieval

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `GEMINI_API_KEY is not configured...` | No `.env`, placeholder value, or key unset | Copy `.env.example` to `.env`, set key, restart; retrieval still works without it |
| `Manuals directory does not exist` / `No manuals found` | Wrong `MANUALS_DIR` or empty data folder | Check path; use Data files to add a manual |
| `Could not load embedding model ...` | First-run download blocked / no network / cache missing | Check Hugging Face access, retry, set `HF_TOKEN` if rate-limited |
| `ModuleNotFoundError` | Dependencies not installed in active environment | Activate `.venv` and `pip install -r requirements.txt` |
| `streamlit: command not found` | Venv not active | `source .venv/bin/activate` or `.venv/bin/python -m streamlit run app.py` |
| Index stale after manual edit | Fingerprint changed (should auto-rebuild) | Restart/refetch; force with `python app.py --rebuild` or sidebar button |

### Gemini API

| Error class / message | Condition | What to do |
| --- | --- | --- |
| `MissingAPIKeyError` | Key missing/placeholder | Configure key; use `--retrieval-only` meanwhile |
| `RateLimitError` | 429, `RESOURCE_EXHAUSTED`, quota/rate-limit wording | Wait, switch `GEMINI_MODEL`, reduce queries (`MAX_REPAIR_ATTEMPTS=0` halves calls when drafts fail); free tier limits vary by model |
| `GeneratorTimeoutError` | HTTP 408/504, timeout exception/text, "deadline exceeded" | Check network; increase `GEMINI_TIMEOUT_SECONDS`; retry |
| `GeneratorAuthError` | 401/403, invalid key wording | Check key from AI Studio; ensure Generative Language API is enabled for the project |
| `GeneratorError` (model not found) | 404 / unsupported model wording | Set `GEMINI_MODEL` to a model available to your key (e.g., `gemini-flash-latest`) |
| `GeneratorError` (temporarily unavailable) | 5xx / `UNAVAILABLE`/`INTERNAL` | Retry shortly |
| `GeneratorError` (empty / MAX_TOKENS / blocked) | No answer text extracted | For MAX_TOKENS increase `GEMINI_MAX_OUTPUT_TOKENS`; for safety block rephrase; otherwise retry/change model |
| SDK retries appear absent | By design `attempts=1` | Errors surface immediately; retry manually or via repair pass |

### Generation failure in the UI

When generation fails for API reasons, the app shows the error/warning and (if retrieval is possible) still shows a **retrieval preview** so the user can inspect evidence. In CLI, generation errors print to stderr and exit 2; `--retrieval-only` still works.

---

## 8. Real-model and live checks

```bash
# 1. Rebuild with the real MiniLM model (first run downloads ~90 MB)
python app.py --rebuild

# 2. Real retrieval evaluation (no API key)
python app.py --eval

# 3. Real retrieval preview
python app.py --retrieval-only "Why does GPIO25 fail as an analog input when Wi-Fi is on?"

# 4. Live generation (needs key)
python app.py "What causes F01 overcurrent on an AuroraDrive AD-400 and how do I diagnose it?"
```

Expected healthy signs:

- `Rebuilt index: 43 chunks from 3 manuals, 384-d all-MiniLM-L6-v2 embeddings.`
- `Retrieval evaluation: 14/14 passed`.
- Live answer ends with `Verification: VERIFIED (N/N claims grounded, citation coverage 100%, threshold 45%)` and `Model: gemini-3.5-flash-lite`.
- UI: dark theme, primary blue "Get verified answer" button, pending spinner/label, three result tabs, Data files with three manuals and 1 MB upload note.

A full live answer is nondeterministic in wording; a run can occasionally be `partial` if the model writes a sentence the strict verifier rejects, which triggers one repair attempt. That is expected behavior, not a crash.

---

## 9. Extending the project safely

### Add knowledge

Use **Data files → Upload / New file**, or place Markdown/text in `data/manuals/`. The index rebuilds automatically via UI; from disk run `python app.py --rebuild`.

### Change the LLM

Set `GEMINI_MODEL` in `.env` or the environment; no code change. If you add a different provider, implement a class with a compatible `generate(query, passages, *, previous_answer=None, feedback=None) -> GenerationResult` interface and inject it into `RAGPipeline(generator=...)`.

### Change the embedder

Set `EMBEDDING_MODEL`; cache invalidates automatically by name. The model must output vectors compatible with FAISS and fit memory. Because the embedding dimension is read dynamically from the matrix, code adapts to a different dimension; tests use a 512-d fake, whereas real MiniLM is 384-d.

### Improve chunking for MiniLM's token limit

Current chunking is by characters (max 1000) and 11/43 real chunks exceed 256 tokens after adding title/section. Options:

- token-aware splitting with `model.tokenizer` (requires loading the tokenizer at ingest time),
- smaller chunk sizes (e.g., 600 chars) or special handling for wide tables,
- a model with a larger max sequence length (e.g., a modern sentence-transformer).

Changing chunk size changes chunk IDs/fingerprint and triggers a rebuild.

### Strengthen verification

Add an NLI model or an LLM judge as a second stage after the cheap deterministic checks. Keep the deterministic checks first for speed and explainability. Alternatively add checks for negation or unit consistency.

### Scale retrieval

For many thousands of chunks, swap `IndexFlatIP` for an approximate index (HNSW/IVF), add a cross-encoder reranker over the top 20–50 candidates, and consider storing embeddings in a vector database. The `HybridIndex.search` interface isolates most of this.

### Add format support (e.g., PDF)

Convert PDFs to Markdown/text first (text extraction plus heading structure is hard and PDFs may be scanned). Extend `SUPPORTED_SUFFIXES`, `manual_store` filename validation, Streamlit uploader types, and ingestion parsing. Keep the citation contract intact.

---

## 10. Check your understanding

1. Which command evaluates retrieval without an API key, and what two things does it check?
2. What exit code does a rate-limit error produce in the CLI?
3. Name three events that invalidate the cached index and one configuration change that does not.
4. What happens if you delete `storage/index/` manually?
5. Why can a live answer occasionally be `partial` even when the app works correctly?
6. How would you add a new manual without touching code?
7. Which files would you change to support `.rst` files in the uploader?
8. What is the first check to run if `streamlit` is "not found"?
9. Why can the evaluation show 14/14 while a live answer is still unverified?
10. What is the recommended first step before adding a PDF loader?

<details>
<summary>Answers</summary>

1. `python app.py --eval`; it checks source recall@k and expected-term coverage in retrieved chunks from the expected source.
2. Exit code 2 (generation error).
3. Any of: manual added/removed/edited; chunk_size or chunk_overlap changed; embedding model changed; cache deleted/corrupt. A change to `GEMINI_MODEL` (or `RAG_RRF_K`, `VERIFIED_THRESHOLD`, etc.) does not invalidate the index.
4. The next pipeline startup rebuilds it automatically and writes a fresh cache (old removal works too).
5. Retrieval eval and tests are deterministic/offline; live generation is stochastic and the verifier is deliberately strict. A sentence with missing citation, changed number, or <45% term overlap triggers repair; if still failing, result is partial/unverified and clearly reported.
6. Use Data files → Upload/New file, or copy the file into `data/manuals/` and run `--rebuild`; no code change.
7. `src/ingest.py` (`SUPPORTED_SUFFIXES`), `src/manual_store.py` (regex/suffix check uses that set), and `app.py` uploader `type` list/help text; also tests and docs.
8. Activate the virtual environment (`source .venv/bin/activate`) or run `.venv/bin/python -m streamlit run app.py`.
9. Evaluation only tests retrieval quality (expected source/terms). Generation and citation verification are separate stages; a bad model response can still fail verification even with perfect retrieval.
10. Extract clean text/Markdown (with headings) from the PDF offline or via a dedicated parser, then feed it through existing text ingestion; only add a PDF path if extraction quality and packaging are acceptable.

</details>

---

**Previous:** [08 — One Question End to End](08-one-question-end-to-end.md)  
**Next:** [10 — Interview Preparation](10-interview-preparation.md)
