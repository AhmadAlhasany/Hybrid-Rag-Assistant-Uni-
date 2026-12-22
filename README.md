# Hybrid RAG with Citation Verification

A complete, locally runnable RAG assistant for technical manuals. It combines **BM25 lexical search** with **local MiniLM dense embeddings in FAISS**, generates answers with the **free Google Gemini API**, and **verifies every answer sentence against the sources it cites**. If a draft makes an unsupported claim or omits a citation, the pipeline sends targeted verifier feedback back to Gemini for one repair pass.

No local LLM, Ollama, GGUF weights, or GPU is required. Retrieval runs on CPU; only the final generation step calls a hosted API.

> **Learning the codebase?** [docs/README.md](docs/README.md) is a from-zero study guide covering RAG concepts, neural networks and embeddings, the tools and citations, repository structure, a complete code walkthrough, a real query trace, operations, and interview preparation.

## Run after cloning

The repository does not include `.venv/`, the generated index, or `.env` (for security). After cloning, create them and start the app:

```bash
cd Hybrid-Rag-Assistant-Uni-
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
# Open .env and set GEMINI_API_KEY to your free key from https://aistudio.google.com/apikey
streamlit run app.py
```

Then open <http://localhost:8501> in your browser. If you prefer not to activate the virtual environment, run the UI directly with `.venv/bin/python -m streamlit run app.py` (Windows: `.venv\Scripts\python -m streamlit run app.py`).

What to expect on the first run:

- The first embedding call downloads `all-MiniLM-L6-v2` (~90 MB from Hugging Face) and builds `storage/index/`; later launches reuse the cache.
- `GEMINI_API_KEY` is needed only for generated answers. Without it, the app still starts and **Retrieve passages only**, **Data files**, `python app.py --retrieval-only`, and `python app.py --eval` all work.
- Generation uses `gemini-3.5-flash-lite` by default; change `GEMINI_MODEL` in `.env` if needed and restart Streamlit. Changing `.env` after the app has started requires a restart.

## Features

- **Hybrid retrieval** — `rank-bm25` catches exact fault codes, pin names, commands, and numbers; `sentence-transformers` (`all-MiniLM-L6-v2`) + `faiss-cpu` catches paraphrases. Reciprocal Rank Fusion (RRF) combines both rankings.
- **Grounded Gemini generation** — official `google-genai` SDK, configurable model, evidence-only prompt, mandatory `[S#]` citations, explicit `INSUFFICIENT_CONTEXT` abstention.
- **Deterministic citation verification** — checks every sentence for a valid citation ID, numeric agreement, and sufficient term grounding in the cited passage(s).
- **Automatic repair loop** — failed drafts are returned to Gemini with the specific failed claims; the better of the draft and repair is kept.
- **Runs without an API key in retrieval mode** — the Streamlit UI and CLI still show ranked, cited passages when `GEMINI_API_KEY` is missing.
- **No manual data prep** — three realistic synthetic manuals ship in `data/manuals/`; the first run builds and persists the index automatically.
- **Built-in file manager** — switch to **Data files** in the UI to view, upload, create, and remove manuals. Changes are validated and rebuild the BM25/FAISS index automatically.
- **Clean dark-only interface** — compact layout with Inter and JetBrains Mono, tuned type sizes, minimal toolbar, and dark theme enforced in `.streamlit/config.toml`.
- **Clean failure handling** — missing key, HTTP 429 / quota, invalid key/model, timeouts, network errors, and stale/corrupt indexes produce actionable messages.
- **Tested offline** — unit and integration tests use a deterministic hashing embedder and a scripted fake generator, so `pytest` needs no key and no network.

## Architecture

```text
data/manuals/*.md
      │
      ▼
Heading-aware chunking (1000 chars, 160 overlap, section breadcrumbs)
      │
      ├──► BM25Okapi (lexical index, in memory)
      │
      └──► all-MiniLM-L6-v2 (CPU, normalized 384-d embeddings)
                  │
                  ▼
             FAISS IndexFlatIP (cosine similarity)  ──► storage/index/
                                                           (cached on disk)

Question
   ├──► BM25 top-12 ──┐
   └──► Dense top-12 ─┴──► Reciprocal Rank Fusion ──► top-5 passages as [S1]…[S5]
                                                            │
                                                            ▼
                                               Gemini 3.5 Flash Lite (google-genai)
                                               evidence-only prompt + [S#] rules
                                                            │
                                                            ▼
                                              CitationVerifier (per sentence)
                                               ├─ valid citation IDs?
                                               ├─ all numbers in cited source?
                                               └─ term grounding ≥ threshold?
                                                            │
                                      pass ─────────────────┴──── fail
                                       │                           │
                                       ▼                           ▼
                                   Final answer        Repair prompt with failed claims
                                                       (one retry), then keep better draft
```

### How citation verification works

For each sentence in the draft (bullets, multiple citations like `[S1, S2]`, and citations placed before or after the period are supported):

1. **Citation presence** — a sentence with no `[S#]` marker fails.
2. **Citation validity** — every `S#` must correspond to a retrieved passage; unknown IDs fail the sentence even if another ID is valid.
3. **Numeric grounding** — every numeric token in the claim (for example `200`, `2`, `800`, `3.3`, `32`) must occur in the cited passage(s). This is a hard requirement, so changed thresholds, pin numbers, or timer values are caught.
4. **Term grounding** — unique content terms (stopwords removed, negations kept) are compared with the cited passage(s). At least `VERIFICATION_THRESHOLD` (default 45%) must appear. Sentences citing multiple sources are checked against their union.

A draft is `verified` only when all claims pass. `partial` and `unverified` drafts trigger the repair pass (if `MAX_REPAIR_ATTEMPTS > 0`). If the model replies exactly `INSUFFICIENT_CONTEXT`, verification records `abstained`, which is treated as a valid non-answer rather than a factual claim. The repair loop never replaces a draft with a lower-quality one: verified > abstained > more supported claims > higher mean support.

> **Scope of the verifier:** it is a fast lexical/numeric grounding check, not a natural-language entailment model. It reliably catches missing/unknown citations, invented numbers, and claims with little overlap with the source. A fluent paraphrase with subtle polarity changes can still pass if most terms and all numbers occur in the source. For high-stakes use, add a human review step or an NLI/LLM judge.

## Project structure

```text
hybrid-rag-assistant/
├── .env.example                  # copy to .env and add your key
├── .gitignore
├── .streamlit/config.toml         # dark-only theme, minimal toolbar, no usage telemetry
├── README.md
├── requirements.txt              # CPU-only PyTorch extra index configured
├── app.py                        # Streamlit UI + CLI + retrieval evaluation
├── data/
│   └── manuals/
│       ├── inverter_fault_guide.md          # AuroraDrive AD-400 (fictional)
│       ├── esp32_pinout_reference.md        # ESP32-DevKitC V4 38-pin layout
│       └── router_ospf_troubleshooting.md   # NimbusOS 4.2 OSPFv2 (fictional)
├── docs/                         # From-zero study guide (reading order in docs/README.md)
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
├── eval/
│   └── demo_queries.json         # 14 labelled retrieval demo queries
├── src/
│   ├── __init__.py
│   ├── config.py                 # env/.env settings + validation
│   ├── ingest.py                 # Markdown parsing, chunking, stable chunk IDs
│   ├── hybrid_index.py           # BM25 + MiniLM + FAISS, RRF, persistence
│   ├── generator.py              # google-genai wrapper, prompts, error mapping
│   ├── verifier.py               # citation/numeric/term verification + feedback
│   ├── pipeline.py               # retrieve → generate → verify → repair
│   ├── manual_store.py           # safe list/read/save/delete for data/manuals
│   └── text_utils.py             # tokenizer, stopwords, shared helpers
├── tests/
│   └── test_hybrid_rag.py
└── storage/index/                # generated at runtime, git-ignored
    ├── index.faiss
    └── metadata.json
```

The manuals are synthetic and intended for the demo; the ESP32 pinout follows the public 38-pin ESP32-DevKitC V4 layout, while AuroraDrive and NimbusOS are fictional products. Do not use the inverter or router guidance for real equipment.

## Quick start

Requirements: **Python 3.10+**, with **3.11+ recommended** (current releases of PyTorch, Streamlit, and Transformers require 3.11+; pip selects older compatible wheels on 3.10). Also needed: internet access for the first embedding-model download and for Gemini calls, and about 2.5 GB free disk for the virtual environment (mostly CPU-only PyTorch; the embedding model itself is ~90 MB in the Hugging Face cache).

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` includes `--extra-index-url https://download.pytorch.org/whl/cpu`, so pip installs the **CPU-only** PyTorch wheel instead of multi-gigabyte CUDA libraries.

### Configure the Gemini key

```bash
cp .env.example .env
# edit .env and set GEMINI_API_KEY=...   (never commit .env)
```

Get a free API key at <https://aistudio.google.com/apikey>. The default model is `gemini-3.5-flash-lite`; set `GEMINI_MODEL=gemini-flash-latest` (or another model available to your key) if you prefer. The key is read only from the environment / `.env` — it is never hardcoded, logged, or included in `public_dict()` output.

### Run the web UI

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually <http://localhost:8501>). The UI is dark-only and has two views:

- **Ask** — pick a demo question or type your own; results are split into **Answer**, **Claim checks**, and **Sources** tabs. **Retrieve passages only** previews retrieval without calling Gemini.
- **Data files** — see every manual in `data/manuals/` with its size and modification time, upload one or more `.md`/`.markdown`/`.txt` files (with optional replacement of same-name files), create a new file from scratch, view a file's content, or remove a file with confirmation. Every change rebuilds the index immediately.

Manual file rules: UTF-8 text, maximum 1 MB per file, flat filenames using letters, numbers, spaces, dots, underscores, and hyphens. The file manager refuses to delete the last remaining manual. It only manages files directly inside `data/manuals/`; files in subdirectories are still discovered by ingestion but are not shown in the manager.

### Or use the CLI

```bash
# Full answer with verification and citations (requires GEMINI_API_KEY)
python app.py "Why are OSPF neighbors stuck in EXSTART and how do I fix it?"

# Show retrieved passages without calling Gemini (works without a key)
python app.py --retrieval-only "Which pins are input-only on the ESP32-DevKitC V4?"

# Machine-readable output
python app.py --json "How do I clear the AD-400 fault history?"
python app.py --retrieval-only --json "How do I clear the AD-400 fault history?"

# Force a rebuild of the local BM25/FAISS index
python app.py --rebuild

# Disable the automatic repair pass
python app.py --no-repair "What causes F01?"
```

Running `python app.py` with no arguments prints CLI help. Running it under `streamlit run` starts the web UI, because the entry point detects the Streamlit script context.

## Configuration

All settings are optional except `GEMINI_API_KEY` for generation. Real environment variables take precedence; `.env` is loaded without overriding them.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | _none_ | Free Google AI Studio API key. If absent, retrieval still works; generation raises a clear setup error. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Any Gemini model your key can use for `generateContent` (e.g. `gemini-flash-latest`). |
| `GEMINI_TIMEOUT_SECONDS` | `45` | Per-request HTTP timeout passed to `google-genai` (`HttpOptions.timeout`, converted to ms). SDK-level retries are disabled (`attempts=1`) so 429/5xx errors surface immediately. |
| `GEMINI_MAX_OUTPUT_TOKENS` | `2048` | Output token cap. Increase if a thinking model exhausts the budget before answer text. |
| `GEMINI_TEMPERATURE` | `0.1` | Low temperature for faithful, extractive answers. |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local sentence-transformers model. Changing it invalidates the cached index. |
| `RAG_TOP_K` | `5` | Passages placed in the prompt as `[S1]`…`[S5]`. |
| `RAG_CANDIDATE_K` | `12` | Candidates taken from each retriever before RRF. |
| `RAG_CHUNK_SIZE` | `1000` | Maximum chunk length in characters. |
| `RAG_CHUNK_OVERLAP` | `160` | Character overlap for long sections. |
| `RAG_RRF_K` | `60` | RRF smoothing constant: `score = Σ 1 / (k + rank)`. |
| `VERIFICATION_THRESHOLD` | `0.45` | Minimum fraction of claim content terms that must appear in cited passage(s). |
| `MAX_REPAIR_ATTEMPTS` | `1` | Extra repair generations after a failed verification (0–3). |
| `MANUALS_DIR` | `data/manuals` | Directory scanned recursively for `.md`, `.markdown`, and `.txt` files. |
| `INDEX_DIR` | `storage/index` | Persisted `index.faiss` + `metadata.json`. Relative paths resolve from the project root. |

### Index caching and invalidation

The first run chunks the manuals, encodes them with MiniLM on CPU, builds a `faiss.IndexFlatIP`, saves it atomically, and logs only from then on. On later runs `load_or_build` reuses the cache only if:

- `format_version` matches,
- the embedding model name matches,
- the FAISS dimension and vector count match the metadata,
- the corpus fingerprint (file names + contents + chunk size + overlap) matches.

Changing a manual or chunk setting rebuilds automatically. A missing or corrupt cache also rebuilds instead of crashing. `--rebuild` (or the sidebar button) forces it.

## Retrieval and evaluation

The pipeline retrieves `candidate_k` chunks from BM25 (positive scores only) and from FAISS (cosine similarity), then fuses them with equal-weight RRF:

```text
RRF(chunk) = 1 / (rrf_k + bm25_rank) + 1 / (rrf_k + dense_rank)
```

No score normalization is needed, so a strong exact-code match and a strong paraphrase match both contribute. Ties are broken by dense similarity and then chunk order.

`eval/demo_queries.json` contains 14 labelled questions spanning all three manuals, each with an `expected_source` and `expected_terms` that should appear in the retrieved evidence. Run:

```bash
python app.py --eval
# or evaluate a different file / top-k
python app.py --eval eval/demo_queries.json --top-k 3
```

The command checks source recall@k and whether every expected term appears in at least one retrieved chunk from the expected source. It uses local retrieval only, so it needs no API key. It exits non-zero if any query misses. Note that expected terms must appear across the retrieved chunks; a single chunk does not need to contain all of them.

## Tests

```bash
python -m pytest -q
```

The test suite does **not** call Gemini or download MiniLM. It covers:

- Markdown heading/code-fence parsing, overlapping bounded chunking, stable IDs, tokenization;
- BM25 + dense retrieval, RRF score calculation, persistence, cache invalidation, corrupt-cache recovery;
- all 14 demo queries hitting the expected source and terms with the deterministic test embedder;
- verifier acceptance, bullets, multi-citations, citation-after-period, uncited sentences, invalid IDs, wrong numbers, low overlap, abstention, empty drafts;
- Gemini error translation (429, timeout, auth, bad model, 5xx), missing-key behavior, and SDK client construction with `google-genai` (no network request);
- dotenv/environment settings and validation;
- manual file management: add/read/overwrite/remove, filename and size validation, empty/non-UTF-8 rejection, last-file protection, and searchability after index rebuild;
- end-to-end pipeline: verified first pass, successful repair, worse repair is discarded, repair disabled, abstention, error propagation, index rebuild.

For a real-model check (downloads MiniLM once on first use):

```bash
python app.py --rebuild
python app.py --eval
python app.py --retrieval-only "Why does GPIO25 fail as an analog input with Wi-Fi on?"
```

To try a live answer, add your key to `.env` and run `python app.py "your question"`.

## Error handling

| Situation | What you see |
| --- | --- |
| No `GEMINI_API_KEY`, placeholder value, or whitespace key | `MissingAPIKeyError` with copy-`.env` instructions; UI and `--retrieval-only` still work. |
| HTTP 429 / `RESOURCE_EXHAUSTED` / quota wording | `RateLimitError`: wait and retry, or set `GEMINI_MODEL` to another model available to your key. |
| Request/network timeout (HTTP 408/504, timeout text) | `GeneratorTimeoutError` suggesting a network check or higher `GEMINI_TIMEOUT_SECONDS`. |
| HTTP 401/403 or invalid-key message | `GeneratorAuthError` pointing to `GEMINI_API_KEY` and AI Studio. |
| HTTP 404 / unsupported model | `GeneratorError` suggesting `gemini-3.5-flash-lite` or `gemini-flash-latest`. |
| HTTP 5xx | `GeneratorError` saying Gemini is temporarily unavailable; retry shortly. |
| Empty response / safety block / `MAX_TOKENS` | `GeneratorError` with the finish reason and, for token exhaustion, advice to raise `GEMINI_MAX_OUTPUT_TOKENS`. |
| First run cannot download MiniLM | `LocalIndexError` mentioning the ~90 MB Hugging Face download and network/cache access. |
| Stale/corrupt index | Automatically rebuilt; rebuild details are logged at INFO level (`LOG_LEVEL=INFO`). |

CLI generation errors return exit code 2 and print a concise message to stderr. Retrieval/eval errors return 1.

## Design notes and limits

- **Free-tier friendly:** only one generation call per question, plus at most `MAX_REPAIR_ATTEMPTS` (default one) when verification fails. Retrieval is entirely local.
- **Low memory:** MiniLM is a 22M-parameter model run on CPU with at most four PyTorch threads and normalized 384-d float32 vectors. FAISS uses a flat inner-product index, which is exact and small for this corpus; for thousands of documents consider `IndexHNSWFlat` or IVF.
- **Document formats:** ingestion is Markdown/text-native (headings, tables, fenced code, lists). Scanned PDFs are intentionally out of scope; convert them to Markdown/text first and drop the files into `data/manuals/`.
- **Synthetic content:** the bundled manuals contain deliberate, concise facts for reproducible demos. Replace them with your own docs, then rerun `python app.py --rebuild`.
- **No local generation model:** generation only uses Gemini. If you want a fully offline generator, add another class with the same `generate(query, passages, previous_answer=..., feedback=...)` interface and inject it into `RAGPipeline`.
- **Secrets:** `.env`, `.venv`, `storage/`, and caches are git-ignored. `Settings.public_dict()` omits the key, and the generator never logs it.

## Troubleshooting

- **`streamlit: command not found`** — activate the virtual environment first (`source .venv/bin/activate`), or run `.venv/bin/python -m streamlit run app.py` from the project root.
- **`ModuleNotFoundError`** — install dependencies with `pip install -r requirements.txt` inside the active venv.
- **First run seems slow** — it downloads `all-MiniLM-L6-v2` (~90 MB) and builds the index; subsequent runs load the cache.
- **Gemini says the model is not found** — set `GEMINI_MODEL=gemini-flash-latest` in `.env`, or choose a model listed for your key in Google AI Studio.
- **Rate-limit errors on the free tier** — free quotas are per model and per minute/day. Wait, switch `GEMINI_MODEL`, or reduce repeated queries. `MAX_REPAIR_ATTEMPTS=0` cuts calls in half on drafts that fail verification.
- **Stale answers after editing manuals** — the fingerprint should trigger a rebuild automatically; `python app.py --rebuild` forces it.
- **UI loaded before adding `.env`** — restart `streamlit run app.py`; environment files are read at process start.

## License / attribution

This is a demo project with original code and synthetic documentation. `all-MiniLM-L6-v2` is downloaded from Hugging Face via `sentence-transformers`; Gemini is accessed under Google's API terms.
