# 07 — Code Walkthrough: App, UI, Tests, Data, and Infrastructure

**Reading time:** ~35 minutes  
**Prerequisites:** [06 — Code Walkthrough: Generation and Pipeline](06-code-walkthrough-generation-and-pipeline.md)  
**Files covered:** `app.py`, `tests/test_hybrid_rag.py`, `data/manuals/*`, `eval/demo_queries.json`, `requirements.txt`, `.streamlit/config.toml`, `.env.example`, `.gitignore`, `README.md`

This file covers how users interact with the system (CLI and Streamlit), how the interface is styled and made safe, and how the 29 offline tests prove the important behaviours. It ends with the non-code files that make the repository runnable.

---

## 1. `app.py` — one file, two front ends, plus evaluation

`app.py` is the only file a user executes directly. It contains:

1. Small environment defaults and helper functions used by the CLI.
2. The CLI (`_build_parser`, `run_cli`, print helpers).
3. CSS for Streamlit (`_APP_CSS`).
4. Streamlit render helpers (`_render_retrieved`, `_render_results`, `_render_data_manager`).
5. The Streamlit app (`run_streamlit_app`).
6. `main()` and the `__main__` guard.

Streamlit is **not imported at module top level**. `run_streamlit_app` imports it lazily. This keeps CLI startup fast and avoids Streamlit "missing ScriptRunContext" noise in CLI runs.

### 1.1 Top-of-file environment defaults

```python
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
```

Set **before** Hugging Face libraries are imported. They suppress noisy progress bars/warnings and avoid tokenizer parallelism warnings. `setdefault` means a user can override them.

### 1.2 `_in_streamlit()` — how one file knows its environment

```python
from streamlit.runtime.scriptrunner import get_script_run_ctx
try:
    return get_script_run_ctx(suppress_warning=True) is not None
except TypeError:                 # older Streamlit without suppress_warning
    return get_script_run_ctx() is not None
```

- Under `streamlit run app.py`, a `ScriptRunContext` exists → returns `True`.
- Under `python app.py`, no context → returns `False` and no warning.
- Any import/runtime failure → `False`.

At the bottom of the file:

```python
if __name__ == "__main__":
    if _in_streamlit():
        run_streamlit_app()       # no SystemExit, so Streamlit's runner finishes cleanly
    else:
        raise SystemExit(run_cli())
```

`main(argv)` also exists and dispatches the same way, useful for tests/programmatic calls. Under AppTest, using `raise SystemExit` inside a Streamlit run caused the script runner to fail to finalize state; handling the two cases separately fixes that.

### 1.3 Retrieval evaluation helpers

#### `_normalise_text(value)`

`" ".join(value.split()).casefold()` — collapses whitespace and lowercases for case-insensitive term checks.

#### `evaluate_retrieval(pipeline, queries, top_k=None) -> dict`

- `k = pipeline.settings.top_k` if `top_k` is None; must be ≥ 1.
- For each demo query:
  1. `pipeline.retrieve(query, top_k=k)`.
  2. `expected_results` = retrieved chunks whose `source` equals `expected_source`.
  3. `source_hit = bool(expected_results)`.
  4. `source_rank` = first matching rank, or None.
  5. Combine text of expected-source chunks; check each `expected_term` by normalized substring match.
  6. `terms_hit` is true only if **all** expected terms are found somewhere among those chunks.
  7. `passed = source_hit and terms_hit`.
- Returns a dict with `top_k`, `total`, `source_hits`, `term_hits`, `passed`, and per-query `rows` (`id`, `query`, `expected_source`, `source_hit`, `source_rank`, `expected_terms`, `terms_found`, `terms_missing`, `terms_hit`, `passed`, `retrieved_sources`).

The CLI prints this; `--json` dumps it.

### 1.4 CLI printing and parsing

- `_print_retrieval(results, heading=None)` prints each `[S#]`, source/section, RRF/BM25/dense ranks and raw scores, and indented chunk text.
- `_print_answer(result)` prints answer, verification summary, model/attempts/timings, notes/issues, claim checks with PASS/FAIL + support % + citations + failure reason, and sources.
- `_build_parser()` defines:
  - positional `query` (`nargs="*"`, so unquoted words join into one question);
  - `--top-k` (int);
  - `--retrieval-only`;
  - `--json`;
  - `--rebuild`;
  - `--no-repair`;
  - `--eval [FILE]` (optional file path; defaults to `eval/demo_queries.json`).
  - Rich help text and examples.

### 1.5 `run_cli(argv=None) -> int`

Flow and exit codes:

1. Parse args. If no query, no `--eval`, and no `--rebuild` → print help, return 0.
2. Reject `--top-k < 1` via parser error.
3. Configure logging from `LOG_LEVEL` (default `WARNING`).
4. `load_settings()` + `RAGPipeline(settings=...)`. Errors (`ValueError`, `IngestError`, `LocalIndexError`) → print to stderr, return **1**.
5. `--rebuild`: `pipeline.rebuild_index()`, print stats. If no query/eval, return 0; otherwise continue with rebuild message on stderr.
6. `--eval`: load queries, call `evaluate_retrieval`; print table or JSON; return 0 if all passed else **1**.
7. `--retrieval-only`: retrieve and print/JSON; return 0.
8. Normal question: `pipeline.answer(...)` with `max_repair_attempts=0` if `--no-repair`; print/JSON; return 0.
9. `GeneratorError` → "Generation error: ..." on stderr, return **2**.
10. `ValueError`/`IngestError`/`LocalIndexError` → "Error: ..." on stderr, return 1.

This layering matters: plumbing/configuration errors exit 1, LLM/API errors exit 2, evaluation misses exit 1, success exits 0.

---

## 2. Streamlit UI in `app.py`

### 2.1 CSS: `_APP_CSS`

A single `<style>` string injected through `st.markdown(..., unsafe_allow_html=True)`. It provides:

- **Fonts:** `@import` of Inter (UI) and JetBrains Mono (code) from Google Fonts, with system fallbacks. Broad selectors apply Inter to headings, paragraphs, labels, buttons, inputs, tabs, sidebar, markdown, and caption containers; JetBrains Mono to `code/pre/kbd/samp`.
- **Dark surfaces:** root CSS variables (`--bg: #0b1018`, `--surface`, `--surface-soft`, `--line`, `--text`, `--muted`, `--accent: #7aa8ff`), dark `.stApp` background with a soft radial accent, dark sidebar with right border, transparent header, hidden toolbar.
- **Typography sizes:** H1 1.95rem, H2 1.25rem, H3 1.02rem, body 0.93rem, captions 0.80rem, sidebar paragraph 0.88rem.
- **Controls:** rounded dark inputs/selects, focus ring in accent colour, rounded buttons with hover border accent. Primary buttons styled through `kind="primaryFormSubmit"` (the actual attribute Streamlit 1.69 uses for primary form submit buttons; the CSS also keeps `kind="primary"` selectors for compatibility).
- **Loading state:** `@keyframes spin`; disabled primary form buttons show a spinning ring via `::before` pseudo-element; disabled buttons use `cursor: progress`.
- **Navigation pills:** `[data-testid="stRadio"]` labels styled as rounded pills; checked pill gets accent border/background; only the Ask/Data files radio exists.
- **Tabs, expanders, forms, alerts, dataframes, upload dropzone:** dark bordered rounded surfaces consistent with the theme.
- **Containers:** `.block-container` max-width 1080px, controlled top/bottom padding.

Caveat: Streamlit's internal attributes (`data-testid`, `kind` values) can change between releases. The layout remains functional without the CSS; only appearance would degrade. The theme colors themselves come from `.streamlit/config.toml`.

### 2.2 Small render helpers

- `_rank_label(value)` → `#3` if rank is truthy else `—`; used in source captions for compact `BM25 #1 · dense #2` display.
- `_render_retrieved(st, preview_items, preview_query)`:
  - If empty → `st.info("No passages were retrieved.")`.
  - Else `st.subheader("Retrieved passages")`, caption with query + top N.
  - For each item: `st.expander(f"[S{i}] {source} — {section}", expanded=(i == 1))`; caption with rank, RRF score, BM25/dense ranks; `st.markdown(text)`.
- `_render_results(st, result_payload)`:
  - Reads `verification`, `status`.
  - `st.subheader("Result")`, caption question.
  - Three tabs: **Answer**, **Claim checks (N)**, **Sources (M)**.
  - **Answer tab:** status alert (`success`/`warning`/`error`/`info`) with a short summary; answer markdown (or inline code `INSUFFICIENT_CONTEXT` when abstained); caption with model, grounded/claims, citation coverage, attempts, total time.
  - **Claim checks tab:** for each claim, heading with ✅/❌, claim number, % term support; blockquote of the original sentence; caption with citations, reason, and missing numbers if any; divider between claims; informative `st.info` if no claims.
  - **Sources tab:** expander per retrieved source, S1 expanded; caption with rank/RRF/BM25/dense ranks; full chunk markdown.

Why pass `st` as a parameter instead of importing it at module top? Keeps `app.py` importable in CLI/tests without Streamlit loading, and makes the helper's dependency explicit.

### 2.3 `_render_data_manager(st, pipeline, manuals_dir, state_keys)`

This is the **Data files** view. Its state sits mostly in the filesystem and `st.session_state`; no persistent database.

**Data loading**

- Imports `manual_store` functions lazily.
- Pops `data_flash` from session state and shows `st.success` / `st.warning` / `st.error` based on its kind.
- `files = list_manual_files(manuals_dir)`.
- Defines nested `_rebuild_after_change(message, level="success")`:
  1. Tries `pipeline.rebuild_index()` (encodes all chunks, writes new index).
  2. On success sets `data_flash = (level, message + " Index rebuilt: N chunks from M manuals.")`.
  3. On failure sets `data_flash = ("error", message + " Index rebuild failed: ...")`.
  4. Clears `state_keys` (result/preview/notice) because citations may refer to old chunks.
  5. `st.rerun()`.

**Header and table**

- Subheader "Manual files", caption with count, path, format/size rules, auto-rebuild note.
- If files exist: `st.dataframe` with File, Size (`x.y KB`), Modified (`YYYY-MM-DD HH:MM`), `hide_index=True`.
- Else info message.

**Tabs**

1. **Upload**
   - `uploader_args` dict; inside `st.form("upload_files_form", clear_on_submit=True)` calls `st.file_uploader` with `max_upload_size=1` (1 MB limit enforced by Streamlit, fallback `TypeError` for older Streamlit that lacks the parameter).
   - Checkbox "Replace files with the same name" → `overwrite`.
   - Submit "Add files".
   - On submit:
     - No files → flash warning, rerun.
     - Loop uploaded files in memory **before rerun** (important: uploaded file objects only exist during this run): `save_manual_file(manuals_dir, uploaded.name, uploaded.getvalue(), overwrite=overwrite)`.
     - Collect saved names and error strings (`ManualFileError`/`OSError`).
     - If none saved → flash error with messages, rerun.
     - Else message `Added ...`; if some failed, append `Skipped: ...` and use warning level; call `_rebuild_after_change(message, level)`.
   - Partial success is handled: valid files are saved and indexed; invalid duplicates are reported.
2. **New file**
   - Form `new_file_form` with filename input, content textarea (height 220), submit "Create file".
   - On submit: `save_manual_file(manuals_dir, new_name, new_content)` (no overwrite). Error → flash + rerun. Success → rebuild + flash "Created ...".
3. **View / remove**
   - If no files: caption.
   - Else selectbox "Select a file" (key `manage_file`), options from current list.
   - Expander "File content" expanded: reads file; displays `st.code(content, language="text", wrap_lines=True, height=420)`; fallback to plain `st.code` on older Streamlit without those keyword args. Plain text avoids misleading syntax highlighting and wraps long lines so full manuals are readable.
   - Form "remove_file_form": checkbox `Remove {selected} permanently` with dynamic key `remove_confirm_{selected}`; submit "Remove file".
   - On submit:
     - If not confirmed → flash warning, rerun.
     - `delete_manual_file(manuals_dir, selected)`; error (including last-file guard) → flash + rerun.
     - Success: pop `manage_file` and confirmation key, rebuild + flash "Removed ...".

All mutations rebuild synchronously before the rerun finishes. Streamlit shows its running indicator while the rerun executes; after completion the flash message and updated file table appear, and the index count in the sidebar reflects the new corpus.

### 2.4 `run_streamlit_app()` — top-level flow

**A. Page config and CSS**

```python
st.set_page_config(page_title="Hybrid RAG Assistant", layout="wide")
st.markdown(_APP_CSS, unsafe_allow_html=True)
```

**B. Pipeline creation and caching in session state**

```python
pipeline = st.session_state.get("_rag_pipeline")
if pipeline is None:
    with st.spinner("Loading index…"):
        pipeline = RAGPipeline(settings=load_settings())
        st.session_state["_rag_pipeline"] = pipeline
```

- Errors show `st.error`, a Retry button that pops `_rag_pipeline` and reruns, then `st.stop`.
- Why session state rather than `st.cache_resource`? The pipeline object (including lazily loaded MiniLM and client) survives reruns within the user's session; this is simple and predictable. Index loading is fast because it reads cache; MiniLM only loads on first query.

**C. Sidebar configuration**

- Heading "Configuration".
- API key status: `st.success("Gemini key loaded")` or `st.warning("GEMINI_API_KEY is not set")` + `st.code` with copy/set hint.
- Markdown lines: Model, Embeddings, Index (chunks + manuals), Retrieval (top_k, candidate_k, RRF k), Verifier (threshold, repair pass).
- Flash message from `sidebar_flash` (`st.success`/`st.error`).
- "Rebuild local index" button (disabled during pending work), spinner, success/error flash, clears state keys, `st.rerun`.

**D. Title, caption, view switch**

- `st.title("Hybrid RAG Assistant")` and one-sentence caption.
- `st.radio("View", ["Ask", "Data files"], horizontal=True, label_visibility="collapsed", key="main_view", disabled=pending_action is not None)`.
- If `view == "Data files"`: call `_render_data_manager` and `return`.

**E. Ask view: setup**

- `pending_action = st.session_state.get("pending_action")` (computed earlier before sidebar so buttons/radio can disable).
- `state_keys = ("result", "preview_items", "preview_query", "notice")`.
- Ensure `query_text` exists in session state.
- Callback `_apply_demo()`: reads `demo_choice`; if index ≥ 1, sets `query_text` to that demo query and clears state keys. Used as `on_change` for the demo selectbox.
- Demo selectbox (disabled during pending): options `range(len(demo_queries)+1)`; 0 = placeholder "Choose a demo question…"; others formatted `id · query`.

**F. Ask form**

```python
with st.form("ask_form"):
    st.text_area("Question", key="query_text", height=100, placeholder=...)
    ask_col, retrieve_col, _ = st.columns([1.5, 1.7, 2.8])
    ask_clicked = st.form_submit_button(
        "Generating answer…" if pending_action == "answer" else "Get verified answer",
        type="secondary" if pending_action == "retrieve" else "primary",
        disabled=pending_action is not None,
    )
    retrieve_clicked = st.form_submit_button(
        "Retrieving passages…" if pending_action == "retrieve" else "Retrieve passages only",
        type="primary" if pending_action == "retrieve" else "secondary",
        disabled=pending_action is not None,
    )
```

- Textarea remains enabled during loading so the typed question stays visible.
- If `pending_action == "answer"`, Ask button is `primaryFormSubmit` (blue) labelled "Generating answer…"; Retrieve button is disabled secondary.
- If `pending_action == "retrieve"`, roles swap: Retrieve becomes disabled primary labelled "Retrieving passages…".
- No pending: Ask is primary, Retrieve is secondary, both enabled.

**G. Two-pass pending loading pattern**

Pass 1 — after a button click:

```python
if ask_clicked or retrieve_clicked:
    query = st.session_state.get("query_text", "").strip()
    for key in state_keys:
        st.session_state.pop(key, None)
    if not query:
        st.session_state["notice"] = ("warning", "Enter a question first.")
    else:
        st.session_state["pending_action"] = "answer" if ask_clicked else "retrieve"
        st.session_state["pending_query"] = query
        st.rerun()
```

Pass 2 — on the rerun with a pending action:

1. Form renders in disabled/loading mode; CSS adds an animated spinner to the disabled primary button; labels show "Generating answer…" or "Retrieving passages…".
2. The code after the form enters:
   - If action `"retrieve"`: `with st.spinner("Retrieving and ranking passages…"): items = [item.to_dict() for item in pipeline.retrieve(query)]`; stores preview_query/preview_items.
   - If action `"answer"`: `with st.spinner("Retrieving evidence, generating an answer, and verifying citations…"): answer_payload = pipeline.answer(query).to_dict()`; stores result.
   - Exceptions:
     - `MissingAPIKeyError` / `GeneratorError`: set notice (`warning` for missing key, `error` otherwise); still try `pipeline.retrieve(query)` and store a preview so the user sees evidence even when generation fails.
     - Any other `Exception`: log exception, notice error "Unexpected error: ...".
3. Pop `pending_action` and `pending_query`, then `st.rerun()` again.

Pass 3 — after work completes: no pending; buttons restore; notice shown (popped once); result or preview rendered. The extra reruns are what make the button itself show a true loading state during the blocking request.

**H. Rendering after work**

- `notice = st.session_state.pop("notice", None)` → `st.warning` or `st.error` once.
- If `result` exists → `_render_results(st, result_payload)`.
- Else if `preview_items is not None` → `_render_retrieved(...)`.
- Else blank canvas below the ask form.

### 2.5 Thinking about state keys

| Key | Type | Set by | Cleared by |
| --- | --- | --- | --- |
| `_rag_pipeline` | `RAGPipeline` | initial load / retry | init error / Retry |
| `main_view` | `"Ask"` / `"Data files"` | radio | never (persists) |
| `query_text` | str | textarea / demo callback | never |
| `demo_choice` | int | selectbox | never |
| `pending_action` | `"answer"` / `"retrieve"` | click handler | after pending work |
| `pending_query` | str | click handler | after pending work |
| `result` | dict (`RAGResult.to_dict()`) | successful answer | new query, demo change, rebuild, rebuild after file change |
| `preview_items` / `preview_query` | list / str | retrieve or fallback preview | same as above |
| `notice` | `(kind, message)` | errors/empty query | popped next render |
| `sidebar_flash` | `(kind, message)` | sidebar rebuild | popped next render |
| `data_flash` | `(kind, message)` | data mutations | popped in data manager |
| `manage_file` | str | file selectbox | after successful removal |
| `remove_confirm_{file}` | bool | checkbox | after successful removal |

Good state hygiene is why stale results do not survive manual changes or new questions.

---

## 3. `tests/test_hybrid_rag.py` — the 29 offline tests

### 3.1 Test infrastructure

- Inserts project root into `sys.path` so `from src...` works with plain `pytest`.
- Autouse fixture `_clean_environment(monkeypatch)` deletes all known config env vars before each test (so `.env`-loaded environment variables from the developer's shell cannot leak into tests).
- `HashingEmbedder(dimension=512)`: deterministic bag-of-hashed-words embedder. For each token from `search_tokens`, hashes with BLAKE2b, increments a bucket, optionally L2-normalizes. It is **not** a neural network; it lets tests exercise FAISS + RRF offline and fast.
- `FakeGenerator(answers)`: scripted generator. Records every call (`query`, `passages`, `previous_answer`, `feedback`) and returns `GenerationResult(answer, model="fake-gemini", latency_seconds=0.01)`. If an answer is an `Exception` instance, raises it; if script runs out, raises AssertionError.
- Fixtures:
  - `hashing_embedder` (module-scope, 512-d).
  - `built_index` (module-scope): builds `HybridIndex` over real `data/manuals` into a temp dir.
- Helper `make_settings(tmp_path, **overrides)` builds a `Settings` with `gemini_api_key=None`, temp index dir, etc.
- `make_pipeline(tmp_path, built_index, generator, **overrides)` injects embedder, index, generator.

### 3.2 All 29 tests by group

#### Ingestion, chunking, tokenization

| Test | What it proves |
| --- | --- |
| `test_manuals_are_discovered_and_ingested` | Exactly the 3 expected manuals; ≥20 chunks; all text non-empty; every chunk ≤1000 chars; unique IDs; sequential indices; key facts present; heading paths such as F01 and EXSTART sections exist |
| `test_parse_markdown_sections_ignores_headings_inside_code_fences` | `#`/`##` inside fenced blocks stay body; real H2/H3 produce `Overview`, `Real Section`, `Real Section > Subsection` |
| `test_split_text_produces_bounded_overlapping_chunks` | All pieces ≤500 chars when chunk_size=500; overlapping token sets between neighbors; every token preserved; short text unchanged; overlap ≥ chunk_size raises `ValueError` |
| `test_tokenize_preserves_numbers_and_splits_identifiers` | `GPIO34 / 3.3 V, F01.` → `['gpio','34','3.3','v','f','01']`; stopwords removed; negations kept |

#### Hybrid index, persistence, demo eval

| Test | What it proves |
| --- | --- |
| `test_hybrid_index_build_search_and_fusion` | Stats (3 docs, 512-d, counts); F01 query top source inverter; both lexical and dense ranks present; RRF score equals `1/(60+lex_rank)+1/(60+dense_rank)`; ranks sequential; descending fused score; empty query and top_k=0 raise |
| `test_every_demo_query_retrieves_expected_source_and_terms` | All 14 demo queries hit expected source and all expected terms with `HashingEmbedder`, top_k=5 |
| `test_index_persistence_load_and_stale_rebuild` | Build writes files; load with expected fingerprint matches chunks and top result; `load_or_build` reuses; editing a copied manual changes fingerprint and section; wrong embedder raises `IndexCompatibilityError`; corrupt metadata auto-repairs via `load_or_build` |
| `test_index_build_rejects_bad_embeddings` | Embedder returning `(N, 0)` raises `IndexBuildError` |

#### Verifier

| Test | What it proves |
| --- | --- |
| `test_verifier_accepts_fully_cited_grounded_answer` | Two fully cited grounded sentences → `verified`, passed, 2/2, coverage 1.0, no issues |
| `test_verifier_accepts_bullets_multiple_citations_and_citation_after_period` | Bullets, `[S1, S2]`, and `... . [S1] Next` all split and verify |
| `test_verifier_flags_uncited_unknown_number_and_low_overlap_claims` | Mixed uncited + good → `partial`, reason "No citation marker", feedback includes Claim 2; `[S9]` → unverified invalid cite; `300%` → unverified missing number 300 despite >45% overlap; "painted blue" → low overlap below 45% |
| `test_verifier_handles_abstention_empty_and_text_without_claims` | Abstention passed; empty answer unverified; `[S1]` alone yields no claims → unverified; invalid threshold / duplicate citation ID raise `ValueError` |
| `test_sentence_splitter_handles_decimals_and_abbreviations` | `4.7 kΩ, e.g. GPIO21` stays in one sentence; `3.3 V` not split; trailing citation after period attached to previous sentence |

#### Generator errors and SDK

| Test | What it proves |
| --- | --- |
| `test_translate_gemini_errors` | TimeoutError → timeout error; 429 → RateLimitError; 400 invalid key → AuthError; 404 model → GeneratorError mentioning `GEMINI_MODEL`; 503 → temporary unavailable GeneratorError |
| `test_gemini_generator_requires_key_and_initialises_sdk_client` | Missing/blank/placeholder keys raise `MissingAPIKeyError`; SDK client can be constructed with our `HttpOptions` without network; repr does not leak key |
| `test_missing_key_pipeline_can_retrieve_but_not_generate` | Pipeline built without key has `generator_configured=False`; retrieve works; answer raises `MissingAPIKeyError` |

#### Pipeline

| Test | What it proves |
| --- | --- |
| `test_pipeline_returns_verified_result_on_first_attempt` | One verified draft → status verified, attempts 1, one generator call with no feedback, S1 source matches F01 section, `to_dict()` JSON-serializable |
| `test_pipeline_repairs_a_failed_citation_draft` | Uncited first draft → verifier feedback → second cited draft → verified, attempts 2, feedback mentions "No citation marker" and `INSUFFICIENT_CONTEXT` |
| `test_pipeline_keeps_better_draft_when_repair_is_worse` | Partial first draft then unverified repair → partial draft retained, attempts 2 |
| `test_pipeline_can_disable_repair` | `max_repair_attempts=0` → one call, unverified result |
| `test_pipeline_abstention_and_abstaining_repair` | Direct sentinel → abstained, attempts 1; failed draft repaired to sentinel → abstained, attempts 2 |
| `test_pipeline_propagates_generator_errors_and_validates_queries` | RateLimitError propagates; empty query/retrieve raise; GeneratorError during repair propagates and 2 calls recorded |
| `test_pipeline_rebuild_index_updates_index` | Copies manuals, builds pipeline, appends a manual with a unique section, rebuilds → chunk count increases; new section retrievable |

#### Config and embedder

| Test | What it proves |
| --- | --- |
| `test_settings_load_from_dotenv_file` | `.env` file parsed: key, model override, all numeric settings; `public_dict()` excludes key |
| `test_settings_defaults_and_validation` | Defaults (model `gemini-3.5-flash-lite`, MiniLM, 5/12/1000/160/0.45/1); placeholder key → None; invalid `RAG_TOP_K=0`, `candidate_k<top_k`, overlap=chunk_size, timeout=0 raise ValueError with variable name |
| `test_embedding_model_configuration_reaches_real_wrapper` | Wrapper stores model name and has `_model is None` (lazy, no download) |

#### Manual store

| Test | What it proves |
| --- | --- |
| `test_manual_store_add_view_overwrite_remove` | Add `.md`, read back; duplicate rejected without overwrite; overwrite via bytes works; list sorted; delete works; last-file delete rejected; missing file read raises |
| `test_manual_store_validates_names_content_and_size` | Path components stripped; invalid names (`""`, hidden, `?`, missing extension, `.pdf`, too long) rejected; `../../escape.md` saved inside manuals as `escape.md`; invalid UTF-8, blank text, >1,000,000 bytes rejected; unsupported/hidden files ignored by list; missing delete raises |
| `test_saved_manual_is_searchable_after_index_rebuild` | New manual saved through store is retrieved as top source after rebuild and disappears after delete + rebuild |

### 3.3 What the tests deliberately avoid

- No real Gemini call, no API key required.
- No MiniLM download in the main suite (except constructing the lazy wrapper).
- Therefore tests cannot detect a change in Gemini's actual output quality or MiniLM's actual semantic quality. Those are covered by manual live checks and `python app.py --eval` with the real embedder.
- The UI itself (Streamlit) is not in pytest; it can be tested with Streamlit's `AppTest` or browser automation. The submitted repo was manually verified with both. Adding AppTest UI tests to pytest would be a reasonable next step.

---

## 4. Data and evaluation files

### 4.1 `data/manuals/`

| File | Title | Main content | Useful facts for demos |
| --- | --- | --- | --- |
| `inverter_fault_guide.md` | AuroraDrive AD-400 VFD — Fault and Alarm Guide | Fictional drive; keypad/reset behavior; F01, F02, F03, F05, F06, F07, F08; parameter table; Modbus RTU registers; diagnostic workflow | F01 200%/2 ms, F02 800 V DC / 400 V DC, braking resistor +DC–BR, F03 380 V DC, F05 85 °C, derating 2%/°C above 40 °C, etc. |
| `esp32_pinout_reference.md` | ESP32-DevKitC V4 (ESP32-WROOM-32E) Pinout and Integration Reference | J2/J3 38-pin tables; flash pins GPIO6–11; input-only GPIO34–39; strapping pins GPIO0/2/5/12/15; I2C/SPI/UART recommendations; ADC1 vs ADC2 conflict with Wi-Fi | I2C default GPIO21/22 with 4.7 kΩ pull-ups; ADC2 unusable while Wi-Fi active; GPIO12 high at reset selects 1.8 V and can stop boot; etc. |
| `router_ospf_troubleshooting.md` | NimbusOS 4.2 OSPFv2 Troubleshooting Guide — NR-9000 | Fictional OS; baseline config; neighbor states INIT/EXSTART/EXCHANGE/2-WAY; MTU mismatch; missing neighbor; authentication; network types/DR; missing routes; workflow | EXSTART/EXCHANGE caused by MTU mismatch; `show interface` shows MTU; ACL must permit IP protocol 89 and 224.0.0.5/224.0.0.6; passive-interface suppresses Hellos; 2-WAY normal between DROTHERs |

Each file has an H1, H2 sections, H3 subsections, tables, and fenced code blocks. They are designed so heading-aware chunking yields focused sections and so lexical and semantic retrievers can both shine.

### 4.2 `eval/demo_queries.json`

Structure:

```json
{
  "description": "...",
  "queries": [
    {
      "id": "inv-f01-cause",
      "category": "fault diagnosis",
      "query": "What causes F01 overcurrent on an AuroraDrive AD-400 and how do I diagnose it?",
      "expected_source": "inverter_fault_guide.md",
      "expected_terms": ["200%", "megger"]
    }
  ]
}
```

14 queries: 5 inverter, 4 ESP32, 5 OSPF. Used in three places: CLI `--eval`, UI demo dropdown, tests. `expected_terms` are checked as normalized substrings in the combined retrieved text from the expected source. At the time of writing, real MiniLM retrieval gets 14/14 sources at rank 1 and 14/14 term checks.

---

## 5. Dependency and configuration files

### 5.1 `requirements.txt`

```text
--extra-index-url https://download.pytorch.org/whl/cpu

google-genai>=1.75.0,<4.0.0
rank-bm25==0.2.2
sentence-transformers>=3.0.0,<7.0.0
faiss-cpu>=1.8.0,<2.0.0
numpy>=1.26.0,<3.0.0
python-dotenv>=1.0.1,<2.0.0
streamlit>=1.36.0,<2.0.0
pytest>=8.0.0,<10.0.0
```

- Extra index makes pip prefer `torch...+cpu` wheels.
- `google-genai>=1.75.0` ensures `HttpOptions.timeout` and `HttpRetryOptions` are available.
- Version ranges allow newer compatible versions while bounding major versions that could break APIs.
- Streamlit code uses a couple of newer optional parameters guarded by `TypeError` fallbacks (`max_upload_size`, `st.code` `height`/`wrap_lines`), so older versions in the allowed range still work functionally.
- On Python 3.10, pip resolves older compatible versions (for example google-genai 2.x, older torch/streamlit) because current latest releases require Python 3.11+.

### 5.2 `.streamlit/config.toml`

```toml
[browser]
gatherUsageStats = false

[client]
toolbarMode = "minimal"

[theme]
base = "dark"
primaryColor = "#7aa8ff"
backgroundColor = "#0b1018"
secondaryBackgroundColor = "#111827"
textColor = "#e6edf6"
font = "sans serif"
```

- `base = "dark"` makes the app dark-only. The CSS layers Inter and additional styling on top.
- `toolbarMode = "minimal"` hides the Deploy/developer toolbar; CSS also hides `[data-testid="stToolbar"]`.
- Telemetry disabled.

### 5.3 `.env.example`

Documents every config variable with safe defaults and placeholder key. Copying to `.env` and adding a real key enables generation; placeholder values are normalized to missing. `.env` is git-ignored.

### 5.4 `.gitignore`

Ignores secrets (`.env`), virtual environments, Python/pytest caches, `storage/`, model caches, editor/OS files. `.env.example` is explicitly re-included with `!.env.example`. The API key, generated index, and virtual environment were verified as not committed.

### 5.5 `README.md`

End-user and operator documentation: features, architecture, setup, environment table, UI views (Ask and Data files), CLI examples, index caching, evaluation, tests, error handling, design notes, troubleshooting, and data-manager rules. This `docs/` study guide complements it with a from-zero learning path.

---

## 6. Manual-quality checklist for the UI and file manager

These were verified during development with Streamlit's AppTest, Playwright/Chrome against the real server, and direct function tests:

- Page loads dark, Inter font, hidden toolbar, primary Ask button in accent blue.
- Ask with a failing draft shows "Generating answer…" disabled button with spinner + status spinner, then verified result; failed draft triggers repair.
- "Retrieve passages only" shows preview after pending state.
- No API key: warning in sidebar; clicking Ask shows warning and retrieval preview.
- Data files view lists 3 files; Upload shows "1MB per file"; duplicate upload rejected; replace checkbox overwrites; new file creates and rebuilds; selecting a file shows wrapped plain text; remove requires confirmation; last file removal rejected; removing rebuilds and updates sidebar.
- Real live Gemini run produced a verified answer with 6–8 claims; retrieval evaluation 14/14 with real MiniLM.
- 29 pytest tests pass.

---

## 7. Check your understanding

1. How does `app.py` decide whether to run the CLI or the Streamlit app?
2. Why is `raise SystemExit(run_cli())` only in the non-Streamlit branch?
3. What does `--eval` return as exit code when one query fails?
4. Where is the pending loading state stored, and why is the query copied into `pending_query`?
5. Why does the data manager call `pipeline.rebuild_index()` after every mutation?
6. What happens if an upload has two files: one valid and one duplicate without overwrite?
7. Which tests would fail if RRF used `rank` instead of `1/(k+rank)`? Which test checks RRF exactly?
8. Why does the test suite use `HashingEmbedder` instead of real MiniLM?
9. What does `toolbarMode = "minimal"` do?
10. Name three pieces of state stored in `st.session_state` and why each must persist across reruns.

<details>
<summary>Answers</summary>

1. `_in_streamlit()` checks `get_script_run_ctx(...)`; True → `run_streamlit_app()`, False → `run_cli()`.
2. Under Streamlit, raising `SystemExit` interrupts the script runner and leaves AppTest/session state in a bad state. Streamlit scripts should return normally; only process exit codes need `SystemExit`.
3. Exit code 1 (evaluation failures are reported as failure of the CLI command).
4. It is stored in `st.session_state["pending_action"]` / `["pending_query"]` during the click rerun, then consumed on the next rerun. Copying the query prevents edits/other widget changes from altering the question while the blocking request is in flight and ensures the UI can disable controls while keeping the original query.
5. Because the index is built from a snapshot of chunks and embeddings; changing a manual without rebuilding would keep serving stale evidence and citations.
6. The valid file is saved; the duplicate error is collected; the index is rebuilt for the saved file; the user sees a warning-level message listing both "Added ..." and "Skipped: ...".
7. `test_every_demo_query...` indirectly checks ranking; `test_hybrid_index_build_search_and_fusion` explicitly asserts `fused_score == 1/(60+lex_rank) + 1/(60+dense_rank)`.
8. Deterministic, no network, no 90 MB download, fast; it still produces real vectors and exercises FAISS and RRF logic while keeping tests focused on the code under test.
9. It hides developer toolbar options (Deploy, rerun, clear cache) unless configured externally, leaving a clean UI.
10. Examples: `_rag_pipeline` (avoid reinitializing and reloading models), `query_text` (keep user's question across reruns), `result` (keep answer shown across reruns), `pending_action`/`pending_query` (loading state across reruns), `main_view` (stay on Data files after file operations), flash messages (show success/error after rerun).

</details>

---

**Previous:** [06 — Code Walkthrough: Generation and Pipeline](06-code-walkthrough-generation-and-pipeline.md)  
**Next:** [08 — One Question End to End](08-one-question-end-to-end.md)
