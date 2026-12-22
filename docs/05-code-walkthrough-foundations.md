# 05 — Code Walkthrough: The Local Data Layer

**Reading time:** ~35–40 minutes  
**Prerequisites:** [04 — Repository Map](04-repository-map.md)  
**Files covered:** `src/config.py`, `src/text_utils.py`, `src/ingest.py`, `src/manual_store.py`, `src/hybrid_index.py`

This walkthrough explains every class and function in the local data layer: how settings are loaded, how text is tokenized, how manuals become chunks, how files are safely managed, and how BM25 + MiniLM + FAISS form the retrieval index.

> Tip: keep the files open beside this document. Each section starts with the file's purpose, then walks top-to-bottom through the code.

---

## 1. `src/config.py` — settings and secrets

**One sentence:** turns environment variables and `.env` into a validated, immutable `Settings` object without ever leaking the API key.

### 1.1 Module constants

```python
PROJECT_ROOT = Path(__file__).resolve().parent.parent   # .../hybrid-rag-assistant
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
_PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "your-api-key", "replace_me", "changeme"}
```

- `PROJECT_ROOT` is derived from the file location, not the current working directory. So running the app from any folder still finds `.env`, `data/manuals/`, and `storage/index/`.
- `_PLACEHOLDER_KEYS` prevents the example placeholder from being treated as a real key.

### 1.2 Environment parsing helpers

| Helper | What it does | Error behaviour |
| --- | --- | --- |
| `_float_env(name, default)` | Reads an environment variable as `float`; blank/unset → default | `ValueError(f"{name} must be a number...")` |
| `_int_env(name, default)` | Reads as `int`; blank/unset → default | `ValueError(f"{name} must be an integer...")` |
| `_path_env(name, default)` | Reads a path; expands `~`; relative paths are resolved relative to `PROJECT_ROOT` | — |
| `normalise_api_key(raw)` | Strips whitespace; returns `None` for empty/placeholders | — |

Why resolve relative paths against `PROJECT_ROOT`? So `INDEX_DIR=storage/index` in `.env` always means the project's storage, even if Streamlit is launched from a different directory.

### 1.3 `Settings` dataclass

`@dataclass(frozen=True)` means instances are immutable: code cannot accidentally do `settings.top_k = 99`. In `__post_init__`, paths are resolved and fields are validated via `object.__setattr__` (required for frozen dataclasses).

| Field | Env var | Default | Validated rule |
| --- | --- | --- | --- |
| `gemini_api_key` | `GEMINI_API_KEY` | `None` | Placeholders → `None` |
| `gemini_model` | `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Non-empty |
| `embedding_model` | `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Non-empty |
| `manuals_dir` | `MANUALS_DIR` | `data/manuals` | Resolved absolute path |
| `index_dir` | `INDEX_DIR` | `storage/index` | Resolved absolute path |
| `top_k` | `RAG_TOP_K` | `5` | ≥ 1 |
| `candidate_k` | `RAG_CANDIDATE_K` | `12` | ≥ `top_k` |
| `chunk_size` | `RAG_CHUNK_SIZE` | `1000` | ≥ 100 chars |
| `chunk_overlap` | `RAG_CHUNK_OVERLAP` | `160` | 0 ≤ overlap < chunk_size |
| `rrf_k` | `RAG_RRF_K` | `60` | ≥ 1 |
| `verification_threshold` | `VERIFICATION_THRESHOLD` | `0.45` | 0.0–1.0 |
| `max_repair_attempts` | `MAX_REPAIR_ATTEMPTS` | `1` | 0–3 |
| `request_timeout_seconds` | `GEMINI_TIMEOUT_SECONDS` | `45.0` | > 0 and ≤ 300 |
| `max_output_tokens` | `GEMINI_MAX_OUTPUT_TOKENS` | `2048` | 64–8192 |
| `temperature` | `GEMINI_TEMPERATURE` | `0.1` | 0.0–2.0 |

Other members:

- `gemini_configured` property → `bool(self.gemini_api_key)`.
- `Settings.from_env(env_file=None)` classmethod:
  1. `load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)` — real env vars win.
  2. Reads each variable, falling back to defaults.
  3. Returns `Settings(...)`, which triggers validation.
- `public_dict()` returns all non-secret fields plus `gemini_configured: bool`; **the key itself is absent**. Used for safe display/serialization (tested).
- `load_settings(env_file=None)` is a tiny convenience wrapper used by the app and tests.

**Interview point:** if the user exports `GEMINI_API_KEY` in their shell and also has an old value in `.env`, the shell value is used because `override=False`. Changing settings requires restarting the app (the pipeline reads settings when created).

---

## 2. `src/text_utils.py` — the shared tokenizer

**One sentence:** defines what a "token" and a "content term" mean everywhere else in the project.

### 2.1 Regex

```python
_TOKEN_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?", re.IGNORECASE)
_NUMERIC_RE = re.compile(r"^\d+(?:\.\d+)?$")
```

- `[a-z]+` matches letter runs.
- `\d+(?:\.\d+)?` matches an integer or decimal.
- Alternatives are tried left-to-right, so letters and digits split: `GPIO34` → `gpio`, `34`; `F01` → `f`, `01`; `AD-400` → `ad`, `400`; `3.3V` → `3.3`, `v`; `0x0400` → `0`, `x`, `0400`.
- Punctuation and symbols (`%`, `-`, `/`, `+`) are separators. Numbers remain as tokens, so `200%` → `200`.
- `tokenize(text)` returns all tokens lowercased; empty string → `[]`.

Example:

```text
"What causes F01 overcurrent on an AuroraDrive AD-400 and how do I diagnose it?"
→ ['what','causes','f','01','overcurrent','on','an','auroradrive','ad','400','and','how','do','i','diagnose','it']
```

### 2.2 Stopwords and `search_tokens`

`STOPWORDS` is a frozen set of common English function words (`the`, `and`, `how`, `is`, `for`, …). `search_tokens(text)` filters them out:

```text
→ ['causes','f','01','overcurrent','auroradrive','ad','400','diagnose']
```

Two deliberate choices:

1. **Negations are not stopwords.** `no`, `not`, `never`, and `cannot` survive filtering because they change meaning.
2. **Numbers and units are not stopwords.** `v`, `2`, `ms`, `384` remain.

`search_tokens` is used by:
- BM25 corpus construction and query tokenization (`hybrid_index.py`).
- Verifier term analysis (`content_terms` calls it).

### 2.3 `content_terms`, `numeric_tokens`, `is_numeric_token`

- `content_terms(text)` → `list(dict.fromkeys(search_tokens(text)))`: unique tokens in first-seen order. Used as "claim terms" and "evidence terms" in the verifier.
- `numeric_tokens(tokens)` → set of tokens matching `_NUMERIC_RE`. Used to enforce numeric grounding.
- `is_numeric_token(token)` → boolean helper (not used in production flow but available for utility/tests).
- `INSUFFICIENT_CONTEXT` → the exact sentinel string.

**Worked verifier-term example:**

```text
Claim: "F01 trips when the instantaneous output current exceeds 200% ... for 2 ms ..."
content_terms → 16 unique terms: f, 01, trips, instantaneous, output, current,
                exceeds, 200, drive, rated, 2, ms, remains, 150, 10, seconds
numeric subset → {01, 200, 2, 150, 10}
```

That is why the verifier reports "16/16 claim terms and all numbers found" for this sentence.

---

## 3. `src/ingest.py` — manuals to chunks

**One sentence:** reads Markdown/text manuals and produces deterministic, heading-aware, bounded, overlapping chunks with stable IDs.

### 3.1 `Chunk` dataclass

```python
@dataclass(frozen=True)
class Chunk:
    chunk_id: str       # stable unique ID
    source: str         # relative file name, e.g. "inverter_fault_guide.md"
    title: str          # document title (from H1 or filename)
    section: str        # breadcrumb, e.g. "Fault code reference > F01 — Output overcurrent"
    text: str           # chunk body
    chunk_index: int    # global ordinal across the corpus
```

- `embedding_text` property = `title + "\n" + section + "\n" + text`. Used for **both** BM25 and MiniLM so heading context is searchable.
- `to_dict` / `from_dict` are used by index persistence (`metadata.json`).
- `IngestError(RuntimeError)` is raised for missing directories, unreadable files, or empty corpus.

### 3.2 `manual_files(manuals_dir)`

- Recursively collects `*.md`, `*.markdown`, `*.txt` (suffix case-insensitive).
- Sorts by relative path (casefold) for deterministic chunk ordering.
- Raises `IngestError` if the directory does not exist or contains no supported files.
- Note: the UI data manager (`manual_store.list_manual_files`) only lists **direct children**; ingestion still reads nested files. This is documented in README.

### 3.3 `parse_markdown_sections(text, fallback_title)`

Returns `(title, [(section_path, body), ...])`.

Algorithm:

1. Maintain `heading_stack` of `(level, heading)` and `body` lines.
2. Toggle `in_fence` on lines starting with ``` or ~~~; headings inside fences are treated as ordinary body text.
3. On a Markdown heading `^(#{1,6})\s+...`:
   - `flush()` any accumulated body as a section with the current breadcrumb.
   - Level 1 (`#`): set document `title`, clear the breadcrumb stack, do not add the H1 itself to body.
   - Level 2–6: pop headings with level ≥ current, append the new heading; `section` becomes `" > ".join(stack)`.
4. At end, flush remaining body.
5. Text before the first H2 (for example the synthetic blockquote under the H1) becomes section `"Overview"`.
6. If no sections were found but raw text exists, wrap it as `"Overview"`.
7. `_clean_heading` collapses whitespace and strips trailing `#`; `_stem_title` builds a fallback title from the filename.

Example from the inverter manual:

```text
## Fault code reference          → stack [(2, "Fault code reference")]
### F01 — Output overcurrent    → stack [(2,...), (3,...)]
Section = "Fault code reference > F01 — Output overcurrent"
```

This breadcrumb is what the UI displays in source expanders and what the verifier includes as evidence context.

### 3.4 `split_text(text, chunk_size, chunk_overlap)`

- If `len(text) <= chunk_size`, returns `[text]`.
- Otherwise slides windows:
  - `end = start + chunk_size` (or end of text).
  - If not at end, look for the best cut in the **second half** of the window: first `"\n\n"` (paragraph break), then `"\n"` (line break), then `" "` (space). If none, cut at the hard limit.
  - Emit `text[start:end].strip()`.
  - Next `start = max(end - chunk_overlap, start + 1)`, then move forward to the next space if that start falls in the middle of a word.
  - Guards (`start + 1`, fallback to `end`) guarantee progress even with pathological input such as one giant "word".
- Why overlap 160? If a sentence spans a cut, the next chunk starts 160 chars earlier and likely includes it. Because chunks are stripped and boundaries vary, overlap is approximate, not a guarantee for every token.
- Why prefer paragraph → line → space? It avoids cutting words and keeps Markdown tables/lists intact where possible.
- Validation: `chunk_size >= 1`, `0 <= overlap < chunk_size`; config additionally requires `chunk_size >= 100`.

### 3.5 `_section_chunks(...)`

For each `(section_ordinal, (section, body))` and each `(part_index, piece)` from `split_text`:

```text
chunk_id = f"{relative_source}::s{section_ordinal:02d}-{slug(section)[:36]}::p{part_index}-{sha1(...)[:8]}"
```

- `_slugify` lowercases and replaces non-alphanumerics with `-`.
- The 8-hex SHA-1 digest uses `source | section | part_index | first 80 chars of piece`.
- `chunk_index` is the global ordinal across all manuals, assigned in sorted file order.
- Deterministic IDs make debugging and citation exploration easier; note that editing text can change the digest part of the ID for that chunk.

### 3.6 `load_chunks(...)` and `ingest_from_settings(...)`

`load_chunks` loops manuals, reads UTF-8 (`utf-8-sig` strips a BOM), handles `.txt` as one `Overview` section, otherwise calls `parse_markdown_sections`, skips empty manuals/sections, and calls `_section_chunks`. If nothing is produced → `IngestError`. `ingest_from_settings` is a thin wrapper that reads config values and logs counts.

**Current corpus shape (at the time of writing):** 3 manuals → 43 chunks.

**Interview points**

- This is not a full CommonMark parser; it is a pragmatic heading-aware splitter for Markdown/text manuals. Tables are kept as plain lines inside chunks.
- Character-based sizing is simple, but MiniLM tokenizes with subwords and truncates beyond 256 tokens; some table-heavy chunks are longer than that in tokens. That is a known limitation, not a hidden failure: BM25 and the prompt still receive full text.
- Stable deterministic ordering is important for reproducible tests, cached embeddings, and RRF tie-breaking.

---

## 4. `src/manual_store.py` — safe file management

**One sentence:** the data layer behind the **Data files** UI view, enforcing filename, encoding, size, atomicity, and corpus-safety rules.

### 4.1 Constants, errors, dataclass

- `MAX_MANUAL_BYTES = 1_000_000` (decimal 1 MB).
- `_MAX_FILENAME_LENGTH = 120`.
- `_FILENAME_RE = r"^[A-Za-z0-9][A-Za-z0-9._ -]*$"` (must start alphanumeric; then letters, digits, dots, underscores, spaces, hyphens).
- `ManualFileError(ValueError)` — expected, user-correctable failures.
- `ManualFile(name, size_bytes, modified_at)` with `modified_label` (`YYYY-MM-DD HH:MM`) and `to_dict`.

### 4.2 Filename normalization and path safety

`normalise_manual_filename(filename)`:

1. Convert `\` to `/`, strip whitespace.
2. Take only the last path component — so `../../evil.md` becomes `evil.md` and `folder/sub/Guide.md` becomes `Guide.md`. Directory components are stripped, not preserved.
3. Reject empty names, names starting with a dot (hidden files), names longer than 120 characters, names not matching the regex, and suffix not in `SUPPORTED_SUFFIXES`.
4. Return the normalized name.

`_manual_path(manuals_dir, filename)`:

- Resolves the manual directory (`.expanduser().resolve()`).
- Resolves `directory / name` and checks `path.parent == directory` as a second path-traversal defence.
- Returns `(directory, name, path)`.

This "sanitize, then verify containment" pattern is defence in depth: the regex already disallows `/` and `..` traversal, and the resolved-parent check catches anything unexpected.

### 4.3 `list_manual_files` and `read_manual_file`

- `list_manual_files`: returns `[]` if directory missing; iterates direct children only; ignores hidden files, directories, and unsupported suffixes; sorts case-insensitively by name.
- `read_manual_file`: validates path, requires an existing regular file, reads UTF-8 with BOM stripping; wraps OS/Unicode errors in `ManualFileError`.

### 4.4 `save_manual_file(manuals_dir, filename, content, *, overwrite=False)`

Step by step:

1. Validate path/name.
2. Accept `bytes` (decode as UTF-8-sig; invalid → `ManualFileError("File must be UTF-8 text.")`) or `str`; any other type rejected.
3. Reject content that is empty after `.strip()`.
4. Encode to UTF-8; reject if `len(encoded) > MAX_MANUAL_BYTES`. Note size is measured on encoded bytes, not characters.
5. If destination exists:
   - if not a regular file → error;
   - if `overwrite=False` → error naming the conflict;
   - if `overwrite=True` → allowed.
6. `directory.mkdir(parents=True, exist_ok=True)`.
7. Write `encoded` to `.<name>.<8-hex>.tmp` in the same directory, then `os.replace(temp, path)`. `finally` removes the temp file if it still exists.
8. Return `ManualFile` metadata for the saved path.

Why atomic replace? If the process crashes mid-write, the original file is untouched and no half-written manual becomes searchable. `os.replace` is atomic on the same filesystem.

### 4.5 `delete_manual_file(manuals_dir, filename, *, keep_last=True)`

1. Validate path and existence.
2. If `keep_last`, list remaining supported files excluding this one; if none remain, raise `ManualFileError("At least one manual file must remain...")`.
3. `path.unlink()`, wrapping errors.
4. Return the removed name.

**UI connection:** `_render_data_manager` calls `save_manual_file` for uploads (with the replace checkbox mapped to `overwrite`) and new-file forms, calls `read_manual_file` for viewing, and `delete_manual_file` for removal. After each successful mutation it calls `pipeline.rebuild_index()` and clears stored results. See file 07 for the UI flow.

**Interview points**

- Why not trust the uploaded filename? It can contain path components, invalid characters, or unsupported extensions; sanitizing/validating at the storage boundary protects the filesystem regardless of UI behaviour.
- Why `bytes` size check? UTF-8 characters can use multiple bytes; Streamlit uploads provide bytes, so an exact limit must be on encoded bytes.
- Why keep at least one manual? With zero manuals, indexing and retrieval cannot function; preventing an accidental empty corpus keeps the app usable. (Deleting all files outside the UI is still possible on disk and would cause a clear `IngestError` on rebuild.)

---

## 5. `src/hybrid_index.py` — BM25 + MiniLM + FAISS

**One sentence:** builds, saves, loads, and queries the hybrid retrieval index, fusing lexical and dense rankings with RRF.

This is the biggest and most interview-relevant module. We'll go piece by piece.

### 5.1 Error classes and `Embedder` protocol

- `LocalIndexError(RuntimeError)` — base for index problems.
- `IndexCompatibilityError(LocalIndexError)` — cache exists but belongs to a different model/settings/corpus, or is corrupt.
- `IndexBuildError(LocalIndexError)` — embedder output invalid, model unavailable, etc.
- `Embedder(Protocol)` — structural interface: `model_name: str` and `encode(texts, normalize_embeddings=True) -> np.ndarray`. Both `SentenceTransformerEmbedder` and the tests' `HashingEmbedder` satisfy it; tests inject the fake without changing `HybridIndex` logic (dependency injection / duck typing).

### 5.2 `SentenceTransformerEmbedder`

```python
SentenceTransformerEmbedder(model_name="all-MiniLM-L6-v2", batch_size=32, max_threads=4)
```

- `_model` starts as `None`: constructing the embedder does **not** download or load anything.
- `_load()` (called on first encode):
  - Lazy-imports `torch` and `SentenceTransformer`; missing package → `IndexBuildError` with install hint.
  - Calls `torch.set_num_threads(min(max_threads, cpu_count))` and `torch.set_num_interop_threads(1)` (RuntimeError caught).
  - Loads `SentenceTransformer(model_name, device="cpu")`; failures → `LocalIndexError` with a message about the ~90 MB Hugging Face download/cache.
- `encode(texts, normalize_embeddings=True)`:
  - Empty input → `(0, 0)` array (edge case).
  - Calls `model.encode(..., batch_size=32, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True)`.
  - Returns contiguous `float32` NumPy array.
  - Wraps runtime errors as `IndexBuildError`.

Why CPU? Requirement: lightweight local retrieval, no GPU needed. Why lazy? Importing PyTorch is slow and uses memory; users who only open the Data files page or run config tests should not pay that cost.

### 5.3 `RetrievedChunk`

Frozen dataclass returned by `search`:

```text
chunk           the Chunk object (text + metadata)
rank            1-based final RRF rank (1 = best)
fused_score     RRF score
lexical_rank    rank in BM25 candidate list, or None if not a BM25 candidate
dense_rank      rank in FAISS candidate list, or None
lexical_score   raw BM25 score (0.0 if absent)
dense_score     raw cosine similarity (0.0 if absent)
```

`to_dict()` flattens these plus chunk fields. This is what `app.py` returns in JSON and what the UI displays in source expanders.

### 5.4 `_build_bm25(chunks)`

```python
corpus = [search_tokens(chunk.embedding_text) for chunk in chunks]
return BM25Okapi(corpus)
```

- Each document is the tokenized `embedding_text` (title + section + body).
- BM25 statistics (document frequencies, average length) are computed from this corpus.
- Rebuilt on load because it is cheap and not serialized.

### 5.5 `corpus_fingerprint(manuals_dir, *, chunk_size, chunk_overlap)`

- Creates a SHA-256 hash.
- Iterates `manual_files(manuals_dir)` in deterministic order.
- Mixes in relative path, raw bytes, and separators.
- Mixes in `chunk_size` and `chunk_overlap`.
- Returns hex digest.

It changes if any manual is added/removed/edited or if chunking settings change. It does **not** include the embedding model name — that is compared separately in `load` via metadata. This fingerprint is the cache invalidation mechanism.

### 5.6 `_as_float32_matrix(vectors)`

- `np.ascontiguousarray(vectors, dtype=np.float32)`.
- Requires 2-D and second dimension > 0; otherwise `IndexBuildError` with the actual shape.
- Used for both corpus matrix and query vector (query gets shape `(1, 384)`).

### 5.7 `HybridIndex.__init__` and stats

Fields: `chunks` (tuple), `_bm25`, `_index` (FAISS), `embedder`, `index_dir`, `rrf_k`, `fingerprint`.
Validation: chunks non-empty, `rrf_k >= 1`.

- `dimension` → `self._index.d` (384 for MiniLM).
- `document_count` → unique `chunk.source` count.
- `stats()` returns chunk count, document count, dimension, embedding model, RRF k, fingerprint, index dir. The sidebar displays most of these.

### 5.8 `search(query, top_k=None, *, k=12)` — the heart of retrieval

Let's trace every step.

**Inputs/validation**

- Empty/non-string query → `ValueError`.
- `top_k` default 5; must be ≥ 1.
- `limit = min(k, len(chunks))`; if no chunks → return `[]`.
- Pipeline passes `k = max(settings.candidate_k, top_k)` (default 12).

**Step 1 — BM25 ranking**

```python
query_terms = search_tokens(query)
lexical_scores = np.asarray(self._bm25.get_scores(query_terms), dtype=np.float64)
lexical_candidates = [
    (index, score)
    for index in np.argsort(-lexical_scores, kind="stable")[:limit]
    if score > 0.0
]
```

- `np.argsort(-scores, kind="stable")` gives descending score order; stable keeps lower index first on ties.
- Only the top `limit` with strictly positive score become candidates. If no terms match (or all scores ≤ 0), the lexical list is empty; dense still works.
- Negative BM25 scores are possible from IDF behavior and are intentionally excluded.

**Step 2 — Dense ranking**

```python
query_vector = _as_float32_matrix(self.embedder.encode([query], normalize_embeddings=True))
if query_vector.shape[1] != self.dimension:
    raise IndexBuildError(...)
dense_scores, dense_indices = self._index.search(query_vector, limit)
dense_candidates = [(int(idx), float(score)) for idx, score in zip(...) if idx >= 0]
dense_candidates.sort(key=lambda item: (-item[1], item[0]))
```

- The query is encoded by the **same** MiniLM model that encoded chunks; dimension mismatch is an explicit error.
- FAISS returns `(scores, indices)` arrays of shape `(1, limit)`; `-1` indices (fewer vectors than requested, though `limit` already clamps) are skipped.
- Candidates are sorted by score descending and index for determinism.

**Step 3 — Reciprocal Rank Fusion**

```python
for rank, (index, score) in enumerate(lexical_candidates, start=1):
    fused_scores[index] += 1.0 / (self.rrf_k + rank)
    lexical_rank[index] = rank
    lexical_score[index] = score

for rank, (index, score) in enumerate(dense_candidates, start=1):
    fused_scores[index] += 1.0 / (self.rrf_k + rank)
    dense_rank[index] = rank
    dense_score[index] = score
```

- Each candidate's RRF score is the sum of contributions from whichever lists contain it.
- A chunk only in dense still has a score; a chunk only in BM25 still has a score.
- Ties in final sorting: higher `dense_score`, then lower `chunk_index` (stable deterministic order).

**Step 4 — Build results**

Take top `top_k` entries and wrap as `RetrievedChunk` with `rank` 1..n.

> **Worked example:** if chunk X is BM25 rank 1 and dense rank 1, RRF = 1/61 + 1/61 = 0.0327869. If chunk Y is BM25 rank 4 and dense rank 2, RRF = 1/64 + 1/62 = 0.0317540. X ranks above Y because being top in both is strong evidence.

**Why not weighted score addition?** BM25 and cosine scores are not calibrated; rank fusion is robust without normalization. The trade-off is losing score-gap information.

### 5.9 `build(...)` classmethod

```python
HybridIndex.build(
    manuals_dir, index_dir, embedder,
    chunk_size=1000, chunk_overlap=160, rrf_k=60, persist=True,
)
```

Steps:

1. `load_chunks(...)`.
2. Log count.
3. Encode `[chunk.embedding_text ...]` with `normalize_embeddings=True`; validate matrix shape and row count matches chunks.
4. Create `faiss.IndexFlatIP(d)` and `add(matrix)`.
5. Compute `corpus_fingerprint`.
6. Construct `HybridIndex` with BM25 built from chunks.
7. Optionally `persist(...)`.
8. Return.

If `embedder.encode` raises (e.g., download failure), it propagates as `LocalIndexError`/`IndexBuildError`; `load_or_build` lets build errors surface because there is no usable index to fall back to.

### 5.10 `persist(...)`

Writes into `index_dir`:

- `index.faiss` via `faiss.write_index` to `.index.faiss.tmp`, then `os.replace`.
- `metadata.json` via `.metadata.json.tmp`, then `os.replace`.

Metadata fields:

| Field | Meaning |
| --- | --- |
| `format_version` | `1`; checked on load |
| `fingerprint` | corpus + chunking SHA-256 |
| `built_at` | UTC ISO timestamp |
| `embedding_model` | must match `embedder.model_name` on load |
| `dimension` | 384 |
| `chunk_size`, `chunk_overlap` | informational |
| `chunk_count` | must equal `len(chunks)` |
| `chunks` | list of `Chunk.to_dict()` (includes full text) |

Temporary files are cleaned up in `except`; `finally`-style cleanup? The code catches any exception, unlinks temp files, and raises `LocalIndexError`.

### 5.11 `load(...)` classmethod

Checks in order:

1. Both `metadata.json` and `index.faiss` exist; otherwise `FileNotFoundError`.
2. Metadata JSON parses to a dict; otherwise `IndexCompatibilityError`.
3. `format_version == 1`.
4. `embedding_model == embedder.model_name`.
5. If `expected_fingerprint` provided, equal to metadata fingerprint.
6. `chunks` list non-empty and every item converts via `Chunk.from_dict`.
7. `chunk_count == len(chunks)`.
8. `faiss.read_index` succeeds.
9. `faiss_index.ntotal == len(chunks)`.
10. metadata `dimension == faiss_index.d`.
11. Builds BM25 from chunks; returns `HybridIndex`.

Any validation failure raises `IndexCompatibilityError`, which the caller treats as "cache unusable; rebuild".

### 5.12 `load_or_build(...)` classmethod

```python
HybridIndex.load_or_build(manuals_dir, index_dir, embedder, chunk_size, chunk_overlap, rrf_k, force_rebuild=False)
```

- If not `force_rebuild`:
  - compute current fingerprint;
  - call `load(..., expected_fingerprint=fingerprint)`;
  - return cached index on success;
  - catch `FileNotFoundError`, `IndexCompatibilityError`, `IngestError` (expected cache invalid) → log info and rebuild;
  - catch any other exception (e.g., corrupt FAISS file raising a different error) → log warning and rebuild.
- Build and persist a new index.

This makes cold starts resilient: a stale or corrupted cache never prevents the app from starting; it is replaced. `pipeline.rebuild_index` calls `HybridIndex.build` directly (ignoring cache).

### 5.13 Cache invalidation scenarios

| Event | What happens |
| --- | --- |
| Edit manual via UI or disk | Fingerprint changes → next `load_or_build`/manual `rebuild_index` rebuilds |
| Change `RAG_CHUNK_SIZE` or `CHUNK_OVERLAP` | Fingerprint changes → rebuild |
| Change `EMBEDDING_MODEL` via `.env` | `embedding_model` mismatch → rebuild |
| Delete `storage/index` | `FileNotFoundError` → rebuild |
| Corrupt `metadata.json` | JSON error → `IndexCompatibilityError` → rebuild |
| Corrupt `index.faiss` with wrong vector count | check fails → rebuild |
| Change `RAG_RRF_K` only | No rebuild needed (fusion parameter applied at search time; metadata doesn't include it) |
| Change `GEMINI_MODEL` only | No rebuild needed (generation-only) |

**Interview points**

- `HybridIndex` is both a **builder** and a **search engine** for a small corpus; it hides BM25, FAISS, embedding, and fusion behind `search`.
- Lazy loading and `load_or_build` are what make the first run cost more and later runs fast.
- RRF uses only ranks (not scores), which avoids normalization and makes scores comparable across queries.
- Exact flat FAISS is the right trade-off at this scale; approximate indexes would add complexity without benefit.
- The full chunk text lives in `metadata.json`, while vectors live in `index.faiss`; BM25 lives only in memory.

---

## 6. Quick self-check for file 05

1. Where is the default Gemini model defined, and what environment variable overrides it?
2. What does `public_dict()` deliberately omit?
3. Tokenize `"GPIO34 at 3.3 V and F01"` using `search_tokens` (assume "at" and "and" are stopwords).
4. What section breadcrumb does `### F01 — Output overcurrent` get inside `## Fault code reference`?
5. What are the three preferred cut characters in `split_text`, in order?
6. What happens if an uploaded manual named `../../evil.md` is saved?
7. Why is a 200-character manual of 300 bytes rejected by `save_manual_file`? (Trick question — check the limit.)
8. In `HybridIndex.search`, what happens if no BM25 token matches the query?
9. Compute the RRF score for a chunk that is dense rank 3 and not in the BM25 candidate list, with `rrf_k=60`.
10. List three conditions that make `HybridIndex.load` reject a cache.

<details>
<summary>Answers</summary>

1. `DEFAULT_MODEL = "gemini-3.5-flash-lite"` in `src/config.py`; `GEMINI_MODEL` overrides it.
2. `gemini_api_key`.
3. `['gpio','34','3.3','v','f','01']`.
4. `Fault code reference > F01 — Output overcurrent`.
5. Paragraph break `\n\n`, then line break `\n`, then space ` `.
6. It is normalized to `evil.md` (directory parts stripped) and saved in `data/manuals/evil.md`; it cannot escape the directory.
7. It isn't rejected for size: 300 bytes is far below 1,000,000 bytes. Size limit is on UTF-8 bytes, max 1 MB.
8. `lexical_candidates` is empty for that query; dense candidates still produce results and RRF uses only dense contributions.
9. 1/(60+3) = 1/63 ≈ 0.015873.
10. Any three: missing files, bad JSON, wrong `format_version`, embedding model mismatch, fingerprint mismatch, empty/invalid chunk metadata, chunk count mismatch, unreadable FAISS index, vector count mismatch, dimension mismatch.

</details>

---

**Previous:** [04 — Repository Map](04-repository-map.md)  
**Next:** [06 — Code Walkthrough: Generation and Pipeline](06-code-walkthrough-generation-and-pipeline.md)
