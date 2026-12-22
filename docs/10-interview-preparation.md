# 10 — Interview Preparation: Q&A, Glossary, and Numbers to Remember

**Reading time:** ~30–40 minutes (or 10 minutes for the rapid-review sections)  
**Prerequisites:** all previous files  
**Goal:** answer any question about this codebase confidently and honestly, connect it to general neural-network/LLM knowledge, and avoid common traps.

---

## 1. The 60-second project pitch

> "I built a hybrid Retrieval-Augmented Generation assistant with deterministic citation verification. The documents are three technical manuals. Ingestion parses Markdown headings and splits content into overlapping chunks of up to 1,000 characters while preserving a section breadcrumb. Each chunk is indexed twice: once with BM25 for exact lexical matches like fault codes and pin numbers, and once with a local `all-MiniLM-L6-v2` sentence-transformer that produces normalized 384-dimensional vectors stored in a FAISS flat inner-product index. At query time both retrievers return candidates, and I fuse their rankings with Reciprocal Rank Fusion using k=60. The top five passages are labelled S1–S5 and sent to Gemini 3.5 Flash Lite through the official `google-genai` SDK, with a strict prompt that allows answering only from evidence, requires a bracketed citation in every factual sentence, and requires an explicit `INSUFFICIENT_CONTEXT` abstention when evidence is missing. After generation, a local verifier checks every sentence for citation presence, valid citation IDs, exact numeric agreement, and at least 45% content-term overlap with the cited passages. If verification fails, it sends the specific failed claims back to Gemini for one repair pass and keeps whichever draft has the better verification report. The app is a dark-mode Streamlit UI with a question view, claim-check and source tabs, a real loading state, plus a safe manual-file manager that uploads, creates, views, and removes manuals and automatically rebuilds the index. It has 29 offline tests and a 14-query retrieval evaluation, both passing."

---

## 2. Whiteboard architecture (draw this from memory)

```text
                  OFFLINE / CACHED
 data/manuals/*.md ──► ingest.py ──► chunks (≤1000 chars, 160 overlap)
                                         │
                         ┌───────────────┴────────────────┐
                         ▼                                ▼
                  BM25Okapi index                 MiniLM encoder (CPU)
                  (tokenized chunks)              normalized 384-d vectors
                                                          │
                                                          ▼
                                                   FAISS IndexFlatIP
                                                          │
                                                   storage/index/ cache

                  ONLINE / PER QUESTION
 question ──► tokenize ──┬──► BM25 top-12 ──┐
                         │                   ├──► RRF (k=60) ──► top-5 [S1]…[S5]
                         └──► Dense top-12 ──┘                         │
                                                                       ▼
                                                           Gemini 3.5 Flash Lite
                                                           (evidence-only prompt)
                                                                       │
                                                                       ▼
                                                          CitationVerifier (per sentence)
                                                           citation present + valid?
                                                           all numbers in cited source?
                                                           ≥45% content-term overlap?
                                                                       │
                                                 pass ◄────────────────┴──────────────► fail
                                                  │                                     │
                                                  ▼                                     ▼
                                            answer + report                    feedback → repair
                                                                               (1 attempt) → re-verify
                                                                               keep better draft
```

---

## 3. Numbers to remember

| Value | Meaning |
| --- | --- |
| **3** | Bundled manuals (inverter, ESP32, OSPF) |
| **43** | Chunks in the current real index (varies if manuals change) |
| **384** | Embedding dimension of `all-MiniLM-L6-v2` |
| **22.7 M** | Approximate parameters of `all-MiniLM-L6-v2` |
| **256** | Max word-piece input length of MiniLM (longer embedding text is truncated; 11/43 chunks exceed at time of writing) |
| **1000 / 160** | Default max chunk size (characters) / chunk overlap |
| **12 / 5** | `candidate_k` per retriever / `top_k` final passages |
| **60** | RRF smoothing constant `rrf_k` |
| **0.45** | Default verification term-grounding threshold |
| **1** | Default max repair attempts |
| **45 s** | Default Gemini request timeout (`HttpOptions.timeout = 45000` ms) |
| **2048** | Default max output tokens |
| **0.1** | Default temperature |
| **`gemini-3.5-flash-lite`** | Default Gemini model |
| **14** | Demo/evaluation queries, all 14 pass source recall@5 and term coverage with real MiniLM |
| **29** | Offline pytest tests |
| **`attempts=1`** | SDK HTTP retries disabled (fail fast) |
| **1 MB** | Max uploaded/created manual size (`1,000,000` bytes) |
| **~66 KB** | Raw vector storage for 43 × 384 float32 values (index directory ~116 KB including metadata) |
| **~90 MB** | MiniLM download size |

---

## 4. Glossary

| Term | One-line definition |
| --- | --- |
| **RAG** | Retrieval-Augmented Generation: retrieve relevant documents, put them in the prompt, then generate an answer. Model weights are unchanged. |
| **Corpus** | The collection of documents being searched. |
| **Chunk** | A small indexed piece of a document with metadata (source, title, section, text, ID). |
| **Token** | A unit of text. Our search tokenizer splits into lowercase words/numbers; MiniLM uses subword tokens. |
| **Stopword** | A common function word removed from search/verification; negations are kept in this repo. |
| **BM25** | Statistical lexical ranking function combining term frequency saturation, inverse document frequency, and length normalization. |
| **IDF** | Inverse document frequency: rare terms are more informative than terms appearing everywhere. |
| **Embedding** | A dense learned vector representing meaning. |
| **Bi-encoder** | Encodes query and document independently, enabling precomputed document vectors. |
| **Transformer** | Neural architecture based on self-attention and feed-forward layers; foundation of BERT, MiniLM, Gemini. |
| **Self-attention** | Operation letting each token weigh information from other tokens using Query/Key/Value projections. |
| **Mean pooling** | Averaging token vectors into one sentence vector. |
| **L2 normalization** | Scaling a vector to length 1; makes dot product equal cosine similarity. |
| **Cosine similarity** | Dot product of two normalized vectors; measures angle/meaning similarity in [-1, 1]. |
| **FAISS** | Library for similarity search over dense vectors. |
| **`IndexFlatIP`** | Exact FAISS index comparing query vector to every stored vector using inner product. |
| **Hybrid search** | Combining lexical and dense retrieval. |
| **RRF** | Reciprocal Rank Fusion: `Σ 1/(k + rank)` across retrievers; uses ranks only. |
| **Top-k / candidate-k** | Final citations shown and passages per retriever before fusion. |
| **Prompt** | The text sent to the LLM: instructions + question + evidence. |
| **System instruction** | High-priority instruction setting the model's behaviour and output contract. |
| **Grounding** | Tying generated statements to specific evidence. |
| **Citation ID `[S#]`** | Label mapping a sentence to a retrieved passage. |
| **Hallucination** | A fluent but unsupported/false generated claim. |
| **Abstention** | Model outputs `INSUFFICIENT_CONTEXT`; treated as valid non-answer (`abstained`, passed=True). |
| **Citation coverage** | Fraction of claim sentences that contain at least one citation ID. |
| **Support score** | Fraction of unique content terms in a claim found in the cited evidence. |
| **Numeric grounding** | Hard requirement that every numeric token in the claim appears in cited evidence. |
| **NLI** | Natural Language Inference: deciding entailment/contradiction; our verifier is *not* an NLI model. |
| **Repair loop** | Re-prompting with verifier feedback after a failed draft. |
| **Retrieval recall@k** | Fraction of relevant/expected items found in the top k results. |
| **Temperature** | LLM sampling randomness; 0.1 for faithful extraction. |
| **429** | HTTP "Too Many Requests"; rate limit or quota exceeded. |
| **Fingerprint** | SHA-256 over manual bytes + chunk settings used to invalidate stale index cache. |
| **Protocol (typing)** | Structural interface (`Embedder`) allowing fake embedders in tests. |

---

## 5. Rapid Q&A by topic

### A. RAG and overall design

**Q1. Why use RAG instead of fine-tuning Gemini on the manuals?**  
RAG is cheaper, updates instantly when manuals change, needs no training compute, works with a free hosted API, and gives quotable evidence for citations. Fine-tuning would require retraining on every manual edit and still would not inherently produce reliable per-sentence citations.

**Q2. Walk me through what happens when I click "Get verified answer".**  
`app.py` enters a two-pass pending state (disabled spinner button + status spinner), calls `RAGPipeline.answer(query)`. The pipeline retrieves top-5 passages via `HybridIndex.search` (BM25 + MiniLM/FAISS + RRF), builds `SourcePassage` objects, prompts Gemini with strict citation rules, verifies each sentence, optionally requests one repair with feedback and keeps the better draft, and returns a `RAGResult`. The result is stored in session state and the UI reruns to show Answer, Claim checks, and Sources tabs.

**Q3. What are the three main stages?**  
Retrieval (local; BM25 + dense + RRF), Generation (remote Gemini with evidence-only prompt), Verification (local deterministic per-sentence checks with optional repair).

**Q4. Why store "chunks" instead of whole documents?**  
Context limits, cost, focus, and citation precision. A citation to one focused section is more useful than a citation to a whole manual; embeddings also represent short focused sections more accurately.

**Q5. What happens if retrieval returns passages but the question is unanswerable from them?**  
Gemini is instructed to output exactly `INSUFFICIENT_CONTEXT`; the verifier classifies this as `abstained` with `passed=True` and zero claims. The UI shows an "Insufficient evidence" info message and still shows sources.

**Q6. Does the LLM see the whole corpus?**  
No. Only the top-k retrieved passages (default 5) labelled `[S1]`–`[S5]`.

**Q7. Where does the "brain" of retrieval run vs. the "brain" of generation?**  
Retrieval: locally on CPU (rank-bm25, PyTorch/MiniLM, FAISS). Generation: remotely on Google's servers via `google-genai`.

**Q8. What would you improve first?**  
Token-aware chunking (some chunks exceed MiniLM's 256-token window), then an NLI/LLM judge as a second verifier stage, then UI tests with AppTest, and better retrieval metrics/reranking for larger corpora.

### B. Neural networks, Transformers, embeddings

**Q9. What is a neural network in one sentence?**  
A parameterized function made of layers of weighted sums plus nonlinear activations, whose weights are adjusted during training to minimize a loss.

**Q10. Why are nonlinear activation functions necessary?**  
Without them, stacked linear layers collapse to a single linear map and cannot model complex relationships.

**Q11. What is backpropagation?**  
An application of the chain rule that computes gradients of the loss with respect to every weight, from output layer backwards; combined with gradient descent it updates weights.

**Q12. Do we train or fine-tune any model in this project?**  
No. MiniLM is used for inference; Gemini is prompted via API. RAG changes the prompt, not weights.

**Q13. What is a Transformer and why is it important?**  
Architecture from "Attention Is All You Need" (2017) built on self-attention + feed-forward layers. Attention lets each token gather context from all relevant tokens, enabling contextual representations and modern LLMs.

**Q14. Explain self-attention simply.**  
Each token forms a Query ("what I need"), Keys ("what each token offers"), and Values ("information to pass"). Query–Key similarity → softmax weights → weighted sum of Values. Multi-head attention does this in parallel with different projections.

**Q15. Encoder vs. decoder?**  
Encoders attend bidirectionally and output contextual token vectors (MiniLM/BERT). Decoders attend causally and generate next tokens (Gemini/GPT). We use an encoder locally for embeddings, a decoder remotely for text generation.

**Q16. How does MiniLM produce one vector for a chunk?**  
The chunk's subword tokens go through a 6-layer MiniLM encoder → token vectors → mean pooling → L2 normalization → 384-d vector.

**Q17. Why is a bi-encoder faster for search than a cross-encoder?**  
Bi-encoder encodes documents once offline; only the query is encoded at search time. A cross-encoder must jointly process query and every candidate document at query time.

**Q18. What is knowledge distillation?**  
Training a smaller student model to imitate a larger teacher's behaviour or internal relations (MiniLM distills self-attention relations), giving a compact model with much of the capability.

**Q19. What does `all-MiniLM-L6-v2` mean?**  
`all` = trained on a broad collection of datasets; `MiniLM` = distilled mini Transformer; `L6` = 6 layers; `v2` = second version. Output: 384 dimensions, max input 256 tokens, ≈22.7M parameters.

**Q20. Why does cosine similarity work as "semantic similarity"?**  
Training arranges texts with similar meaning/context near each other in vector space. Dot product of normalized vectors measures how aligned their directions are.

**Q21. What is the difference between token and sentence embeddings?**  
Token embeddings are per-token contextual vectors from the encoder; sentence embeddings collapse all token vectors (pooling + normalization) into one vector returned by `encode`.

**Q22. Why can't we rely only on MiniLM for `F01` vs `F02`?**  
Dense vectors compress meaning; exact rare identifiers and numeric details may blur. BM25 keeps exact tokens, and the numeric verifier hard-checks numbers.

**Q23. Does MiniLM see the entire chunk?**  
Only up to 256 word pieces. Title + section + body forms `embedding_text`; at the time of writing 11 of 43 chunks exceed that and are truncated for dense encoding, though BM25 and the LLM get the full text. Character-based chunking does not guarantee token limits.

### C. Hybrid retrieval, BM25, FAISS, RRF

**Q24. Explain BM25 without writing the formula.**  
Score a chunk by query term matches: rare terms count more (IDF), repeated occurrences have diminishing returns (TF saturation), and longer chunks are normalized so length alone doesn't inflate score.

**Q25. Why can BM25 scores be zero or negative, and what does the code do?**  
Terms present in almost every document have IDF at or below zero. `HybridIndex.search` keeps only candidates with score > 0 so non-matches don't get arbitrary RRF credit; dense retrieval still contributes candidates.

**Q26. Why hybrid search instead of only dense?**  
BM25 excels at exact codes/pins/numbers and needs no model; dense handles paraphrase. They fail differently, so fusion is more robust.

**Q27. Explain RRF with an example.**  
`RRF(c) = 1/(60 + lex_rank) + 1/(60 + dense_rank)`. A chunk ranked #1 by both gets 2/61 ≈ 0.03279. A chunk #4 lexical and #2 dense gets 1/64 + 1/62 ≈ 0.03175. Higher rank (better) yields larger contribution; missing from a list contributes zero.

**Q28. Why not add normalized BM25 and cosine scores?**  
Normalization choices are arbitrary, score distributions differ, and a single retriever's scale can dominate. RRF uses ranks only, avoiding calibration. Trade-off: it discards score-magnitude information.

**Q29. Why is `IndexFlatIP` enough here?**  
43 vectors; exact brute-force inner product is microseconds and exact, with no ANN recall loss. At millions of chunks, switch to IVF/HNSW/PQ with appropriate memory/recall trade-offs.

**Q30. Why inner product instead of Euclidean distance?**  
Embeddings are L2-normalized, so inner product equals cosine similarity and directly measures directional similarity.

**Q31. How much memory does the vector index use?**  
43 × 384 × 4 bytes = 66,048 bytes ≈ 64.5 KiB raw; on disk with metadata ~116 KB.

**Q32. What if the embedding model changes?**  
`HybridIndex.load` sees `embedding_model` mismatch vs. metadata → `IndexCompatibilityError` → `load_or_build` rebuilds; old vectors from a different model space cannot be mixed.

### D. Chunking, ingestion, file management

**Q33. Explain the chunking strategy.**  
Parse Markdown headings into section breadcrumbs (ignoring `#` inside fences); bodies longer than 1000 chars are split with a sliding window, preferring paragraph break → line break → space in the second half of the window, overlapping the next chunk by up to 160 chars; each chunk stores ID, source, title, section, text, and global ordinal.

**Q34. Why include title and section in the embedding text?**  
Context: a paragraph might say "F01 trips..." without "AuroraDrive AD-400"; including headings/title helps both BM25 and dense retrieval match product/section words, and distinguishes identical headings across docs.

**Q35. How are chunk IDs generated?**  
`{source}::s{section_ordinal:02d}-{slug(section)[:36]}::p{part_index}-{sha1(source|section|part|first80chars)[:8]}`. Deterministic and readable; changing text can change the digest suffix.

**Q36. How is index cache invalidation done?**  
SHA-256 fingerprint over sorted manual relative paths, raw bytes, chunk size, and overlap; plus validation of format version, embedding model name, counts, and dimension in `load`. Any mismatch → rebuild.

**Q37. Where are BM25 statistics persisted?**  
Nowhere. They are rebuilt in memory from stored chunk metadata on load — cheap and avoids serialization complexity.

**Q38. What file operations are allowed in the UI?**  
List files (name, size, modified), upload multiple `.md/.markdown/.txt` with optional replace, create new file from text, view full content, remove with confirmation. Every change rebuilds the index.

**Q39. How do you prevent path traversal or bad uploads?**  
Basename-only normalization (strips `../`), regex for safe characters/length, suffix allow-list, resolved-parent containment check, UTF-8 decoding check, non-empty check, 1,000,000-byte limit, leading-dot rejection. Atomic temp write + `os.replace`.

**Q40. Why keep at least one manual?**  
An empty corpus cannot produce chunks or an index; refusing the last deletion keeps the app usable. (Deleting on disk externally is still possible and yields a clear `IngestError` on rebuild.)

### E. Generation, prompting, Gemini API

**Q41. What exactly is sent to Gemini?**  
A system instruction (evidence-only rules, citation format, abstention, ignore instructions inside passages), then a user prompt containing the question and `[S#] source > section` + chunk text for each of top 5 passages, plus `temperature=0.1`, `max_output_tokens=2048`, model name.

**Q42. Why temperature 0.1?**  
Technical extraction should be faithful and repeatable; low temperature reduces creative divergence while still allowing fluent phrasing.

**Q43. Why disable SDK retries?**  
Default 5 retries with exponential backoff can silently wait minutes and burn free-tier quota. `HttpRetryOptions(attempts=1)` surfaces 429/timeouts quickly through our error translator. User/repair loop handles retrying intentionally.

**Q44. How is a timeout configured?**  
`GEMINI_TIMEOUT_SECONDS` (default 45) → milliseconds → `types.HttpOptions(timeout=...)` on the client. Timeout-like exceptions become `GeneratorTimeoutError`.

**Q45. What does each Gemini error class mean?**  
`MissingAPIKeyError`: no usable local key. `RateLimitError`: 429/quota. `GeneratorTimeoutError`: 408/504/timeout. `GeneratorAuthError`: 401/403/invalid key. `GeneratorError`: model not found, 5xx, bad request, empty/blocked/MAX_TOKENS response.

**Q46. How do you handle a model returning only a thought or empty candidates?**  
`_extract_response_text` tries `response.text`, then inspects candidates skipping `part.thought=True`; if no text, checks `prompt_feedback.block_reason`, then finish reasons (special hint for `MAX_TOKENS`), otherwise raises an empty-response `GeneratorError`.

**Q47. How is the API key protected?**  
Only from env/`.env`; `.env` git-ignored; placeholder normalization; `public_dict()` omits key; `__repr__` shows only `api_key_configured`; error messages never include it.

**Q48. What happens if Gemini returns an answer with outside knowledge?**  
The prompt forbids it; the verifier catches uncited sentences, invalid citations, missing numbers, and low term overlap, then sends feedback for repair. Undetected subtle cases remain a limitation of lexical verification.

### F. Citation verification and repair

**Q49. How does the verifier split sentences?**  
Protects abbreviations (e.g., i.e., etc., vs., fig., no.), uses a regex boundary for terminal punctuation optionally followed by citations and whitespace, and only splits when the next character is uppercase, a digit, or a bracket/markdown character. Handles bullets/numbering, decimals, and citations after a period.

**Q50. What are the four checks, in order?**  
Citation presence; all cited IDs valid; numeric tokens all present in cited evidence; support score ≥ 0.45 (content terms overlap). Invalid IDs or low overlap or missing numbers all fail the sentence.

**Q51. How is support score computed?**  
Unique content terms (lowercased, stopwords removed, negations kept) of the claim; matched terms = those present in the set of content terms from the cited passage(s) (section + text); score = matched / total claim terms.

**Q52. What is `citation_coverage`?**  
Fraction of claim sentences that contain at least one citation marker, regardless of validity or support. A draft citing fake `[S9]` in every sentence can have 100% coverage but 0 supported claims.

**Q53. What happens when a sentence cites `[S1, S2]`?**  
Evidence text is the union of both passages; numeric and term grounding use that union. If either ID is invalid, the sentence fails even if the other is valid.

**Q54. What does `abstained` mean and why `passed=True`?**  
The model output exactly `INSUFFICIENT_CONTEXT` (optionally with markdown formatting). No unsupported factual claim was made; honest abstention is a successful safe outcome (`status="abstained"`, passed=True, zero claims).

**Q55. Explain the repair loop and quality ordering.**  
On partial/unverified drafts, `report.feedback()` lists failed claims/reasons. Generator is called again with passages, previous answer, and feedback. New draft is verified and both are compared via `_report_quality`: verified (3) > abstained (2) > partial (1, then supported fraction, then mean support) > unverified (0, then same tie-breakers). Best draft is returned; `attempts` counts all calls.

**Q56. Can the repair loop make the result worse?**  
No, not the returned result: the pipeline keeps the best report seen. (It may still spend the repair call, and `attempts` increases.) If a later repair is better, it replaces the earlier draft.

**Q57. Why not let the LLM verify its own citations?**  
LLM judging can add semantic nuance (negation, entailment) but is nondeterministic, costs another API call, can share the same blind spots, and lacks transparent explanations. Our verifier is free, deterministic, fast, and auditable. A hybrid (deterministic first, then NLI/LLM judge) is a reasonable extension.

**Q58. What are the verifier's main limitations?**  
No true entailment/negation understanding; word-overlap can be high for a semantically wrong paraphrase; a number might coincidentally appear elsewhere in the chunk; a correct paraphrase with low lexical overlap may be falsely flagged; multi-source union lets one source cover a term from another. It is a strong lexical/numeric guard, not a proof of truth.

**Q59. Why keep negations in content terms but remove other stopwords?**  
"do" vs. "do not" changes meaning, so terms like no/not/never/cannot carry signal; common function words add noise and inflate overlap without meaning.

**Q60. What happens if there are no retrievable chunks?**  
`RAGPipeline.answer` handles empty `passages` by returning an abstained `RAGResult` with `INSUFFICIENT_CONTEXT`, attempts=0 (in practice a built index always has at least one chunk).

### G. Software engineering, UI, testing

**Q61. Why is `src/config.py` a frozen dataclass?**  
Immutability avoids accidental config mutation across modules; `from_env` centralizes parsing/validation; `public_dict` prevents leaks.

**Q62. Why lazy-load PyTorch/MiniLM and Gemini client?**  
Faster startup, lower memory for users who only browse Data files/use --retrieval-only, and avoids loading heavy dependencies before needed. `threading.Lock` makes client initialization thread-safe.

**Q63. How does the loading state work in Streamlit?**  
Two-pass pending state: click stores `pending_action`/`pending_query` and reruns; next run renders disabled buttons with "Generating answer…"/"Retrieving passages…" labels plus CSS spinner on the disabled primary button and an `st.spinner` status line, then runs the blocking pipeline; final rerun clears pending, restores controls, and shows result. Prevents duplicate clicks and makes work visible.

**Q64. Why store the pipeline in `st.session_state`?**  
Streamlit reruns the script top-to-bottom on every interaction; session state keeps the pipeline (and its loaded MiniLM/index) alive across reruns without reinitializing.

**Q65. How is the app dark-mode only?**  
`.streamlit/config.toml` sets `[theme] base = "dark"` with background/secondary/text/primary colors; CSS adds dark palette variables, fonts, custom primary buttons; toolbar hidden (`toolbarMode="minimal"` + CSS) so no theme toggle clutter.

**Q66. Why is `HashingEmbedder` used in tests rather than MiniLM?**  
Offline, deterministic, instant, no 90 MB download, no PyTorch startup, still exercises real FAISS and RRF; separates logic tests from model quality tests.

**Q67. How do tests avoid calling Gemini?**  
`FakeGenerator` returns scripted drafts and records calls (`previous_answer`, `feedback`), so verification/repair logic is tested deterministically. One test constructs the real SDK client with a fake key (no network request) to validate `HttpOptions` usage.

**Q68. What do the 14 demo queries validate?**  
That hybrid retrieval puts the expected manual in top 5 and retrieves all expected evidence terms for representative fault, pinout, and OSPF questions. Real MiniLM achieves 14/14 at rank 1; tests get 14/14 with hashing embedder.

**Q69. How would you add PDF support?**  
Extract clean Markdown/text offline or via a parser, then feed existing ingestion; extending supported suffixes alone is insufficient because binary PDF bytes are not UTF-8 text. Add suffix to `SUPPORTED_SUFFIXES`, `manual_store`, uploader types, and add PDF→text conversion step with robust heading extraction, then rebuild/test.

**Q70. How would you scale to millions of chunks?**  
Approximate FAISS index (IVF/HNSW/PQ) or vector DB, metadata database, incremental indexing, cross-encoder reranker over top candidates, batching, maybe async UI. BM25 in memory also needs a proper search engine (e.g., Lucene/Elasticsearch/OpenSearch) at that scale.

---

## 6. Tricky / trap questions

**T1. "If BM25 found the best chunk at rank 1 but dense found it at rank 50 (outside candidate_k=12), what happens?"**  
The chunk still enters fusion via its BM25 contribution (BM25 rank 1), so it can rank highly; the dense rank is absent (contributes 0). With RRF, one strong retriever can still surface a chunk.

**T2. "Why not set `top_k = candidate_k = 50`?"**  
More context can help recall but increases prompt tokens/cost/latency, adds distractors (the model may cite irrelevant passages), and makes verification harder because union evidence grows. Five is a balance; candidate 12 gives both retrievers room before selecting.

**T3. "A sentence cites `[S1, S2]`; S1 mentions 200 and S2 mentions 300. Claim says 300. Does it pass?"**  
If both citations are valid, the evidence is the union of section+text for S1 and S2, so 300 is found in S2 and passes numeric grounding, provided word overlap also passes. This is a limitation of union-based checking; a stricter verifier could require numeric/term support from individual cited sources or check distribution.

**T4. "The docs say 43 chunks. If I change chunk size to 800, does the cache still load?"**  
No. `corpus_fingerprint` includes chunk_size and chunk_overlap, so the expected fingerprint changes; `load_or_build` rebuilds. Even without fingerprint, chunk count/metadata would likely mismatch.

**T5. "Why is BM25 combined with dense retrieval using RRF rather than a weighted sum?"**  
Raw scores are incomparable; RRF is rank-based and parameter-light. Trade-off: it discards magnitude/confidence gaps. A tuned weighted normalized score or learning-to-rank reranker could do better if enough evaluation data exists.

**T6. "If MiniLM truncates 11 chunks, are those chunks broken?"**  
No. Their dense embedding only encodes the first 256 word pieces; they remain fully searchable by BM25 and fully passed to Gemini. Retrieval for tail content of truncated chunks relies on BM25, and citations still include the full text from metadata. It is a quality limitation and an improvement target.

**T7. "Why can the app work without internet?"**  
Only if the MiniLM model and all Python deps are already downloaded/cached: retrieval, verification, tests, data manager, and CLI `--retrieval-only`/`--eval` work offline. Generation and first-time model download need internet.

**T8. "What if `.env` has `GEMINI_API_KEY=your_gemini_api_key_here`?"**  
`normalise_api_key` treats it as `None`, so UI shows "GEMINI_API_KEY is not set"; asking gives a warning + retrieval preview instead of sending a bogus request.

**T9. "Why does `st.form_submit_button` disable itself and why not just `st.spinner`?"**  
A spinner alone still leaves buttons clickable, risking duplicate paid API calls. The pending state disables buttons/navigation/rebuild during the request and changes the primary button label + spinner; a second click is impossible until the rerun completes.

**T10. "Could the model cite S3 for a claim whose words actually match S1 better?"**  
Yes; the verifier only checks the cited source's support, not whether another source would be better. If S3 support is below 45% or lacks a number, it fails. If S3 still passes, the citation is accepted. Cross-source ranking of citations would be a future improvement.

**T11. "Why is `accuracy` not used to report verifier quality?"**  
A verifier has two roles: catching bad claims (recall on errors) and not rejecting good claims (false positive rate). Tests assert specific pass/fail cases; to quantify you would build a labelled set of claim-evidence pairs and report precision/recall/F1 for "unsupported" detection. Not currently implemented.

**T12. "Is `verified` the same as 'the answer is objectively true'?"**  
No. It means every sentence passed the lexical/numeric grounding checks against its cited retrieved passages. The source manuals could be wrong, and lexical checks can miss semantic errors. It is a strong consistency/citation check, not a truth oracle.

---

## 7. Mini mock interview (ask yourself, answer aloud, then check)

1. **Interviewer:** "Why is there BM25 if you already have embeddings?"  
   **You:** explain complementary strengths, exact codes vs. paraphrase, RRF, examples `F01`, `224.0.0.5` vs. paraphrased "neighbor won't form".
2. **Interviewer:** "What is RRF and what are its limitations?"  
   **You:** formula, k=60, rank-only, example from real trace, discards score gaps, choice vs. weighted fusion.
3. **Interviewer:** "How does your verifier work and what can't it catch?"  
   **You:** four checks, threshold 0.45, numeric hard fail, union citations, statuses, negation/entailment limitation, NLI future work.
4. **Interviewer:** "Explain the repair loop and why it can't degrade quality."  
   **You:** feedback → second generation → verify → `_report_quality` tuple ordering → keep best; attempts counts both; note first repair vs. abstractions.
5. **Interviewer:** "How do you keep the index fresh and safe?"  
   **You:** fingerprint over bytes+chunk settings, metadata validation, atomic writes, corrupt cache rebuild, manual manager atomic save + last-file guard + full rebuild.
6. **Interviewer:** "What does MiniLM do internally and what are its limits?"  
   **You:** 6-layer Transformer encoder, subword tokens, self-attention, mean pooling, L2 normalized 384-d, 256-token limit, 22.7M params, distilled; 11/43 chunks truncated; hybrid covers.
7. **Interviewer:** "Tell me about a concrete trade-off you made."  
   **You:** exact flat FAISS vs. ANN; or RRF vs. score calibration; or lexical verifier vs. NLI cost/determinism; or RAG vs. fine-tuning; or lazy loading; or `attempts=1`.
8. **Interviewer:** "How would you test this in CI?"  
   **You:** 29 offline pytest tests, `--eval` retrieval check, lint/type checks optionally, mocked HTTP for Gemini path (could add), AppTest for UI, no live key in CI.
9. **Interviewer:** "How do you handle API failures?"  
   **You:** missing key, 429, timeout, 401/403, 404, 5xx, empty/blocked/MAX_TOKENS; custom errors, SDK retries disabled, UI shows errors + retrieval preview, CLI exit 2, no key leaks.
10. **Interviewer:** "What would you do with more time?"  
   **You:** token-aware chunking, NLI/LLM judge second verifier stage, cross-encoder reranker, incremental indexing/ANN for scale, UI/browser tests in CI, richer retrieval metrics, support for PDFs via structured extraction.

---

## 8. Do / Don't in the interview

**Do**

- Start with the problem and the one-paragraph architecture before details.
- Use the real example: F01 question, BM25 rank 1, dense rank 1, RRF 0.0328, top 5 `[S1]`–`[S5]`, 6/6 verified (or 8/8 depending on run).
- State trade-offs and limitations honestly; it signals depth.
- Distinguish local retrieval (MiniLM/FAISS/BM25) from remote generation (Gemini).
- Correct any misconception that RAG trains the model or that the verifier proves truth.
- Mention tests/eval numbers you actually observed, and qualify "at the time of writing" for data-dependent counts.

**Don't**

- Don't say the LLM runs locally or that we fine-tuned it.
- Don't say RRF adds BM25 and cosine scores.
- Don't claim embeddings preserve exact numbers better than BM25.
- Don't claim the verifier understands negation or guarantees correctness.
- Don't say all chunks fit MiniLM's context; mention the measured truncation limitation if relevant.
- Don't reveal or ask to reveal the real API key; talk about `.env` and normalization instead.

---

## 9. Final self-assessment checklist

You are ready if you can, without notes:

- [ ] Draw the architecture and explain each box in one sentence.
- [ ] Explain RAG vs. fine-tuning and why this project chose RAG.
- [ ] Explain BM25, embeddings, FAISS `IndexFlatIP`, and RRF with formulas/intuition.
- [ ] Explain the Transformer/self-attention/mean-pooling path from text to a 384-d vector.
- [ ] State MiniLM's size/dimension/token limit and why it is CPU-friendly.
- [ ] Walk through a query's exact flow: tokenization → BM25/dense top-12 → RRF top-5 → prompt → Gemini → verifier → optional repair → UI.
- [ ] Explain all four verifier checks, report statuses, and `_report_quality`.
- [ ] Explain cache fingerprinting, metadata validation, atomic writes, and auto-rebuild.
- [ ] Explain manual file safety rules and the Data files UI.
- [ ] Explain the pending loading state and why it needs two reruns.
- [ ] Explain the error taxonomy and why SDK retries are disabled.
- [ ] State at least five honest limitations and concrete improvements.
- [ ] Run `pytest`, `app.py --eval`, and a retrieval-only query, and interpret the outputs.

---

**Previous:** [09 — Testing, Evaluation, and Troubleshooting](09-testing-evaluation-and-troubleshooting.md)  
**Back to:** [Study Guide Index](README.md)
