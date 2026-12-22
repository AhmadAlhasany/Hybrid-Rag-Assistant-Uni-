# 08 — One Question, End to End (Real Trace)

**Reading time:** ~20 minutes  
**Prerequisites:** [05](05-code-walkthrough-foundations.md), [06](06-code-walkthrough-generation-and-pipeline.md), [07](07-code-walkthrough-app-and-tests.md)  
**Goal:** watch every stage of the pipeline on one real question, with real ranks, scores, tokens, and verification results from this repository.

The numbers below come from running the project with the cached real MiniLM index. Exact scores and generated wording can change slightly if manuals, settings, or the model change; the *shape* of the trace stays the same.

---

## The question

```text
What causes F01 overcurrent on an AuroraDrive AD-400 and how do I diagnose it?
```

This question targets `inverter_fault_guide.md`. It mixes general words ("causes", "diagnose"), an exact fault code (`F01`), a product name (`AuroraDrive AD-400`), and a technical concept (`overcurrent`). That makes it a good demo of hybrid retrieval.

---

## Stage 1 — UI receives the question and enters the pending state

1. The user types the question and clicks **Get verified answer**.
2. Because the click happened inside `st.form("ask_form")`, Streamlit reruns `app.py`.
3. `ask_clicked` is True. The code pops any old result/preview/notice, stores:

```python
st.session_state["pending_action"] = "answer"
st.session_state["pending_query"] = "What causes F01 overcurrent ..."
```

   and calls `st.rerun()`.
4. On the next run, the form is rendered in loading mode:
   - Ask button: disabled primary button labelled **"Generating answer…"** with a CSS spinner.
   - Retrieve button: disabled secondary button labelled "Retrieve passages only".
   - Radio, demo picker, sidebar rebuild button: disabled.
   - The question textarea remains visible with the user's text.
5. After the form, the pending block runs `pipeline.answer(query)` inside:

```python
with st.spinner("Retrieving evidence, generating an answer, and verifying citations…"):
    answer_payload = pipeline.answer(query).to_dict()
```

6. When done, pending keys are popped and `st.rerun()` shows the normal form plus the result tabs.

The browser therefore displays a real loading state *before* the blocking HTTP call starts.

---

## Stage 2 — Query tokenization

`src/text_utils.py` applies:

```python
_TOKEN_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?", re.IGNORECASE)
```

Full tokenization:

```text
what, causes, f, 01, overcurrent, on, an, auroradrive, ad, 400, and, how, do, i, diagnose, it
```

After stopword filtering for BM25 (`search_tokens`):

```text
causes, f, 01, overcurrent, auroradrive, ad, 400, diagnose
```

Notice:

- `F01` becomes two tokens (`f`, `01`), so both exact spelling and spaced variants match.
- `AuroraDrive` → `auroradrive`; `AD-400` → `ad`, `400`.
- Words like `what`, `on`, `and`, `how`, `do`, `i`, `it` are removed as stopwords.
- "diagnose" stays; "it" is removed.

---

## Stage 3 — BM25 lexical ranking

The BM25 index was built over all 43 chunk `embedding_text` strings. For this query, the top relevant results include:

| BM25 rank | BM25 score | Source and section |
| ---: | ---: | --- |
| 1 | 15.4679 | `inverter_fault_guide.md` > Fault code reference > **F01 — Output overcurrent** |
| 2 | 6.8380 | `inverter_fault_guide.md` > Keypad, fault log, and reset behavior |
| 4 | 6.5056 | `inverter_fault_guide.md` > Fault code reference > F03 — DC bus undervoltage |
| 5 | 6.2367 | `inverter_fault_guide.md` > Diagnostic workflow |
| 8 | 5.8395 | `inverter_fault_guide.md` > Fault code reference > F05 — Drive overtemperature |

Why is F01 far ahead? It contains the rare tokens `f`, `01`, `overcurrent`, `auroradrive`, `ad`, `400`, and exact causes/diagnosis wording. BM25's IDF rewards rare terms and term-frequency saturation prevents repeated common words from dominating.

The retrieval candidate list is limited to the top `candidate_k = 12` positive BM25 scores.

---

## Stage 4 — Dense ranking with MiniLM + FAISS

The same query string is encoded by `all-MiniLM-L6-v2` into a normalized 384-d vector. FAISS computes inner products against the 43 normalized chunk vectors. Top dense results:

| Dense rank | Cosine similarity | Source and section |
| ---: | ---: | --- |
| 1 | 0.7175 | `inverter_fault_guide.md` > Fault code reference > **F01 — Output overcurrent** |
| 2 | 0.6663 | `inverter_fault_guide.md` > Fault code reference > F03 — DC bus undervoltage |
| 3 | 0.6621 | `inverter_fault_guide.md` > Fault code reference > F05 — Drive overtemperature |
| 4 | 0.6503 | `inverter_fault_guide.md` > Diagnostic workflow |
| 8 | 0.6084 | `inverter_fault_guide.md` > Keypad, fault log, and reset behavior |

Notice the dense ranking is *different* from BM25: F03 and F05 rank highly because they are semantically related fault-code sections, while the diagnostic workflow is also close. Both retrievers agree that F01 is #1, which is a strong signal.

---

## Stage 5 — Reciprocal Rank Fusion

For `rrf_k = 60`:

$$\text{RRF}(c)=\frac{1}{60+\text{rank}_{\text{BM25}}(c)}+\frac{1}{60+\text{rank}_{\text{dense}}(c)}$$

(0 for a retriever that did not return the chunk.)

| Final rank | Citation | Section | BM25 rank | Dense rank | RRF calculation | RRF score |
| ---: | --- | --- | ---: | ---: | --- | ---: |
| 1 | `[S1]` | Fault code reference > F01 — Output overcurrent | 1 | 1 | 1/61 + 1/61 | **0.0327869** |
| 2 | `[S2]` | Fault code reference > F03 — DC bus undervoltage | 4 | 2 | 1/64 + 1/62 | **0.0317540** |
| 3 | `[S3]` | Diagnostic workflow | 5 | 4 | 1/65 + 1/64 | **0.0310096** |
| 4 | `[S4]` | Keypad, fault log, and reset behavior | 2 | 8 | 1/62 + 1/68 | **0.0308349** |
| 5 | `[S5]` | Fault code reference > F05 — Drive overtemperature | 8 | 3 | 1/68 + 1/63 | **0.0305789** |

Observations:

- F01 is the clear winner: top of both lists.
- F03 is second because it is #2 dense and #4 lexical, even though its raw BM25 score (6.51) is lower than S4's (6.84). RRF uses ranks, not score magnitudes.
- Diagnostic workflow enters the top 5 because it is moderately ranked by both.
- Only the top `top_k = 5` are kept as `[S1]`–`[S5]`.

---

## Stage 6 — Building passages and the prompt

`RAGPipeline._passages` wraps each result as `SourcePassage(citation_id=f"S{rank}", ...)`. Example for `[S1]`:

```text
citation_id = "S1"
chunk_id    = "inverter_fault_guide.md::s04-fault-code-reference-f01-output-over::p1-7fab8f39"
source      = "inverter_fault_guide.md"
section     = "Fault code reference > F01 — Output overcurrent"
text        = "F01 trips when ... the drive must be replaced."
```

`build_user_prompt` formats the prompt roughly like this (abridged):

```text
Question:
What causes F01 overcurrent on an AuroraDrive AD-400 and how do I diagnose it?

Evidence passages:
[S1] inverter_fault_guide.md > Fault code reference > F01 — Output overcurrent
F01 trips when the instantaneous output current exceeds 200% of the drive rated
current for 2 ms, or when the current remains above 150% for 10 seconds. Typical
causes are ... Diagnose with the motor cable disconnected: megger each motor
phase to ground at 500 V DC; ... If F01 reappears at zero speed immediately after
power-up with no motor connected, the IGBT module has failed ...

[S2] inverter_fault_guide.md > Fault code reference > F03 — DC bus undervoltage
...

[S3] inverter_fault_guide.md > Diagnostic workflow
...

[S4] inverter_fault_guide.md > Keypad, fault log, and reset behavior
...

[S5] inverter_fault_guide.md > Fault code reference > F05 — Drive overtemperature
...

Write the grounded answer now.
```

The `system_instruction` (not repeated in the user message) contains the citation rules from `generator.py`.

---

## Stage 7 — Gemini generation

`GeminiGenerator.generate` calls:

```python
client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=user_prompt,
    config=types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.1,
        max_output_tokens=2048,
    ),
)
```

with HTTP timeout 45 seconds and SDK retries disabled.

A representative **verified** response from a live run (wording varies between runs):

```text
* F01 trips when the instantaneous output current exceeds 200% of the drive rated current for 2 ms, or when the current remains above 150% for 10 seconds [S1].
* Typical causes for F01 include a phase-to-phase short in the motor cable, a shorted motor winding, an acceleration ramp shorter than the load can follow, incorrect motor nameplate data, or a failed IGBT power module [S1].
* To diagnose F01, first isolate power and wait at least five minutes for the DC bus to discharge below 50 V DC [S3].
* Inspect output terminals U/T1, V/T2, and W/T3 for loose strands or carbon tracking [S1], as well as discoloration, loose lugs, and moisture [S3].
* Disconnect the motor cable and megger each motor phase to ground at 500 V DC, noting that a reading below 1 MΩ indicates moisture or insulation damage [S1].
* If F01 reappears at zero speed immediately after power-up with no motor connected, the IGBT module has failed and the drive must be replaced [S1].
```

Notice the model uses:

- `[S1]` for F01 facts and diagnosis detail;
- `[S3]` for the general diagnostic workflow (isolation, waiting, checking terminals);
- `[S1], [S3]` together for a sentence mixing facts from both.

A single live run had timings of roughly 4.2 s retrieval (including first query model load) and 5.2 s generation; subsequent queries are usually faster because MiniLM is already loaded. The API call latency varies.

---

## Stage 8 — Deterministic citation verification

The verifier splits the bullets and sentences, strips citation markers for claim analysis, and checks each sentence.

### Claim 1, step by step

```text
Sentence:
"F01 trips when the instantaneous output current exceeds 200% of the drive rated
current for 2 ms, or when the current remains above 150% for 10 seconds [S1]."
```

1. Citation found: `S1`; valid because `[S1]` exists.
2. Claim without citation: same text minus `[S1]`.
3. Content terms (16 unique, stopwords removed):
   `f, 01, trips, instantaneous, output, current, exceeds, 200, drive, rated, 2, ms, remains, 150, 10, seconds`
4. Numeric tokens: `{01, 200, 2, 150, 10}`.
5. Evidence text = `section + "\n" + text` of `[S1]`.
6. All 16 terms and all 5 numeric tokens are present in the evidence.
7. `support_score = 16/16 = 1.00`; `numeric_supported = True`; `supported = True`.
8. Reason: `"Grounded in [S1]: 16/16 claim terms and all numbers found."`

### Whole-answer verification report (from the live run)

| Claim | Support | Citations | Result |
| ---: | ---: | --- | --- |
| 1 | 100% | `[S1]` | PASS — F01 threshold facts |
| 2 | 96% | `[S1]` | PASS — causes list |
| 3 | 87% | `[S3]` | PASS — isolation/wait steps |
| 4 | 94% | `[S1]`, `[S3]` | PASS — terminal inspection; checked against union of S1 and S3 |
| 5 | 88% | `[S1]` | PASS — megger test |
| 6 | 100% | `[S1]` | PASS — failed IGBT condition |

Result: `status = "verified"`, `passed = True`, `total_claims = 6`, `supported_claims = 6`, `citation_coverage = 1.0`, `attempts = 1`. No repair pass was needed. The generated wording and exact percentages differ across runs, but a typical good run looks like this.

### What a failure would look like

Suppose the model wrote:

```text
"F01 trips when output current exceeds 300% of rated current for 2 ms [S1]."
```

- `claim = "F01 trips when output current exceeds 300% of rated current for 2 ms"`
- Terms: `f, 01, trips, output, current, exceeds, 300, rated, 2, ms` (10 terms; "when", "of", "for" are stopwords)
- Evidence `[S1]` has `200`, not `300`.
- Matched: 9/10 → `support_score = 0.90` (well above 0.45), **but** `missing_numbers = ("300",)`.
- `numeric_supported = False`, so the sentence fails with reason:
  `"Number(s) 300 do not appear in the cited passage [S1]."`

Or suppose the model omitted `[S1]` entirely:

```text
"It is always caused by loose wiring."
```

No citation marker → fail with reason `"No citation marker such as [S1] was found in this sentence."`

### What repair feedback would look like

If the draft had two failures, `report.feedback()` returns something like:

```text
- Claim 3: 'F01 trips when output current exceeds 300% of rated current for 2 ms' -> Number(s) 300 do not appear in the cited passage [S1].
- Claim 5: 'It is always caused by loose wiring.' -> No citation marker such as [S1] was found in this sentence.
Every factual sentence needs at least one valid [S#] citation taken from the evidence,
and all numbers and technical names must match the cited passage. If the evidence is
insufficient, reply exactly INSUFFICIENT_CONTEXT.
```

`pipeline.py` sends this back to Gemini with the evidence and previous draft. It verifies the new draft, compares quality using `_report_quality`, and keeps the better one.

---

## Stage 9 — Result object and UI rendering

`RAGResult.to_dict()` yields (abridged):

```json
{
  "query": "What causes F01 overcurrent ...",
  "answer": "* F01 trips ... [S1]\n...",
  "model": "gemini-3.5-flash-lite",
  "attempts": 1,
  "sources": [
    {
      "citation_id": "S1",
      "rank": 1,
      "source": "inverter_fault_guide.md",
      "section": "Fault code reference > F01 — Output overcurrent",
      "chunk_id": "inverter_fault_guide.md::s04-fault-code-reference-f01-output-over::p1-7fab8f39",
      "text": "F01 trips when ...",
      "fused_score": 0.032787,
      "lexical_rank": 1,
      "dense_rank": 1,
      "lexical_score": 15.4679,
      "dense_score": 0.7175
    }
  ],
  "verification": {
    "status": "verified",
    "passed": true,
    "total_claims": 6,
    "supported_claims": 6,
    "citation_coverage": 1.0,
    "threshold": 0.45,
    "claims": [ ... ],
    "issues": []
  },
  "timings": {
    "retrieval_seconds": 4.16,
    "generation_seconds": 5.22,
    "total_seconds": 9.4
  }
}
```

The UI renders:

- **Answer tab:** green "Verified: every claim is grounded in the sources it cites." + bullet answer + metadata line.
- **Claim checks (6) tab:** six blocks with ✅, support percentages, quoted sentence, citations, and reason.
- **Sources (5) tab:** five expanders `[S1]`…`[S5]`; S1 open by default, showing rank/RRF/BM25/dense and chunk text.
- Sidebar config counts remain 43 chunks / 3 manuals / 384-d model (if a manual changed, counts would update after rebuild).

The CLI (`python app.py "..."`) prints the same information as plain text; `--json` outputs the dictionary above.

---

## Stage 10 — What if there is no API key?

1. Pipeline construction catches `MissingAPIKeyError` and stores `_generator = None`; retrieval still works.
2. Clicking **Get verified answer** enters pending state, calls `pipeline.answer`, which retrieves and then `_require_generator()` raises `MissingAPIKeyError`.
3. The UI catches it as a warning-level notice ("GEMINI_API_KEY is not configured..."), still calls `pipeline.retrieve(query)` and stores the preview, then reruns.
4. User sees the warning plus ranked `[S1]`–`[S5]` passages (same retrieval as above) without any generated answer.

---

## Stage 11 — What if the user adds a manual before asking?

1. In the **Data files** view, the user uploads or creates `solar_charger.md`.
2. `save_manual_file` validates and atomically writes it under `data/manuals/`.
3. `pipeline.rebuild_index()` runs `HybridIndex.build`:
   - `load_chunks` now finds 4 manuals → 44 chunks.
   - MiniLM encodes the new chunks.
   - FAISS matrix grows from 43×384 to 44×384.
   - BM25 corpus grows.
   - `metadata.json` stores the new fingerprint, count, and chunks; `index.faiss` is replaced atomically.
4. UI `data_flash` reports "Added solar_charger.md. Index rebuilt: 44 chunks from 4 manuals."
5. The next question can retrieve from the new manual, and `[S#]` source expanders show `solar_charger.md`.

---

## Quick trace table (memorize this)

| Stage | Module | Key operation | Result for F01 question |
| --- | --- | --- | --- |
| Ingest/build (cached) | `ingest.py`, `hybrid_index.py` | parse → chunks → BM25 + MiniLM → FAISS | 43 chunks, 3 manuals, 384-d |
| Tokenize | `text_utils.py` | regex + stopwords | 8 search tokens: causes, f, 01, overcurrent, auroradrive, ad, 400, diagnose |
| BM25 | `HybridIndex.search` | BM25Okapi scores | F01 rank 1 (15.47) |
| Dense | `SentenceTransformerEmbedder` + FAISS | cosine on normalized 384-d | F01 rank 1 (0.7175) |
| Fusion | RRF in `HybridIndex.search` | `1/(60+rank_lex) + 1/(60+rank_dense)` | F01 0.0328, then F03, workflow, keypad, F05 |
| Prompt | `generator.py` | evidence-only rules + `[S1]`…`[S5]` | citation-first prompt |
| Generate | Gemini 3.5 Flash Lite | remote API | 6 cited bullet sentences |
| Verify | `verifier.py` | presence, validity, numbers, ≥45% terms | 6/6 verified, coverage 100%, attempts 1 |
| Render | `app.py` | tabs + expanders | Answer / Claim checks / Sources |

---

**Previous:** [07 — Code Walkthrough: App and Tests](07-code-walkthrough-app-and-tests.md)  
**Next:** [09 — Testing, Evaluation, and Troubleshooting](09-testing-evaluation-and-troubleshooting.md)
