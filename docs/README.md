# Study Guide: Hybrid RAG with Citation Verification

This folder is a complete, from-zero course on the codebase in this repository. It is written for a student who has **no prior knowledge** of RAG, neural networks, embeddings, or this project, and who will be asked about any part of it in a technical interview.

Read the files in the order below. Each file assumes only the files before it.

## Reading order

| # | File | Focus | Read this when you want to… |
| --- | --- | --- | --- |
| 01 | [01-problem-and-big-picture.md](01-problem-and-big-picture.md) | Raw concepts and why each exists | Understand RAG, retrieval, citations, verification, and the whole pipeline without reading code |
| 02 | [02-neural-networks-and-embeddings.md](02-neural-networks-and-embeddings.md) | Neural networks from zero → embeddings → MiniLM → vector search | Understand what a neural network, transformer, embedding, cosine similarity, and FAISS actually are |
| 03 | [03-tools-and-citations.md](03-tools-and-citations.md) | The tools, libraries, papers, and official documentation | Know which tool implements which concept, why it was chosen, and where to cite it |
| 04 | [04-repository-map.md](04-repository-map.md) | Folder-by-folder and file-by-file map | Find anything in the repository and see how modules depend on each other |
| 05 | [05-code-walkthrough-foundations.md](05-code-walkthrough-foundations.md) | Complete walkthrough of the local data layer | Understand `config.py`, `text_utils.py`, `ingest.py`, `manual_store.py`, `hybrid_index.py` |
| 06 | [06-code-walkthrough-generation-and-pipeline.md](06-code-walkthrough-generation-and-pipeline.md) | Complete walkthrough of generation, verification, orchestration | Understand `generator.py`, `verifier.py`, `pipeline.py` |
| 07 | [07-code-walkthrough-app-and-tests.md](07-code-walkthrough-app-and-tests.md) | UI, CLI, tests, data, and infrastructure | Understand `app.py`, the 29 tests, the manuals, evaluation data, and configuration files |
| 08 | [08-one-question-end-to-end.md](08-one-question-end-to-end.md) | A real query traced through every stage | See the whole system working with real numbers, ranks, scores, prompts, and verifier results |
| 09 | [09-testing-evaluation-and-troubleshooting.md](09-testing-evaluation-and-troubleshooting.md) | How to run, test, evaluate, debug, and extend | Operate the project and answer practical questions |
| 10 | [10-interview-preparation.md](10-interview-preparation.md) | Glossary, rapid Q&A, mock interview, numbers to remember | Revise quickly before an interview |

## The project in 60 seconds

A user asks a question about local technical manuals. The app **retrieves** the five most relevant passages using two complementary search methods (BM25 keyword search and neural-network embedding search), **fuses** the rankings, and sends only those passages to Google Gemini. Gemini must answer using only the passages and must attach a `[S#]` citation to every factual sentence. A **local deterministic verifier** then checks every sentence: does it have a valid citation, do all of its numbers appear in the cited passage, and are enough of its words grounded there? If not, Gemini receives specific feedback and gets one chance to repair its answer. Finally, the UI shows the answer, the claim-by-claim verification, and the sources.

```text
data/manuals/*.md
      │  ingest.py: heading-aware chunks
      ▼
43 chunks ──► BM25 keyword index ─┐
      │                            ├─► RRF fusion ─► top 5 passages as [S1]…[S5]
      └──► MiniLM embeddings ─► FAISS ┘                         │
                                                                ▼
                                             Gemini 3.5 Flash Lite (google-genai)
                                                                │
                                                                ▼
                                            verifier.py: per-sentence citation check
                                               │ pass                 │ fail
                                               ▼                      ▼
                                          final result      feedback → repair → re-check
                                                                  │
                                                                  ▼
                                                     keep the better of the two drafts
```

## Recommended reading paths

- **Interview tomorrow:** 01 → 08 → 10, then skim 04 and the "Interview points" boxes in 05–07.
- **Full understanding:** read 01–10 in order. Each file ends with "Check your understanding" questions; answer them before moving on.
- **Code reviewer / engineer:** 04 → 05 → 06 → 07 → 08 → 09.
- **Machine-learning theory focus:** 01 → 02 → 03 → 06 (verifier) → 10.

## Conventions used in these docs

- `code font` names files, functions, variables, or literal values from the repository.
- "At the time of writing" numbers refer to the bundled repository: 3 manuals, 43 chunks, 14 demo queries, 29 tests, embedding dimension 384, default model `gemini-3.5-flash-lite`.
- Official documentation and papers are linked in [03-tools-and-citations.md](03-tools-and-citations.md) and repeated as "Further reading" in relevant files.
- Worked numbers come from actually running the code in this repository, not from invented examples. Where a number is illustrative, the text says so.
- The bundled manuals are **synthetic**. AuroraDrive and NimbusOS are fictional; the ESP32 pinout follows the public 38-pin ESP32-DevKitC V4 layout. Do not use them for real electrical or network work.

## The one-paragraph answer you should be able to give

> "This is a hybrid RAG system with a verification loop. Documents are split into heading-aware chunks. Each chunk is indexed twice: lexically with BM25, which is strong on exact fault codes, pin names, and numbers, and semantically with a local `all-MiniLM-L6-v2` sentence-transformer that turns each chunk into a 384-dimensional normalized vector stored in a FAISS inner-product index. A query gets a ranking from each retriever, and the two rankings are combined with Reciprocal Rank Fusion. The top five passages are labelled `[S1]`–`[S5]` and sent to Gemini with strict rules: answer only from the evidence, cite every factual sentence, abstain if the evidence is insufficient. A deterministic verifier checks every sentence for citation presence, citation validity, exact numeric grounding, and at least 45% content-term overlap with the cited passage. Failed drafts get one repair attempt; the pipeline keeps whichever draft has the better verification report. The UI is Streamlit with a dark-only theme and includes a manual-file manager that rebuilds the index after uploads, edits, or removals."
