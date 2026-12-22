# 02 — Neural Networks and Embeddings from Zero

**Reading time:** ~30–35 minutes  
**Prerequisites:** [01 — The Problem and the Big Picture](01-problem-and-big-picture.md)  
**Goal:** understand what neural networks are, how a Transformer turns text into embeddings, what `all-MiniLM-L6-v2` is doing inside this project, and how FAISS searches its output.

> You do **not** need calculus or linear algebra to follow the first half. Formulas appear only where they make the intuition precise.

---

## 1. What is a neural network?

A **neural network** is a mathematical function with many adjustable numbers. You give it an input (numbers), it performs a chain of simple calculations, and it returns an output (more numbers).

The name comes from a loose analogy to brain neurons, but the useful mental model is:

```text
input numbers → [weighted sums + nonlinearity] → [weighted sums + nonlinearity] → output numbers
```

### 1.1 One neuron

A single **neuron** (also called a unit) does three things:

1. Multiply each input by a weight.
2. Add the results together, plus a bias.
3. Apply a nonlinear **activation function**.

Toy example predicting whether a student passes:

```text
inputs:  x1 = hours studied, x2 = hours slept
weights: w1 = 0.8, w2 = 0.2, bias b = -3.0

z = w1*x1 + w2*x2 + b

If the student studied 4 hours and slept 7 hours:
z = 0.8*4 + 0.2*7 - 3.0 = 3.2 + 1.4 - 3.0 = 1.6
```

The **activation function** decides what output to send onward. Common choices:

- **ReLU:** $\max(0, z)$ — negative values become 0.
- **GELU / SiLU / tanh:** smooth variants used in modern Transformers.
- **Softmax:** turns a list of numbers into probabilities that sum to 1.

Why nonlinearity? Without it, stacking many linear layers is still just one linear function. Nonlinearity lets the network learn curved, complex boundaries.

### 1.2 Layers and networks

- **Input layer:** raw numbers (for text: token embeddings; see below).
- **Hidden layers:** intermediate representations. Each layer builds combinations of the previous layer's features.
- **Output layer:** final numbers — class probabilities, a predicted next token, or an embedding vector.

```text
x → Linear → GELU → Linear → GELU → Linear → output
      layer 1           layer 2       layer 3
```

Each **Linear** layer is a matrix multiplication plus a bias vector: $y = Wx + b$. The matrices $W$ and vectors $b$ are the **parameters** (weights) learned during training.

Typical sizes are enormous by human standards: MiniLM has about **22.7 million** parameters; Gemini models have billions. Those numbers are the "knowledge" the network learned.

---

## 2. How do neural networks learn?

Training has four ideas:

1. **Forward pass:** feed inputs through the network and get predictions.
2. **Loss function:** measure how wrong the predictions are. Example: mean squared error or cross-entropy.
3. **Gradient descent:** compute how the loss changes if each weight is nudged slightly. Move each weight in the direction that lowers the loss.
4. **Backpropagation:** an efficient algorithm (the chain rule from calculus) to compute those gradients for every layer, starting from the output and moving backwards.

```text
repeat many times:
    predict  →  measure error  →  compute gradients  →  nudge weights
```

Important terms:

- **Epoch:** one pass over the training data (or a portion of it).
- **Batch:** a small group of examples processed together.
- **Learning rate:** step size for weight updates.
- **Overfitting:** memorizing training data without generalizing to new data.
- **Inference:** using a trained network without updating weights. **All use of neural networks in this project is inference.** We never train or fine-tune a model here.

### 2.1 Pre-training vs. fine-tuning vs. prompting

| Approach | What changes? | Used in this project? |
| --- | --- | --- |
| Pre-training | All weights, on huge text corpora | No (already done by model publishers) |
| Fine-tuning | Weights adjusted on task data | No |
| Prompting / RAG | Nothing in the model changes; instructions and evidence are put in the prompt | Yes, for Gemini |
| Using a pretrained embedding model | Nothing changes; we run inference to get vectors | Yes, for MiniLM |

This distinction is a common interview question: **RAG changes the input, not the model weights.**

---

## 3. How neural networks read text

Neural networks only compute with numbers. Text must be converted to numbers in a way that preserves meaning.

### 3.1 Tokenization

Modern language models split text into **subword tokens**. A token is not always a whole word:

```text
"unbelievable" → ["un", "believ", "able"]   (illustrative; exact split depends on the tokenizer)
"GPIO34"       → ["GP", "IO", "34"]          (likely split)
```

Why subwords?

- Keeps the vocabulary finite (typically 30,000–250,000 tokens) instead of every possible word.
- Handles rare words and typos by breaking them into known pieces.
- Makes the model efficient: each token gets an integer ID.

Each tokenizer has a **maximum sequence length**. MiniLM's is **256 tokens**: longer input is truncated (the extra tokens are not seen by the model). LLM context windows are much larger, but still finite.

### 3.2 Token embeddings

Each token ID indexes into a lookup table (an embedding matrix). Row `id` is a vector of learned numbers, e.g., 384 numbers for MiniLM, 768 for BERT-base, thousands for large LLMs.

```text
vocabulary size × embedding dimension
     30,522      ×        384        ≈ 11.7 million numbers in this one table alone
```

These token vectors are *learned*, not hand-coded. Similar tokens end up with similar vectors because they appear in similar contexts during training.

### 3.3 Static vs. contextual representations

A static embedding (like classic Word2Vec) gives one vector per word. That fails for polysemy:

- "Open the **bank** account."
- "Sit on the river **bank**."

A Transformer instead produces **contextual** vectors: the vector for "bank" depends on the surrounding words. This is why Transformers are called contextual language models.

---

## 4. The Transformer and self-attention

Almost all modern language models, including MiniLM and Gemini, are based on the **Transformer** architecture introduced in Vaswani et al., "Attention Is All You Need" (2017), [arXiv:1706.03762](https://arxiv.org/abs/1706.03762).

A Transformer layer has two main parts:

1. **Self-attention:** each token looks at other tokens and gathers relevant information from them.
2. **Feed-forward network:** a small per-token neural network (Linear → activation → Linear) that transforms each token's vector.

Plus **residual connections** (add the input back to the output, helping training), **layer normalization** (keeps numbers stable), and **positional encodings** (tell the model word order, since attention itself is order-agnostic).

### 4.1 Self-attention intuition

Consider: "The animal did not cross the street because **it** was too tired."

What does "it" refer to? A human resolves this from context. Self-attention lets the token "it" compute attention scores to every other token and blend their information. If "animal" gets a high score, "it"'s new vector contains information about "animal".

Mechanically, each token vector is projected into three roles:

- **Query (Q):** "what am I looking for?"
- **Key (K):** "what do I contain?"
- **Value (V):** "what information do I pass on?"

Scores between token $i$'s query and token $j$'s key decide how much of token $j$'s value flows into token $i$:

$$\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

- $QK^\top$ measures query–key similarity.
- Dividing by $\sqrt{d_k}$ keeps scores numerically stable.
- `softmax` turns each row into weights that sum to 1.
- Multiplying by $V$ produces a weighted average of value vectors.

**Multi-head attention** repeats this with several independent Query/Key/Value projections in parallel, so different "heads" can learn different relationships (grammar, coreference, nearby words, etc.). Their outputs are concatenated and projected.

### 4.2 Encoder vs. decoder

- **Encoder-only** models (BERT, MiniLM): every token attends to every other token; output is a contextual vector for each token. Best for understanding tasks: classification, embeddings, retrieval.
- **Decoder-only** models (GPT-style, Gemini): each token attends only to earlier tokens; trained to predict the next token. Best for generation.
- **Encoder–decoder** models (T5, original Transformer): encode an input, then decode an output sequence; used for translation/summarization.

This project uses:

- An **encoder** (`all-MiniLM-L6-v2`, derived from BERT/MiniLM) locally, to create embeddings.
- A **decoder** (Gemini) remotely, to generate text.

There is no backpropagation or weight update in either use here.

---

## 5. From token vectors to sentence embeddings

A Transformer encoder returns one vector per token. Retrieval needs **one vector for a whole chunk of text**. How do we collapse a sequence of vectors into one?

### 5.1 Mean pooling and normalization

`sentence-transformers` models are trained with a **pooling** step. For `all-MiniLM-L6-v2`, the default is **mean pooling** over token vectors, followed by normalization:

1. Run all tokens through MiniLM → vectors $h_1, h_2, \dots, h_n$.
2. Average them: $v = \frac{1}{n}\sum_i h_i$. (Padding and special tokens are handled according to the pooling configuration.)
3. **L2-normalize:** $v \leftarrow v / \|v\|_2$, so $\|v\|_2 = 1$.

Because the vectors are normalized, the dot product equals cosine similarity:

$$v_1 \cdot v_2 = \cos(v_1, v_2) \in [-1, 1].$$

A score of 1 means identical direction; 0 means unrelated/orthogonal; negative means opposite.

### 5.2 Bi-encoder architecture (Sentence-BERT)

A **bi-encoder** encodes each text independently into a vector:

```text
chunk A  →  MiniLM encoder  →  vector A ─┐
                                        ├─► dot product → similarity
query    →  MiniLM encoder  →  vector Q ─┘
```

The chunks can be encoded **once** in advance and stored. At query time only the short query is encoded, and then a fast vector lookup finds the nearest chunks.

This is the design of Sentence-BERT (Reimers & Gurevych, 2019, [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)). It is much faster for search than a **cross-encoder**, which feeds the query and each candidate passage together through the model and cannot precompute passage vectors.

### 5.3 Why normalized vectors + inner product?

- Normalization removes the effect of text length or vector magnitude; only direction (meaning) matters.
- Inner product on normalized vectors is cosine similarity.
- FAISS's `IndexFlatIP` directly computes inner products, so it gives cosine similarity with no extra math.
- Multiplying a 384-d vector by 1 is trivial; keeping them normalized simplifies everything.

---

## 6. `all-MiniLM-L6-v2` in detail

Model card: <https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2>

The name breaks down as:

- **all** — trained on a large collection of datasets (roughly 1 billion sentence pairs) for general-purpose sentence similarity.
- **MiniLM** — a distilled mini Transformer (Wang et al., 2020, [arXiv:2002.10957](https://arxiv.org/abs/2002.10957)).
- **L6** — 6 Transformer layers.
- **v2** — second version of this model configuration.

Key facts:

| Property | Value |
| --- | --- |
| Architecture | 6-layer Transformer encoder (MiniLM) with mean pooling |
| Parameters | ≈ 22.7 million |
| Output dimension | 384 floats per text |
| Max input length | 256 word pieces (longer input is truncated) |
| Disk size | ≈ 90 MB |
| Device in this project | CPU only (`device="cpu"`) |
| Output in this project | L2-normalized 384-d vectors |

### 6.1 What is knowledge distillation?

A large "teacher" model (or ensemble) is expensive. **Distillation** trains a smaller "student" to imitate the teacher's outputs or internal relationships. MiniLM's paper focuses on distilling **self-attention relations** from a large teacher, producing a compact model that keeps much of the teacher's language understanding.

Why is this relevant here? Because retrieval runs on a normal CPU in the app; a 22.7M-parameter MiniLM embeds our 43 chunks in seconds and fits in memory, while still giving useful semantic similarity.

### 6.2 What MiniLM sees in this project

For each chunk, `hybrid_index.py` encodes `Chunk.embedding_text`:

```text
<document title>\n<section breadcrumb>\n<chunk text>
```

So the embedding includes the document title and section heading, not just body text. This helps queries mention the product (`AuroraDrive AD-400`, `ESP32-DevKitC V4`, `NimbusOS`) or section topic.

**Important limitation measured in this repository:** at the time of writing, 11 of 43 chunk embedding texts exceed 256 tokens (max observed: 452; mostly table-heavy sections). `sentence-transformers` will truncate those inputs to 256 tokens for the dense embedding. The full chunk is still stored, returned to BM25, and sent to Gemini. This is a classic real-world issue: character-based chunk sizes do not always respect token limits. A future improvement is token-aware chunking or a model with a larger context window.

### 6.3 What embeddings are good at — and not good at

Good at:

- Paraphrase: "reset the fault" vs. "clear the error".
- Topical similarity: "OSPF neighbor stuck" vs. "adjacency remains in EXSTART".
- Handling word choices that differ between question and manual.

Not reliably good at:

- Exact identifiers and thresholds: `F01` vs. `F02`, `200%` vs. `300%`, `GPIO34` vs. `GPIO35`. Dense summaries can blur fine details.
- Logic and negation: "must not exceed 50 V" vs. "must exceed 50 V" may look similar.
- Long documents beyond the 256-token window.
- Facts not represented in its training data in a way that separates them.

That is why this project pairs MiniLM with BM25 and a numeric verifier — each component compensates for another's weakness.

---

## 7. Vector search with FAISS

**FAISS** (Facebook AI Similarity Search) is a library for efficient similarity search over dense vectors (Johnson, Douze & Jégou, 2019, [arXiv:1702.08734](https://arxiv.org/abs/1702.08734); [wiki](https://github.com/facebookresearch/faiss/wiki)).

### 7.1 The index as a matrix

Suppose we have $N=43$ chunks and $d=384$ dimensions. The index stores a matrix $X$ of shape $43 \times 384$, where each row is a normalized chunk embedding. For a query vector $q$ (normalized, shape $384$), similarity scores for all chunks are:

$$s = X q^\top$$

a vector of 43 numbers, one dot product per chunk. The highest numbers are the most similar chunks.

Toy example with 3 chunks and 2 dimensions (illustrative):

```text
X = [[1.00, 0.00],      chunk A
     [0.80, 0.60],      chunk B
     [0.00, 1.00]]      chunk C

q = [0.70, 0.70]         normalized query (norm = 0.99, close enough for illustration)

s = X qᵀ = [0.70, 0.98, 0.70]
```

Chunk B wins.

### 7.2 `IndexFlatIP`

In `hybrid_index.py`:

```python
faiss_index = faiss.IndexFlatIP(matrix.shape[1])   # IP = inner product
faiss_index.add(matrix)                            # matrix: float32, shape (N, 384)
```

- **Flat:** stores every vector exactly, with no compression or approximate graph.
- **IP:** inner product similarity.
- **Search:** brute-force exact comparison of the query against every vector.

Why exact and flat?

- 43 vectors is tiny; exhaustive search is microseconds.
- Exact search means no recall loss from approximation.
- Simpler to reason about and debug.

At larger scale (millions of chunks), exhaustive scan becomes a bottleneck. Then one would consider approximate indexes such as IVF (clustering + probe few lists), HNSW (graph search), or product quantization (compressed vectors), at the cost of some accuracy and complexity. The `HybridIndex` abstraction keeps this choice inside one class.

### 7.3 Memory math

- One float32 = 4 bytes.
- Our vector matrix: $43 \times 384 \times 4 = 66{,}048$ bytes ≈ 64.5 KiB.
- Index file also stores metadata: chunk text, IDs, titles, sections, fingerprint.

Compare to 32-bit floats vs. 64-bit Python floats: the code explicitly converts to `float32` because FAISS expects float32 and it uses half the memory of float64.

### 7.4 Why `normalize_embeddings=True`?

In `SentenceTransformerEmbedder.encode` and `HybridIndex.search`, both corpus and query vectors are normalized. This guarantees that inner product (`IndexFlatIP`) equals cosine similarity, regardless of text length. If you forgot normalization on only one side, ranking could be dominated by vector magnitude.

---

## 8. BM25 vs. dense embeddings

| Aspect | BM25 | Dense (MiniLM + FAISS) |
| --- | --- | --- |
| Representation | Sparse term counts (words actually present) | Dense 384-number vector |
| Matching | Exact token overlap | Semantic similarity in learned space |
| Strength | Rare codes, pin names, exact thresholds, command names | Paraphrase, synonyms, different phrasing |
| Weakness | No synonym/paraphrase understanding | Can blur exact identifiers/numbers; max 256 tokens; needs model |
| Training | None (statistical formula) | Pretrained neural network |
| Storage | In-memory tokenized corpus + BM25 statistics | Vector matrix (FAISS) |
| Explainability | "Matched these tokens" | "Vectors are close", harder to explain |
| Cost | Cheap CPU | MiniLM inference on CPU; still modest |
| Used here | `rank-bm25` in `HybridIndex` | `sentence-transformers` + `faiss-cpu` |

**Hybrid retrieval** combines them. A question with exact codes benefits from BM25; a question reworded in ordinary language benefits from dense search. RRF merges both rankings.

---

## 9. What the LLM (Gemini) is, at this level

Gemini is a very large decoder-only Transformer. It is trained on huge text corpora, then tuned with instruction-following and safety methods (details vary by model and are not implemented in this repo). At inference, it receives the prompt tokens and generates answer tokens one at a time.

Important differences from MiniLM:

| | MiniLM (local) | Gemini (remote) |
| --- | --- | --- |
| Type | Encoder bi-encoder | Decoder generative model |
| Output | 384-d vector | Text tokens |
| Purpose | Search/retrieval | Answer generation |
| Runs where | This machine, CPU | Google servers via API |
| Weights accessible? | Downloaded from Hugging Face | No; accessed by API |
| Promptable? | No, it just encodes | Yes, system + user prompt |
| Training here? | No | No |

This project does not "run a neural network for generation locally". It sends an HTTPS request through the `google-genai` SDK to Gemini and receives text.

---

## 10. Worked math appendix

### 10.1 Dot product and cosine similarity

For vectors $a=(1,2,3)$ and $b=(2,0,1)$:

- Dot product: $a\cdot b = 1\cdot2 + 2\cdot0 + 3\cdot1 = 5$.
- Norms: $\|a\|=\sqrt{1+4+9}=\sqrt{14}\approx3.742$, $\|b\|=\sqrt{4+0+1}=\sqrt5\approx2.236$.
- Cosine: $5/(\sqrt{14}\sqrt5)\approx5/8.367\approx0.598$.

If $a$ and $b$ are normalized first, their dot product is already ≈0.598.

### 10.2 Tiny attention example with one query and three keys

Suppose one attention head has dimension $d_k=2$ and we only compute token 3's output attending to tokens 1, 2, 3:

```text
q3 = [1, 0]
k1 = [1, 0]   → q3·k1 = 1
k2 = [0, 1]   → q3·k2 = 0
k3 = [1, 1]   → q3·k3 = 1

divide by sqrt(2) ≈ 1.414:   [0.707, 0.0, 0.707]
exponentiate:                [2.028, 1.0, 2.028]
sum = 5.056
softmax:                     [0.401, 0.198, 0.401]   (approx; sums to 1)
```

Token 3 places roughly 40% of its attention on token 1, 20% on token 2, and 40% on itself, then forms a weighted sum of their value vectors. Real models have many heads, many layers, and much larger dimensions, but this is the core operation.

### 10.3 Softmax

$$\text{softmax}(z_i)=\frac{e^{z_i}}{\sum_j e^{z_j}}$$

It converts arbitrary real scores into positive weights that sum to 1. It is used in attention (weights over tokens) and in classification (probabilities over classes).

### 10.4 Mean pooling

If token vectors are `[1,0]`, `[0,1]`, `[1,2]`, mean pooling gives `[(1+0+1)/3, (0+1+2)/3] = [0.667, 1.0]`. Then normalize before storing.

### 10.5 RRF reminder

RRF is unrelated to neural networks; it is a rank-combination formula. For $k=60$:

$$\text{RRF}(c)=\frac{1}{60+\text{rank}_{\text{BM25}}(c)}+\frac{1}{60+\text{rank}_{\text{dense}}(c)}.$$

---

## 11. How each neural-network idea appears in this repository

| Idea | Where it lives | Notes |
| --- | --- | --- |
| Pretrained sentence encoder | `SentenceTransformerEmbedder` in `src/hybrid_index.py` | Loaded lazily on first encode |
| CPU inference / thread cap | `torch.set_num_threads(min(4, …))` | Keeps CPU use predictable |
| Sentence vector / pooling / normalization | `SentenceTransformer(...).encode(..., normalize_embeddings=True)` | Returns float32, shape `(N, 384)` |
| Dense similarity search | `faiss.IndexFlatIP` | Exact inner product on normalized vectors |
| Generative Transformer | `GeminiGenerator` in `src/generator.py` | Remote API, no local weights |
| Prompting, not training | `SYSTEM_INSTRUCTION` + `build_user_prompt` | Defines citation contract |
| Avoiding hallucinated facts | Prompt rules + `CitationVerifier` | Verification is deterministic, not neural |
| A fake embedder for offline tests | `HashingEmbedder` in `tests/test_hybrid_rag.py` | Not a neural network; just hashed token counts |

---

## 12. Check your understanding

1. What are weights and biases in a neuron?
2. Why is a nonlinear activation necessary?
3. In one sentence, what does backpropagation do?
4. During inference, do model weights change? What about RAG — what changes?
5. Why do modern LLMs use subword tokenization instead of whole words?
6. What is the difference between a token embedding and a sentence embedding?
7. Explain Query, Key, and Value in self-attention using the "what am I looking for / what do I contain / what do I pass on" intuition.
8. Why does `IndexFlatIP` on normalized vectors give cosine similarity?
9. Why does this project use both BM25 and MiniLM instead of only one?
10. What is the maximum input length of `all-MiniLM-L6-v2`, and why does it matter for this repo's chunking?
11. A 384-d vector of float32: how many bytes is it? How many bytes for 43 chunks?
12. Why is a cross-encoder usually slower for retrieval than a bi-encoder?
13. Name one thing dense embeddings are better at than BM25, and one thing BM25 is better at.
14. Is the `HashingEmbedder` in the tests a neural network? Why does it exist?

<details>
<summary>Answers</summary>

1. Weights scale each input; bias shifts the weighted sum. Both are learned parameters.
2. Without nonlinearity, stacked linear layers collapse into a single linear transformation and cannot model complex patterns.
3. It applies the chain rule backwards through the network to compute the gradient of the loss with respect to every weight.
4. No weights change at inference. RAG changes the *input prompt* by adding retrieved evidence; the LLM parameters stay fixed.
5. A finite subword vocabulary handles rare words, typos, and many languages efficiently, and keeps output layers a manageable size.
6. A token embedding represents one token (contextualized by a Transformer layer); a sentence embedding is one pooled, normalized vector representing a whole span of text.
7. Query = the current token's search request; Key = another token's advertised content for matching; Value = the information actually mixed into the current token based on attention weights.
8. Inner product equals $\|a\|\|b\|\cos\theta$; if both norms are 1, it equals $\cos\theta$.
9. BM25 preserves exact codes/numbers and works without a model; dense search handles paraphrase. They fail in different ways, so RRF combines their strengths.
10. 256 word pieces. Longer embedding texts are truncated; the repo's character-based chunks can exceed this (11 of 43 at the time of writing, mostly tables), so dense vectors may miss the tail of long chunks.
11. 384 × 4 = 1,536 bytes per vector; 43 × 1,536 = 66,048 bytes ≈ 64.5 KiB.
12. A cross-encoder must run the model for every (query, passage) pair at query time; a bi-encoder precomputes passage vectors once and only encodes the query.
13. Dense: synonyms/paraphrase. BM25: rare exact codes and numbers, e.g., `224.0.0.5` or `F01`.
14. No. It is a deterministic hashing/bag-of-words stand-in used to keep tests fast and offline; it does not learn or generalize semantically like MiniLM.

</details>

---

**Previous:** [01 — The Problem and the Big Picture](01-problem-and-big-picture.md)  
**Next:** [03 — Tools, Libraries, and Citations](03-tools-and-citations.md)
