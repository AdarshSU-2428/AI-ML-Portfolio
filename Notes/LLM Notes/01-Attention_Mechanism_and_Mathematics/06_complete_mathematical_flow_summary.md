# 06. Complete Mathematical Flow of Attention (Day 1 Cheat Sheet)

This note puts **everything from Day 1** onto one single page so you can revise the entire Attention Mechanism in **5 minutes** before practicing in PyTorch!

---

## 1. End-to-End Visual Pipeline

Here is the complete journey of an input sentence matrix $X$ passing through a **Multi-Head Attention** layer (with optional causal mask):

```
                       Input Embeddings X
                        shape: (n, d_model)
                    (or with batch: (B, n, d_model))
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                  ▼
         Q = X · W_Q        K = X · W_K        V = X · W_V
          (n, d_model)       (n, d_model)       (n, d_model)
              │                  │                  │
              └──────────┬───────┴──────────┬───────┘
                         ▼                  │
              Split into h heads            │
            each head: (n, d_k)             │ (d_k = d_model / h)
                         │                  │
              ┌──────────┴──────────┐       │
              ▼                     ▼       │
     Step 1: Scores = Q · K^T    (n, n)     │
              │                             │
              ▼                             │
     Step 2: Scale  = Scores / √d_k         │
              │                             │
              ▼                             │
     Step 3: Mask (optional, + M with -∞)   │  ◄── Causal mask for GPT/LLMs!
              │                             │
              ▼                             │
     Step 4: Weights = softmax(row-wise)    │  ◄── Every row sums to 1.0
              │                             │
              └─────────────┬───────────────┘
                            ▼
              Step 5: Output_i = Weights × V_i   (each head: (n, d_v))
                            │
                            ▼
              Step 6: Concat(head_1, ..., head_h)  ──► (n, d_model)
                            │
                            ▼
              Step 7: Final = Concat × W_O         ──► (n, d_model)
```

---

## 2. All Key Formulas in One Place

| Step | Formula | What It Does in Plain English |
| :--- | :--- | :--- |
| **Linear Projections** | $Q = XW_Q,\ K = XW_K,\ V = XW_V$ | Turns each word vector into its 3 roles: Query, Key, Value |
| **Attention Scores** | $S = QK^T$ | Measures similarity between every pair of words |
| **Scaling** | $S_{\text{scaled}} = \frac{QK^T}{\sqrt{d_k}}$ | Shrinks scores so Softmax doesn't saturate (saves gradients!) |
| **Causal Mask (optional)** | $S_{\text{masked}} = S_{\text{scaled}} + M$ | Sets future positions to $-\infty$ so model can't peek ahead |
| **Attention Weights** | $A = \text{softmax}(S_{\text{masked}})$ | Turns scores into probabilities (each row sums to `1.0`) |
| **Weighted Sum** | $Z = A \cdot V$ | Blends Value vectors according to their importance |
| **Full Formula** | $\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V$ | One line that summarizes all of Scaled Dot-Product Attention! |
| **Multi-Head** | $\text{MultiHead} = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O$ | Runs $h$ attention heads in parallel, glues them, mixes via $W^O$ |

---

## 3. Shape Cheat Sheet (With a Real Example!)

Let's plug in real batch numbers:
* Batch size **`B = 2`** sentences
* Sequence length **`n = 5`** words per sentence
* Embedding size **`d_model = 512`**
* Number of heads **`h = 8`** → **`d_k = d_v = 512 / 8 = 64`**

| Tensor | Shape | Meaning |
| :--- | :--- | :--- |
| Input `X` | `(2, 5, 512)` | 2 sentences, 5 words each, 512 numbers per word |
| `Q, K, V` (before split) | `(2, 5, 512)` | Projected Query, Key, Value matrices |
| `Q, K, V` (after split) | `(2, 8, 5, 64)` | 8 heads, each working on 64-dim vectors |
| `K^T` (transpose last 2 dims) | `(2, 8, 64, 5)` | Ready to multiply with `Q` |
| Scores `Q @ K^T` | `(2, 8, 5, 5)` | 5×5 attention grid for each head & sentence |
| Causal Mask `M` | `(5, 5)` | Upper triangle = $-\infty$, lower triangle + diagonal = `0` |
| Weights `softmax(...)` | `(2, 8, 5, 5)` | Probabilities summing to 1 along the last dim (`dim=-1`) |
| Head Output `Weights @ V` | `(2, 8, 5, 64)` | Blended Value vector for each word in each head |
| Concatenated | `(2, 5, 512)` | Merged all 8 heads back (`8 × 64 = 512`) |
| Final Output (`@ W_O`) | `(2, 5, 512)` | Exact same shape as Input `X`! |

> **Golden Sanity Check for PyTorch:**
> When you code Multi-Head Attention later, **Input shape MUST equal Output shape**: `(B, n, d_model)` → `(B, n, d_model)`!

---

## 4. Real-World Analogies Recap (For Instant Recall)

* **Why RNNs failed:** Reading a 100-page book while only keeping *1 tiny sticky note*.
* **Attention:** **Open-book exam** — glance back at the exact page/word you need.
* **Q, K, V:** **YouTube search** — `Q` = search text, `K` = video title, `V` = video content.
* **Scaling ($\div \sqrt{d_k}$):** **Volume knob** — keeps scores from blowing up Softmax.
* **Softmax:** **Pie chart** — turns raw scores into percentages adding to `100%`.
* **Weighted sum with V:** **Fruit smoothie** — blends ingredients by their percentage weights.
* **Multi-Head:** **Team of detectives** each using a different colored highlighter.
* **Causal Mask ($-\infty$):** **Covering the answer key** so you can't peek at future words.
* **Cross-Attention:** **Answering a question (`Q`) using a textbook (`K, V`)**.

---

## 5. Day 1 Theory Checklist Coverage

Every single topic from Day 1 of `10_Day_LLM_Daily_Progress_Journal.md` is covered in these notes:

- [x] Limitations of RNNs and LSTMs → *Note 01*
- [x] Attention mechanism and encoder–decoder attention → *Note 01*
- [x] Self-attention → *Note 02*
- [x] Query, Key and Value (Q, K, V) → *Note 02*
- [x] How Q, K and V matrices are generated → *Note 02*
- [x] Attention scores → *Note 03*
- [x] Scaled dot-product attention → *Note 03*
- [x] Softmax in attention → *Note 03*
- [x] Multi-head attention → *Note 04*
- [x] Masked self-attention and causal masking → *Note 05*
- [x] Cross-attention → *Note 05*
- [x] Mathematical flow of attention → *Note 06*

*(Tick these off in your journal only after you've read and understood them!)*
