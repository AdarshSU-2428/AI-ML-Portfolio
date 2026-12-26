# 06. Complete Day 2 Summary & Cheat Sheet

Everything from **Day 2 — Complete Transformer Architecture** on **one single page** for fast revision before coding `day_02_transformer_from_scratch.ipynb`!

---

## 1. End-to-End Decoder-Only LLM Data Flow (Shape Tracker)

Assume:
* Batch size **`B = 2`**
* Sequence length **`T = 4`** tokens
* Embedding size **`d_model = 64`**
* Vocabulary size **`V = 10,000`**
* Layers **`N = 4`**

```
Token IDs:          (2, 4)              e.g. [[12, 45, 89, 3], [7, 22, 91, 5]]
        │
        ▼  nn.Embedding(10000, 64)
Input Embeddings:   (2, 4, 64)          (meaning of each token)
        │
        ▼  + Positional Encoding (4, 64)
Combined Input x:   (2, 4, 64)          (meaning + word order!)
        │
        ▼  × N = 4 Stacked Transformer Blocks
  ┌─────────────────────────────────┐
  │  x = x + Attn(Norm(x))          │   shape stays (2, 4, 64)
  │  x = x + FFN(Norm(x))           │   shape stays (2, 4, 64)
  └─────────────────────────────────┘
        │
        ▼  Final LayerNorm / RMSNorm
Normalized Output:  (2, 4, 64)
        │
        ▼  Linear Language Modeling Head: nn.Linear(64, 10000)
Logits:             (2, 4, 10000)       (raw score for every vocab word!)
        │
        ▼  Softmax (at inference time)
Probabilities:      (2, 4, 10000)       (sums to 1.0 → pick next word!)
```

---

## 2. Quick Analogies Recap

| Component | One-Line Analogy |
| :--- | :--- |
| **Transformer** | Editing team passing a whiteboard through `N` rounds |
| **Encoder-Only (BERT)** | Detective reading a complete diary |
| **Decoder-Only (GPT/LLaMA)** | Author writing a novel left-to-right |
| **Encoder–Decoder (T5)** | Human translator glancing back at the source |
| **Input Embedding** | Lookup table turning Token IDs into meaning vectors |
| **Sinusoidal PE** | Clock hands spinning at different speeds (unique position fingerprint) |
| **Attention** | Team meeting (tokens talk to each other) |
| **FFN** | Going back to your desk to think deeply alone |
| **Residual (`x + f(x)`)** | "Track Changes" editing + clean gradient highway |
| **LayerNorm / RMSNorm** | Putting scores on the same fair scale |
| **Stacking Layers** | Car factory assembly line (grammar → meaning → prediction) |

---

## 3. Day 2 Formulas Cheat Sheet

* **Input:** $x = \text{Embedding}(ids) \cdot \sqrt{d_{\text{model}}} + PE$
* **Sinusoidal PE:** $PE_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$, $PE_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$
* **FFN:** $\text{FFN}(x) = W_2(\text{Activation}(W_1 x + b_1)) + b_2$ (`d_model → 4×d_model → d_model`)
* **LayerNorm:** $\gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$
* **RMSNorm:** $\gamma \odot \frac{x}{\sqrt{\text{mean}(x^2) + \epsilon}}$
* **Pre-Norm Block:**
  * $x = x + \text{MultiHeadAttn}(\text{Norm}(x))$
  * $x = x + \text{FFN}(\text{Norm}(x))$

---

## 4. Day 2 Theory Checklist Coverage

Every single item from Day 2 of `10_Day_LLM_Daily_Progress_Journal.md` is covered:

- [x] Transformer architecture and data flow → *Note 01 & Note 06*
- [x] Encoder, decoder and encoder–decoder architectures → *Note 01*
- [x] Input embeddings → *Note 02*
- [x] Positional encoding → *Note 02*
- [x] Sinusoidal positional encoding → *Note 02*
- [x] Learnable positional embeddings → *Note 02*
- [x] Feed-forward network (FFN) → *Note 03*
- [x] Residual / skip connections → *Note 03*
- [x] Layer normalization and RMSNorm → *Note 04*
- [x] Pre-Norm vs Post-Norm → *Note 04*
- [x] Transformer block → *Note 05*
- [x] Stacking multiple Transformer layers → *Note 05*
