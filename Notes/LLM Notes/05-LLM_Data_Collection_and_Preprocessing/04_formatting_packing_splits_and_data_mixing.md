# 04. Formatting, Tokenization, Dataset Packing, Splits & Data Mixing

Your data is now **clean, deduplicated, high-quality, safe, and decontaminated**.
In this final step before **Day 6 (Pretraining)**, we pack it into exact GPU-ready tensors!

---

## 1. Formatting & Pre-Tokenization

For **pretraining** (Causal LM next-token prediction), we add an **End-of-Sequence token (`<EOS>`)** after every document so the model knows where one article ends and the next begins:

```
Doc 1: "Cats love sleeping in the sun."  ──►  [Cats, love, sleeping, ..., ., <EOS>]
Doc 2: "Python lists are mutable."       ──►  [Python, lists, are, mutable, ., <EOS>]
```

* **Best Engineering Practice (Pre-tokenize once!):**
  * Never tokenize text *on the fly* inside your GPU training loop (CPUs will starve your expensive GPUs!).
  * Tokenize the entire dataset **once** ahead of time and save the integer Token IDs to disk in compact binary/memory-mapped format (e.g., `uint16` / `uint32` NumPy `.bin` or Arrow/Parquet files!).

---

## 2. Dataset Packing (How We Avoid Wasting Half Our GPUs!)

Suppose your model's training context window is **`context_len = 8`** tokens (in real LLMs, `4,096` or `8,192`!).
And your dataset contains lots of short documents (length 2, 3, 4 tokens).

### Option A: Padding (Wasteful! ❌)
Pad every short document with `<PAD>` until it reaches length 8:
```
Row 1: [Doc A (3 tokens)] [<PAD>] [<PAD>] [<PAD>] [<PAD>] [<PAD>]   ◄── 62% wasted!
Row 2: [Doc B (2 tokens)] [<PAD>] [<PAD>] [<PAD>] [<PAD>] [<PAD>] [<PAD>]  ◄── 75% wasted!
```
You are literally paying massive GPU bills to multiply **`<PAD>` tokens**!

### Option B: Dataset Packing (Industry Standard! ✅)
Glue all tokenized documents together into **one giant stream** separated by **`<EOS>`**, then slice it into **exact full-length chunks of `context_len`**:

```
Stream: [Doc A (3)] [<EOS>] [Doc B (2)] [<EOS>] [Doc C (4)] [<EOS>] [Doc D ...]
Chunk 1 (len 8): [Doc A1, Doc A2, Doc A3, <EOS>, Doc B1, Doc B2, <EOS>, Doc C1]   ◄── 100% FULL!
```

```
WITHOUT PACKING: [Doc A][PAD][PAD][PAD][PAD][PAD]   (wastes ~62% of GPU!)
WITH PACKING:    [Doc A][<EOS>][Doc B][<EOS>][Doc C] (~100% GPU utilized!)
```

> **Interview-Critical Detail — Cross-Document Attention Leakage!**
> * When `Doc A` and `Doc B` sit in the **same packed row**, standard causal attention lets `Doc B`'s tokens **attend back to `Doc A`'s tokens** — even though they are completely unrelated articles! (And **RoPE** positions keep increasing artificially across boundaries!)
> * **Modern Fix (used in LLaMA-3, FlashAttention varlen):** Apply **document-level (block-diagonal) attention masking** so tokens in `Doc B` can *only* attend to other tokens in `Doc B` — AND reset position IDs to `0` at every `<EOS>`!

---

## 3. Training, Validation & Test Splits

Just like classic ML/DL, we split our dataset to measure **true generalization**:

| Split | Typical Size (LLM Pretraining) | Purpose |
| :--- | :---: | :--- |
| **Train** | **~98% – 99.5%** | Used to update weights via backpropagation |
| **Validation** | **~0.5% – 1.5%** | Tracks **validation loss / perplexity** during training to spot overfitting & pick best checkpoints |
| **Test / Benchmarks** | Separate clean held-out sets | Final unbiased evaluation (*never* trained on or tuned against!) |

*(Because LLM pretraining datasets are **billions/trillions** of tokens, even `0.5%` validation is still millions of tokens — plenty for a super-stable loss curve!)*

> **Interview-Critical Rule — Document-Level Splitting!**
> * **NEVER** split randomly at the *sentence* or *chunk* level! If paragraph 1 of a book goes into Train and paragraph 2 goes into Validation, your validation loss looks artificially amazing due to **leakage**!
> * Always split at the **whole document / book / repo level** (and ideally *after* deduplication!).

---

## 4. Data Mixing & Domain Balancing

What happens if you throw all your raw sources into one pile without balancing them?
* Common Crawl web pages: **85%** (huge!)
* Books: **4%**
* Scientific papers (arXiv): **2%**
* GitHub Code: **8%**
* Wikipedia: **1%**

If you sample uniformly, the model barely sees **Wikipedia, papers, or code**!

### Real-World Example: Balanced LLM Pretraining Mix
Teams manually/scientifically tune the **data mixture weights** (e.g., rough LLaMA-style intuition):
* **High-quality filtered Web:** ~50% – 67%
* **Code:** ~10% – 20% *(boosts logic & reasoning!)*
* **Books & Long-form text:** ~5% – 15%
* **Scientific papers & Math:** ~5% – 10%
* **Encyclopedias / Reference / Multilingual:** ~5% – 15%

### Temperature Sampling (How Small Domains Get Upsampled!)
Instead of sampling proportional to raw dataset size $p_i$, teams apply a **smoothing temperature $\alpha$** (typically $0.3 \le \alpha \le 0.7$):
$$q_i \propto p_i^{\alpha}$$
* When $\alpha = 1.0$: raw sizes (huge web dominates everything!).
* When $\alpha < 1.0$ (e.g., `0.5` = square root): **small high-value domains (arXiv, Wikipedia) get upsampled**, while giant Common Crawl gets **downsampled**!
* **Multi-epoch rule:** Very high-quality domains (Wikipedia, textbooks) can safely be repeated **2–4 epochs**; noisy web data is usually seen **only 1 epoch** to avoid overfitting/memorization!

### Two-Stage Data Mixing ("Annealing / Mid-Training")
A powerful modern trick (used in **LLaMA-3, Qwen-2.5, MiniCPM**) — think of **preparing for a big engineering exam** 📚:

* **Stage 1 — First 90% of Training (*Broad Reading, High Learning Rate*):**
  * You read **everything broadly**: news, blogs, web pages, Wikipedia, books, code, forums.
  * Your **learning rate is relatively high**, so the model absorbs massive amounts of general language, grammar, facts, and world knowledge fast!
* **Stage 2 — Final ~10% of Training (*Annealing / Exam Revision, Low Learning Rate*):**
  * Near the end of training, the **learning rate slowly cools down (decays) toward `0`** — that cooling process is called **annealing** (borrowed from heating & slowly cooling metal to make it stronger!).
  * While the learning rate is small and gentle, you **stop feeding messy web pages** and sharply switch to **ultra-clean, high-signal data**:
    * Verified math proofs & step-by-step solutions
    * Clean textbook explanations
    * High-quality code & logic problems
    * Curated synthetic reasoning data
* **Why Does This Give Such a Huge Quality Jump?**
  1. **Recency effect:** The model's final weights are **gently polished** on the smartest, cleanest data right before training finishes — instead of getting slightly muddied by noisy web text!
  2. **Low LR = zero forgetting:** Because the learning rate is small, the model **keeps** all the broad world knowledge from Stage 1 while dramatically sharpening its **accuracy, formatting, math, and reasoning**!
  3. **Budget efficiency:** Ultra-clean textbook/math data is often small & expensive — saving it for the final ~10% gives **maximum bang for your buck**!

---

## Summary Key Points

* **Pre-tokenize once** to disk (binary/memmap arrays) so CPUs never bottleneck GPUs.
* **Dataset Packing** eliminates wasted `<PAD>` tokens (~100% GPU utilization!) — pair with **document-level masking** to prevent cross-document leakage.
* **Split at the document level** (after deduplication!) with ~98–99% train / ~0.5–1.5% validation.
* **Data mixing & temperature sampling** ($q_i \propto p_i^\alpha$) prevent massive web dumps from drowning out smaller high-value domains like code, math, and papers!
