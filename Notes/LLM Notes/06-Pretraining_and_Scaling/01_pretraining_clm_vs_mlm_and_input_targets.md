# 01. Pretraining, CLM vs MLM & Input–Target Construction

On **Day 5**, you built a clean, deduplicated, tokenized dataset (`2.25M` Wikipedia tokens!).
Today on **Day 6**, we learn how to **actually train an LLM from scratch** using that data — **Pretraining & Scaling**!

---

## 1. What Is Pretraining? (Self-Supervised Next-Token Prediction)

**Pretraining** is the massive, expensive first stage of teaching an LLM:
* The model starts with **100% random weights** (total gibberish!).
* It reads **trillions of tokens** of clean text and plays one simple game billions of times:
  > **"Given all the words so far, predict the very next token!"**

### Why Is It Called *Self-Supervised* Learning?
* In traditional ML/DL (like spam detection or cat/dog classification), **humans must manually label** every single example (`spam = 1`, `not spam = 0`).
* In LLM pretraining, **the text itself provides the answer key!**
  * Input: `"The cat sat on"` → **Label (next word): `"the"`**
  * Input: `"The cat sat on the"` → **Label (next word): `"mat"`**
* That's why we can train on **entire libraries & the whole internet** with zero manual labeling!

*(Quick refresher on the exact Transformer architecture doing this prediction: see [Day 2 — Complete Transformer Architecture](../02-Complete_Transformer_Architecture/01_transformer_overview_and_architectures.md) and [Day 4 — GPT Architecture](../04-LLM_Architectures_and_Popular_Models/01_recap_and_bert_vs_gpt.md).)*

---

## 2. Causal LM (Autoregressive) vs Masked LM

There are two classic pretraining objectives (introduced in **Day 4**):

### A. Causal / Autoregressive Language Modeling (CLM) — **GPT, LLaMA, Mistral, Claude, Gemini**
* Uses a **Causal Mask** (see [Day 1 — Note 05](../01-Attention_Mechanism_and_Mathematics/05_masked_self_attention_and_cross_attention.md)) so token $t$ can only see tokens $1 \dots t-1$.
* Formally maximizes the probability of the whole sentence using the **chain rule of probability**:
  $$P(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, x_2, \dots, x_{t-1})$$
* **Why is it called *autoregressive*?** Because at generation time, the model feeds its own predicted word **right back in as input** to predict the next one!

### B. Masked Language Modeling (MLM) — **BERT, RoBERTa**
* Uses **bidirectional (unmasked)** attention (sees left AND right!).
* Randomly hides **~15%** of tokens with `[MASK]` and asks the model to guess *only* those hidden words (see [Day 4 — Note 01](../04-LLM_Architectures_and_Popular_Models/01_recap_and_bert_vs_gpt.md)).

### Why Did Modern LLMs Choose CLM Over MLM?

| Feature | Causal LM (CLM — GPT/LLaMA) | Masked LM (MLM — BERT) |
| :--- | :--- | :--- |
| **Attention Mask** | Causal (past only) | Bidirectional (past + future) |
| **Tokens giving training signal** | **~100% of tokens** in every sentence! | Only **~15%** (the `[MASK]` tokens!) |
| **Sample efficiency** | **Very high** (learns from every position!) | Lower per pass |
| **Natural text generation?** | **✅ Yes** (predicts next word directly) | ❌ Awkward for open-ended writing |
| **Best at** | Generation, chat, coding, reasoning | Classification, search, embeddings |

---

## 3. Input–Target Sequence Construction (The "Shift by 1" Trick!)

This is the single most important coding trick in Day 6's practical notebook!

Suppose your tokenized sentence of length **5** is:
```
tokens = [ "I",  "love",  "deep",  "learning",  "<EOS>" ]
ids    = [  40,   1842,    2769,      4673,      50256  ]
```

With sequence length **`T = 4`**, we slice:
* **`inputs  x = tokens[:-1]`** (everything except the last token)
* **`targets y = tokens[1:]`**  (shifted **1 position to the left / right-shifted labels!**)

```
Position t:      0          1           2             3
─────────────────────────────────────────────────────────────
Input  (x):    "I"       "love"      "deep"      "learning"
                │          │           │              │
                ▼          ▼           ▼              ▼
Target (y):   "love"     "deep"    "learning"      "<EOS>"
```

**Look how awesome that is:**
In **ONE single forward pass** on the GPU (thanks to Causal Masking!), the model simultaneously trains on **ALL 4 predictions in parallel**:
1. Given `["I"]` → predict **`"love"`**
2. Given `["I", "love"]` → predict **`"deep"`**
3. Given `["I", "love", "deep"]` → predict **`"learning"`**
4. Given `["I", "love", "deep", "learning"]` → predict **`"<EOS>"`**

### Tensor Shapes in a Training Batch
* `x` shape: **`(B, T)`** — integer Token IDs
* `y` shape: **`(B, T)`** — integer next-token Target IDs
* Model output `logits` shape: **`(B, T, V)`** — raw scores for every word in vocabulary `V`
* For Cross-Entropy Loss, PyTorch flattens them to:
  * `logits.view(B * T, V)` vs `y.view(B * T)`!

---

## Summary Key Points

* **Pretraining is self-supervised:** the next word in raw text *is* the ground-truth label — no manual human labeling needed.
* **CLM beats MLM for generative LLMs** because **100%** of tokens contribute gradient signal per pass (vs ~15% in MLM).
* **Input–target trick:** `x = ids[:-1]`, `y = ids[1:]` — trains all `T` next-token predictions in **one parallel forward pass**.
