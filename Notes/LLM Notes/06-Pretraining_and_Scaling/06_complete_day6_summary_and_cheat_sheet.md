# 06. Complete Day 6 Summary & Cheat Sheet

Everything from **Day 6 — Pretraining & Scaling** on **one single page** for fast mobile revision before coding `day_06_mini_language_model.ipynb`!

---

## 1. End-to-End Pretraining Loop (Big Picture)

```
Packed Token Stream (from Day 5!)
        │
        ▼  Slice Shift-by-1:  x = ids[:-1]  |  y = ids[1:]   (B, T)
  [ Decoder-Only Transformer ]  (BF16 forward pass!)
        │
        ▼  Logits: (B, T, V)
  Cross-Entropy Loss:  L = -ln(p_true)   (Step 0 sanity check ≈ ln(V)!)
        │
        ▼  loss.backward() + Clip Grad Norm (1.0)
  AdamW Optimizer Step  (FP32 master weights, m, v) + Warmup/Cosine LR
        │
        ▼  Save Checkpoint periodically (weights + optimizer + scheduler + step + RNG)
  Track Val Loss & Perplexity (PPL = e^L)  ──►  Ready for Day 7 Post-Training!
```

---

## 2. Quick Formulas & Numbers Cheat Sheet

| Metric / Rule | Formula / Value | Interview Takeaway |
| :--- | :--- | :--- |
| **Shift-by-1 CLM** | `x = ids[:-1]`, `y = ids[1:]` | Trains **100% of tokens** in 1 parallel forward pass |
| **Cross-Entropy Loss** | $\mathcal{L} = -\ln(p_{\text{true}})$ | Random Step 0 loss should be **$\approx \ln(V)$** (`10.82` for GPT-2) |
| **Perplexity (PPL)** | $e^{\mathcal{L}}$ | Effective number of words the model is confused between *(don't compare across different tokenizers!)* |
| **Compute FLOPs** | $C \approx 6 \times N \times D$ | `2` forward + `4` backward FLOPs per param per token |
| **Chinchilla Optimal** | $D \approx 20 \times N$ | Compute-optimal ratio (beat GPT-3 at same compute) |
| **Inference-Optimal** | Overtrain small `N` (e.g., LLaMA-3 8B on `15T`) | Pays extra training once so serving millions of users is cheap! |
| **Training VRAM (AdamW)** | **`16 bytes × N`** + Activations | `7B` ≈ **`112 GB`** static + activations (`BF16` weights/grads + `FP32` master, `m`, `v`) |
| **Inference VRAM (`BF16`)** | **`2 bytes × N`** + KV Cache | `7B` ≈ **`14 GB`** (fits on 1 consumer GPU!) |
| **`FP16` vs `BF16`** | `FP16`: 5-bit exp / `BF16`: **8-bit exp** | `FP16` overflows past `65,504` (needs loss scaling); `BF16` matches `FP32` range — no loss scaling! |

---

## 3. Quick Analogies Recap

| Concept | One-Line Analogy |
| :--- | :--- |
| **Self-Supervised Pretraining** | The text *is* the answer key (no human labels needed!) |
| **Perplexity** | Multiple-choice quiz — how many equally-likely words you're guessing between |
| **Gradient Clipping (`1.0`)** | **Shock absorber** preventing a single bad batch from wrecking training |
| **Warmup + Cosine Decay** | Gentle start, sprint through broad reading, cool down to polish! |
| **Checkpointing** | Video-game save point (save weights **+** optimizer **+** LR **+** step!) |
| **Chinchilla vs Overtraining** | Buying the car **once** (training) vs paying for petrol **forever** (inference) |
| **Gradient Checkpointing** | Recomputing math on the fly instead of keeping every scratch page on the desk |

---

## 4. Day 6 Theory Checklist Coverage

Every single item from Day 6 of `10_Day_LLM_Daily_Progress_Journal.md` is covered:

- [x] Pretraining and next-token prediction → *Note 01*
- [x] Autoregressive and causal language modelling → *Note 01*
- [x] Masked language modelling (contrast with causal LM) → *Note 01*
- [x] Input–target sequence construction → *Note 01*
- [x] Cross-entropy loss and perplexity intuition → *Note 02*
- [x] Training loop, backpropagation and optimizers → *Note 03*
- [x] Learning-rate scheduling and checkpoints → *Note 03*
- [x] Model, data and compute scaling → *Note 04*
- [x] Scaling laws and Chinchilla principle → *Note 04*
- [x] Compute-optimal training → *Note 04*
- [x] GPU memory and mixed precision (FP16 / BF16) → *Note 05*
