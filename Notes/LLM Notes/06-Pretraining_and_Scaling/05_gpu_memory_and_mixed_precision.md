# 05. GPU Memory, Mixed Precision (FP16 / BF16) & Day 6 Summary

Before you touch a real GPU, interviewers **love** asking:
> *"How much GPU VRAM do you need to train (or run) a 7B parameter model?"*

After this note, you'll be able to calculate it in your head in **10 seconds!**

---

## 1. Mixed Precision: `FP32` vs `FP16` vs `BF16`

Every weight/number in a neural network is stored as a **floating-point number** made of 3 parts:
* **Sign bit** (`+` or `-`)
* **Exponent bits** (**range** — how *huge* or *tiny* a number can be!)
* **Mantissa bits** (**precision** — how many decimal digits it holds!)

| Format | Total Bits (Bytes) | Sign | Exponent (Range) | Mantissa (Precision) | Max Value | Key Trait |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`FP32`** | **32 bits (4 B)** | 1 | **8 bits** | 23 bits | `3.4 × 10³⁸` | Gold-standard precision, **2× slower & 2× VRAM** |
| **`FP16`** | **16 bits (2 B)** | 1 | **5 bits** *(narrow!)* | 10 bits | **`65,504`** | Half memory & fast — **BUT overflows/underflows easily!** (needs **Loss Scaling**!) |
| **`BF16`** *(Brain Float 16)* | **16 bits (2 B)** | 1 | **8 bits** *(same as FP32!)* | 7 bits | **`3.4 × 10³⁸`** | **Half memory + NO overflow/underflow + NO loss scaling needed!** 🏆 |

### Why Did **BF16** Become the King of LLM Training?
* **FP16** has only **5 exponent bits**, so tiny gradients like `1e-6` silently **round to `0` (underflow)** and big numbers past `65,504` **explode to `NaN` (overflow)**!
  * *Workaround for FP16:* **Dynamic Loss Scaling** (multiply loss by e.g. `1024` before backward so tiny gradients stay alive, then divide back down before updating!).
* **BF16** copies **FP32's exact 8 exponent bits** (trading away a few decimal precision digits, which neural nets barely care about!).
  * **Result:** Almost **zero `NaN` crashes**, **no loss scaling needed**, **2× less VRAM**, and **2×+ faster** on modern GPUs (NVIDIA A100/H100, TPUs)!

### What Does *"Mixed Precision"* Training Actually Do?
* Store a **master copy of weights + AdamW optimizer states in `FP32`** (so tiny weight updates like `0.0001` don't get lost!).
* Run the heavy **forward & backward matrix multiplications in `BF16` (or `FP16`)** on Tensor Cores — blazing fast!

---

## 2. Where Does GPU VRAM Go? (Exact `7B` Model Math!)

In **standard mixed-precision training with AdamW**, every single parameter takes **`16 bytes`** (plus activations!):

| Component | Precision | Bytes / Param | For a **`7B`** Model |
| :--- | :--- | :---: | :---: |
| **Model Weights** (forward copy) | `BF16` / `FP16` | **2 B** | `14 GB` |
| **Gradients** | `BF16` / `FP16` | **2 B** | `14 GB` |
| **Master Weights** (optimizer copy) | `FP32` | **4 B** | `28 GB` |
| **AdamW `m` (momentum)** | `FP32` | **4 B** | `28 GB` |
| **AdamW `v` (variance)** | `FP32` | **4 B** | `28 GB` |
| **Subtotal (Static Training Memory)** | — | **`16 bytes/param`!** | **`~112 GB` VRAM!** |
| **+ Activations** (intermediate layer outputs for backprop) | `BF16` | depends on batch & seq len | **tens to hundreds of GB!** |

> **Mind-Blowing Takeaway (Super Common Interview Question!):**
> * **Inference** (`BF16` weights only): **`7B × 2 bytes = ~14 GB`** *(fits on 1× RTX 4090!)*
> * **Full Training** (mixed precision + AdamW): **`7B × 16 bytes = ~112 GB`** **+ activations** *(needs **multi-GPU** training like 2–4× A100/H100 80GB!)*
> * **Quick trick to slash activation memory:** **Gradient Checkpointing** — don't store intermediate activations during forward; just **recompute** them during backward! (~25–30% slower, saves **massive** VRAM!)

---

## 3. Complete Day 6 Summary & Theory Checklist

### Quick Formulas Cheat Sheet
* **CLM shift-by-1:** `x = ids[:-1]`, `y = ids[1:]`
* **Cross-Entropy Loss:** $\mathcal{L} = -\ln(p_{\text{true}})$ *(initial random loss $\approx \ln(V)$!)*
* **Perplexity:** $\text{PPL} = e^{\mathcal{L}}$
* **Compute FLOPs:** $C \approx 6 \times N \times D$
* **Chinchilla Optimal:** $D \approx 20 \times N$
* **Training VRAM (AdamW mixed precision):** $\approx \mathbf{16 \text{ bytes}} \times N + \text{Activations}$
* **Inference VRAM (`BF16`):** $\approx \mathbf{2 \text{ bytes}} \times N + \text{KV Cache}$

### Day 6 Theory Checklist Coverage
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
