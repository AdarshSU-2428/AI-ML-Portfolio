# 05. GPU Memory & Mixed Precision (FP32, FP16 & BF16)

Before you touch a real GPU, interviewers **love** asking:
> *"How much GPU VRAM do you need to train (or run) a 7B parameter model — and why do modern LLMs use BF16 instead of FP16 or FP32?"*

After reading this note, you'll understand every single bit and byte clearly — and be able to calculate LLM VRAM in your head in **10 seconds**!

---

## 1. How Floating-Point Numbers Are Stored (`FP32` vs `FP16` vs `BF16`)

Every weight, gradient, and activation inside an LLM is a **floating-point number** split into 3 tiny bit sections:
* **Sign bit:** `+` or `-` (`1` bit)
* **Exponent bits:** **Range** — controls *how huge* or *how tiny* a number can be (e.g., $10^{38}$ vs $10^{-38}$)
* **Mantissa (fraction) bits:** **Precision** — controls *how many decimal digits* of detail the number remembers

```
FP32 (32 bits = 4 bytes) — Gold Standard, Heavy Memory:
┌─┬────────┬───────────────────────┐
│S│  8 exp │      23 mantissa      │   Range: ~3.4 × 10^38   |  ~7 decimal digits
└─┴────────┴───────────────────────┘

FP16 (16 bits = 2 bytes) — Half Memory, Narrow Range (RISKY!):
┌─┬─────┬──────────┐
│S│5 exp│10 mant.  │                   Range: max 65,504!    |  ~3 decimal digits
└─┴─────┴──────────┘

BF16 (16 bits = 2 bytes) — Half Memory, SAME Range as FP32 (WINNER! 🏆):
┌─┬────────┬───────┐
│S│  8 exp │7 mant.│                   Range: ~3.4 × 10^38   |  ~2 decimal digits
└─┴────────┴───────┘
```

### Real-World Analogy: Scientific Notation vs Regular Calculator
* **FP32:** A huge notebook writing `1.234567 × 10^25` — super accurate, takes lots of space.
* **FP16:** A tiny sticky note that **cannot write exponents larger than `65,504`!** Huge numbers explode; tiny numbers vanish!
* **BF16:** Cuts off a few tiny decimal digits (`1.23 × 10^25`) while keeping the **exact same huge exponent range** as FP32 — and **takes half the memory!**

### Comparison Table

| Format | Bits (Bytes) | Sign | Exponent (Range) | Mantissa (Precision) | Max Value | Loss Scaling Needed? | Used In |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`FP32`** | **32 (4 B)** | 1 | 8 bits | 23 bits | `3.4 × 10³⁸` | No | Master weights & optimizer states |
| **`FP16`** | **16 (2 B)** | 1 | **5 bits** *(narrow!)* | 10 bits | **`65,504`** | **Yes (Dynamic)** | Older GPUs (T4, V100) |
| **`BF16`** | **16 (2 B)** | 1 | **8 bits** *(matches FP32!)* | 7 bits | **`3.4 × 10³⁸`** | **No!** | Modern LLMs (A100, H100, TPU) |

---

## 2. Why `FP16` Crashes Without Loss Scaling (And How `BF16` Fixes It!)

Because `FP16` only has **5 exponent bits**:
1. **Overflow (`→ inf / NaN`):** Any intermediate number bigger than **`65,504`** turns into `inf`, which quickly turns the entire loss into **`NaN`**, crashing training!
2. **Underflow (`→ 0`):** Tiny gradients like **`0.000001` (`1e-6`)** silently round straight down to **`0.0`** — meaning weights stop updating and the model stops learning!

### How `FP16` Works Around This: **Dynamic Loss Scaling**
To keep tiny gradients alive inside `FP16`'s narrow range:
1. **Scale UP:** Multiply the loss by a large factor $S$ (e.g., `S = 1024` or `65536`) right before `backward()` → every gradient becomes `1024×` bigger and escapes underflow!
2. **Unscale DOWN:** Divide the gradients back by $S$ before clipping and `optimizer.step()`.
3. **Auto-adjust $S$:** If any gradient overflows to `inf`/`NaN`, **skip that step and halve $S$**; if training runs cleanly for a while, gently **double $S$**!

### Why Modern LLMs Prefer **`BF16`**
* **Same 8-bit exponent range as `FP32`** → tiny gradients like `1e-20` and huge activations like `10^10` both stay completely valid!
* **No loss scaling, far fewer `NaN` crashes, simpler code**, and **native hardware Tensor Core speed** on NVIDIA A100/H100 and Google TPUs!

---

## 3. How *Mixed Precision* Training Actually Works

*"If `BF16` only has ~2 decimal digits, won't tiny weight updates like `weight = 1.000 + 0.0001` disappear?!"*

**Great catch — YES, if you stored *everything* in `BF16`!**
That's why we use **Mixed Precision** (mixing `FP32` and `BF16`/`FP16`):

```
  FP32 Master Weights (accurate storage — catches tiny 0.0001 updates!)
          │
          ▼  Cast down to BF16 (fast!)
  BF16 Forward Pass + BF16 Backward Pass (runs blazingly fast on GPU Tensor Cores!)
          │
          ▼  Update using FP32 AdamW states (m, v)
  Updated FP32 Master Weights!
```

* In PyTorch, enabling it takes literally **1 line** around your forward pass:
  ```python
  with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
      logits = model(x)
      loss = F.cross_entropy(logits.view(-1, V), y.view(-1))
  ```

---

## 4. Where Does GPU VRAM Actually Go? (Exact Byte Math!)

GPU memory during LLM training comes from **4 buckets**:

### Bucket 1–3: Static Training Memory (**`16 bytes / param`** with AdamW mixed precision!)

| Component | Precision | Bytes / Param | **`7B`** Model | **`70B`** Model |
| :--- | :--- | :---: | :---: | :---: |
| **Model Weights** (forward copy) | `BF16` / `FP16` | **2 B** | `14 GB` | `140 GB` |
| **Gradients** | `BF16` / `FP16` | **2 B** | `14 GB` | `140 GB` |
| **Master Weights** (optimizer copy) | `FP32` | **4 B** | `28 GB` | `280 GB` |
| **AdamW `m` (momentum)** | `FP32` | **4 B** | `28 GB` | `280 GB` |
| **AdamW `v` (variance)** | `FP32` | **4 B** | `28 GB` | `280 GB` |
| **Total Static Memory** | — | **`16 B / param`** | **`~112 GB`** | **`~1,120 GB` (~1.1 TB!)** |

### Bucket 4: Dynamic Memory — **Activations!**
* To run **backpropagation**, PyTorch must remember intermediate outputs (**activations**) from every Attention, Norm, and FFN layer during the forward pass!
* **How activations scale:** proportional to **`batch_size × seq_len × d_model × num_layers`**.
* **That's why** doubling your batch size or sequence length can suddenly trigger **`CUDA Out Of Memory (OOM)`** — even though the model weights didn't change at all!

### Training vs Inference Reality Check (Why Everyone Talks About GPUs!)
| Model | **Inference** (`BF16` weights ≈ `2 B/param`) | **Full Training** (AdamW ≈ `16 B/param` + activations) | Typical Hardware |
| :--- | :---: | :---: | :--- |
| **`1B` model** | `~2 GB` | `~16 GB` + acts | Laptop / T4 (16 GB) |
| **`7B` model** | **`~14 GB`** | **`~112 GB` + acts** | Inference: 1× RTX 4090 (24 GB)<br>Training: **2–4× A100/H100 (80 GB)** |
| **`70B` model** | **`~140 GB`** | **`~1.1 TB` + acts** | Inference: 2–4× H100<br>Training: **Multi-node GPU cluster!** |

---

## 5. Three Practical Tricks That Save Massive GPU VRAM

1. **Gradient Checkpointing (Activation Recomputation):**
   * Instead of saving *every* layer's activations during the forward pass, save only a few checkpoints and **recompute the skipped activations on the fly** during backward!
   * **Trade-off:** ~25–30% slower compute, **drastically cuts activation VRAM** (often 3–5× smaller!).
2. **FlashAttention** *(cross-link to [Day 1 — Note 03](../01-Attention_Mechanism_and_Mathematics/03_scaled_dot_product_attention_and_softmax.md)):*
   * Computes exact Attention in fast SRAM tiles so you **never materialize the giant `n × n` attention matrix** in GPU VRAM!
3. **Sharding Across Multiple GPUs (`ZeRO` / `FSDP`):**
   * Instead of putting a full `112 GB` copy of a `7B` model + AdamW states on *every* GPU, **split (shard)** the optimizer states, gradients, and weights evenly across **8 GPUs** → each GPU only holds **`~14 GB`** instead of `112 GB`! *(Huge unlock for distributed LLM training!)*

---

## Summary Key Points

* **`FP16`** halves memory vs `FP32` but only has **5 exponent bits** (max `65,504`, prone to overflow/underflow — needs **Dynamic Loss Scaling**).
* **`BF16`** keeps **`FP32`'s full 8-bit exponent range** in 16 bits — **no loss scaling, far fewer `NaN`s, modern LLM standard**.
* **Mixed precision** computes fast matmuls in `BF16` while keeping **master weights & AdamW states in `FP32`**.
* **Training VRAM rule of thumb:** **`16 bytes × N` + activations** (`7B ≈ 112 GB+` static; `70B ≈ 1.1 TB+` static) — vs only **`2 bytes × N` + KV cache** for `BF16` inference!
* **Top VRAM savers:** Gradient Checkpointing, FlashAttention, and multi-GPU sharding (`ZeRO` / `FSDP`).
