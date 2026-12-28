# 02. LLaMA & T5 Architectures

In Note 01, you saw the two classic ancestors: **BERT** (Encoder-Only) and **GPT** (Decoder-Only).

Now let's look at:
1. **LLaMA (Meta)** — the **modern upgraded Decoder-Only blueprint** used by almost every open-weight LLM today!
2. **T5 (Google)** — the most famous **Encoder–Decoder** LLM!

---

## 1. LLaMA Architecture (The Modern Open-Weight Blueprint!)

**Release:** Meta AI (LLaMA-1: 2023, LLaMA-2: 2023, LLaMA-3: 2024) | **Family:** **Decoder-Only**

Think of **LLaMA** as **GPT-2/3 upgraded with 4 modern engineering wins**:

![LLaMA Architecture](./assets/llama_architecture.jpg)

```
               Next Token Probabilities
                          ▲
               [ Linear Head + Softmax ]
                          ▲
                   [ Final RMSNorm ]
                          ▲
    ┌─────────────────────────────────────────────┐
    │      N × Modern LLaMA Decoder Block         │
    │                                             │
    │   x ──► RMSNorm ──► GQA (+ RoPE!) ──► (+)   │  ◄── Causal Mask!
    │   x ──► RMSNorm ──► SwiGLU FFN    ──► (+)   │
    │                                             │
    │  • LLaMA-3 (8B):  32 layers, d=4096, 32 Q   │
    │                   heads / 8 KV heads        │
    └─────────────────────▲───────────────────────┘
                          │
         Token Embeddings ONLY (NO pos emb added here — RoPE is inside Q & K!)
                          ▲
        Input IDs  (LLaMA-3: Byte-Level BPE, 128,256 vocab)
```

### The 4 Upgrades That Made LLaMA Beat Much Larger Older Models!

| Upgrade | Old GPT-2 / GPT-3 | Modern LLaMA (1/2/3) | Why It's Better (Simple Words) |
| :--- | :--- | :--- | :--- |
| **1. Normalization** | LayerNorm | **RMSNorm** *(Pre-Norm)* | Drops mean-centering & $\beta$ → **faster, equally accurate** ([Day 2 Note 04](../02-Complete_Transformer_Architecture/04_layer_norm_rmsnorm_and_pre_vs_post_norm.md)) |
| **2. Position Info** | Learned Positional Embedding added at input | **RoPE (Rotary Positional Embeddings)** inside Attention (`Q, K`) | Captures *relative distance* naturally & extends to long contexts! *(Note 05 today!)* |
| **3. FFN Activation** | `GELU` (2 matrices) | **SwiGLU** (3 matrices, gated) | Learns sharper, richer patterns for the same compute budget |
| **4. Attention Heads** | MHA (every Q has its own K, V) | **GQA (Grouped Query Attention)** *(LLaMA-2 70B & all LLaMA-3)* | Multiple Q heads share K, V → **way smaller KV cache & faster generation!** *(Note 04 today!)* |

> **Fun fact:** Notice LLaMA **does NOT add positional embeddings** to the input tokens at the bottom! Position information enters **inside every Attention layer** via **RoPE**!

### Quick Deep Dive: What Is SwiGLU? (Why Modern LLMs Replaced GELU!)

Remember the standard FFN from [Day 2 — Note 03](../02-Complete_Transformer_Architecture/03_feed_forward_network_and_residuals.md)? It had **2 linear layers**:
$$\text{Standard FFN}(x) = W_2\,\big(\text{GELU}(W_1 x)\big)$$

**SwiGLU** (*Swish-Gated Linear Unit*) upgrades that with **3 linear layers** and a **smart gate (`⊙`)**:
$$\text{SwiGLU}(x) = W_{\text{down}}\Big(\underbrace{\text{Swish}(W_{\text{gate}}\, x)}_{\text{Smart Valve / Gate}} \;\odot\; \underbrace{(W_{\text{up}}\, x)}_{\text{Signal}}\Big)$$

```
x (d_model) ─┬─► W_gate (d_model → d_ff) ─► Swish ─┐
             │                                     ├──► ( ⊙ ) ─► W_down (d_ff → d_model) ─► Output (d_model)
             └─► W_up   (d_model → d_ff) ──────────┘
```

* **`W_up`** projects `x` **up** to the wider hidden size (`d_ff`).
* **`W_gate`** also projects **up** (`d_ff`), then **`Swish`** acts as the smart valve.
* **`W_down`** projects the gated result **down** back to `d_model` (just like `fc2` in a standard FFN!) so it can be added to the residual skip connection (`x + SwiGLU(x)`).

* **What is Swish (SiLU)?** Simply $\text{Swish}(z) = z \cdot \sigma(z)$ — a smooth, slightly negative-allowing cousin of ReLU/GELU!
* **Real-World Analogy — A Smart Water Valve 🚰:**
  * `W_up(x)` is the **information (water)** flowing through.
  * `Swish(W_gate(x))` is a **smart valve** that learns to open wide for useful features and turn down near `0` for noisy ones!
  * Multiplying them element-wise (`⊙`) gives **much sharper, richer feature control** than plain ReLU/GELU!
* **Tiny Worked Example:**
  * Suppose `W_up(x) = [10, 8]` (two features) and `Swish(W_gate(x)) = [0.9, 0.05]` (gate says: *"Keep feature 1, almost mute feature 2!"*).
  * Gated result: `[10 × 0.9, 8 × 0.05]` = **`[9.0, 0.4]`**!
* **Parameter Count Tip:** Because SwiGLU uses **3 matrices instead of 2**, models usually set hidden size to **`≈ 8/3 × d_model` (~2.67×)** instead of `4×` — keeping **total parameters roughly the same** while boosting model quality!

### Real-World Model Sizes (LLaMA-3 Family)
* **LLaMA-3 8B:** Fits on a single consumer GPU (e.g., RTX 4090 or quantized on a laptop!)
* **LLaMA-3 70B:** Powerful enterprise model competing with giant closed models
* **LLaMA-3.1 405B:** Frontier-scale open-weight model (`128K` context window!)

---

## 2. T5 Architecture ("Text-to-Text Transfer Transformer")

**Release:** Google (2019) | **Family:** **Encoder–Decoder** | **Tokenizer:** SentencePiece Unigram (`32,128` vocab)

### Big Idea: "EVERY NLP Task Is Just Text In → Text Out!"
Before T5, people used different output heads for classification, translation, and summarization. T5 said: **just add a short instruction prefix and always output text!**

```
Translation:     "translate English to Hindi: Hello"    ──► [ T5 ] ──► "नमस्ते"
Summarization:   "summarize: <long news article>"       ──► [ T5 ] ──► "<short 1-line summary>"
Sentiment:       "sst2 sentence: This movie is great!"  ──► [ T5 ] ──► "positive"
Q&A:             "question: Capital of India? context:" ──► [ T5 ] ──► "New Delhi"
```

### T5 Architecture Flow
T5 keeps the **full classic 2017 Encoder–Decoder structure** (see [Day 2 — 01_transformer_overview_and_architectures.md](../02-Complete_Transformer_Architecture/01_transformer_overview_and_architectures.md)):

![T5 Architecture](./assets/t5_architecture.jpg)

```
Source Text ("translate English to French: Hello")
       │
       ▼
  ┌─────────────────────┐
  │   T5 Encoder × N    │  (Bidirectional Self-Attention + Relative Position Bias + FFN)
  └──────────┬──────────┘
             │  K, V (Memory)
             ▼
  ┌─────────────────────┐
  │   T5 Decoder × N    │  (Masked Self-Attn → Cross-Attention → FFN)
  └──────────┬──────────┘
             ▼
       Linear + Softmax ──► "Bonjour"
```

### 3 Notable T5 Design Details
1. **Relative Position Bias** (instead of sinusoidal PE) — adds a tiny learned bias directly to attention scores based on distance between words!
2. **RMSNorm-style LayerNorm** (no bias terms, simpler & cleaner).
3. **Training Objective (Span Corruption):** Instead of hiding 1 word like BERT, T5 hides **chunks (spans) of consecutive words** with sentinel tokens (`<extra_id_0>`) and trains the Decoder to generate the missing chunks!
   * Input: `"Thank you <extra_id_0> me to your party."`
   * Target: `"<extra_id_0> for inviting"`

---

## Summary Key Points

* **LLaMA** = Upgraded Decoder-Only GPT using **RMSNorm + RoPE + GQA + SwiGLU** — the standard template for modern open-weight LLMs.
* **T5** = Classic **Encoder–Decoder** using SentencePiece, treating **every task as text-in → text-out**, trained with **span corruption**.
