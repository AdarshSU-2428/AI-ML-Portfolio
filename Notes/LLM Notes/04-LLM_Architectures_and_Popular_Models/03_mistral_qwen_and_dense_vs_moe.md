# 03. Mistral, Qwen & Dense vs Mixture of Experts (MoE)

Now let's cover two more super-popular modern LLM families (**Mistral** and **Qwen**) and one of the biggest breakthroughs in LLM scaling: **Mixture of Experts (MoE)**!

---

## 1. Mistral (High-Level Design)

**Made by:** Mistral AI (France, 2023+) | **Family:** **Decoder-Only** (follows the LLaMA blueprint!)

What made **Mistral 7B** famous? It punched way above its weight — beating the much larger **LLaMA-2 13B** using smart efficiency tricks:
* **RMSNorm + RoPE + SwiGLU + GQA** (same strong base as LLaMA!).
* **Sliding Window Attention (SWA):** Instead of every token attending to *all* past tokens (`n × n`), each token only attends to the **last `W` tokens** (e.g., `W = 4,096`) inside a single layer!
  * *Magic trick:* Across **32 stacked layers**, Layer 1 sees 4K back, Layer 2 sees 8K back, Layer 3 sees 12K back... giving a **huge effective receptive field** at a fraction of the compute!
* **Mixtral 8×7B:** Mistral popularized open-weight **Mixture of Experts (MoE)** (explained in Section 3 below!).

---

## 2. Qwen (High-Level Design)

**Made by:** Alibaba Cloud (Qwen 1 / 2 / 2.5 / 3) | **Family:** **Decoder-Only**

Why is **Qwen** loved by developers worldwide (especially for coding & non-English languages)?
* **Modern LLaMA-style backbone:** **RMSNorm + RoPE + SwiGLU + GQA**.
* **Huge Multilingual Tokenizer (`~151K` vocab!):** Compresses English, Chinese, Hindi, code, and math into **fewer tokens** → faster & better long-context efficiency!
* **Wide Model Lineup:** Tiny `0.5B` models (run on a phone!) up to giant `72B+` dense and **Qwen MoE** models.
* **Strong Coding & Math:** Trained heavily on high-quality code, reasoning, and multilingual datasets.

---

## 3. Dense Models vs Mixture of Experts (MoE)

This is one of the coolest ideas in modern AI (used in **Mixtral 8×7B, DeepSeek-V3, GPT-4 rumors, Qwen-MoE, Gemini**)!

![Dense Model vs Mixture of Experts](./assets/dense_vs_moe.jpg)

```
DENSE MODEL (e.g., LLaMA-3 8B):
  Token x ──► [ Single Giant FFN — 100% parameters active! ] ──► Output

MIXTURE OF EXPERTS / MoE (e.g., Mixtral 8×7B):
  Token x ──► [ Router picks Top-2 ] ──► [Expert 1 ✅] [Expert 2 💤] [Expert 3 ✅] ... [Expert 8 💤] ──► Output
                                          (Only 2 of 8 experts run = FAST + SMART!)
```

### Real-World Analogy: A Hospital 🏥
* **Dense Model = One Giant "Do-Everything" Doctor:**
  * Every single patient (whether they have a broken bone, toothache, or fever) visits **100% of the doctor's knowledge/brain**.
  * Super thorough — **but slow and expensive!**
* **Mixture of Experts (MoE) = Hospital With a Receptionist + Specialists:**
  * You have **8 specialist doctors** (Orthopedic, Dentist, Heart, Skin, Brain, Eye, ...).
  * A **Receptionist (Router / Gating Network)** looks at your symptoms (the token) and sends you to ONLY the **Top-2 specialists** who know your topic best!
  * The other **6 doctors rest** (consume **zero compute** for this token!).

### How MoE Works Inside a Transformer Block
In a **Dense** Transformer block, there is **1 big FFN**.
In an **MoE** Transformer block, we replace that 1 FFN with:
1. **`E` parallel Expert FFNs** (e.g., 8 experts, each a separate FFN).
2. **A small Router (`nn.Linear(d_model, E) + Softmax`)** that scores every expert for each token and picks the **Top-K** (usually **`K = 2`**) experts!
3. **Weighted sum** of just those 2 active experts' outputs:

```
Token x ──► Router picks Top-2 experts:  Expert 1 (0.7) & Expert 3 (0.3)
             ├──► Expert 1(x) × 0.7
             ├──► Expert 2 (SKIPPED — sleeping!)
             ├──► Expert 3(x) × 0.3
             └──► Expert 4..8 (SKIPPED — sleeping!)
                     │
                     ▼
             Output = 0.7 × Expert1(x) + 0.3 × Expert3(x)
```

### Exact MoE Router Scoring Formula
For a token vector $x$ with $E$ experts and Top-$K$ active experts:

1. **Raw score (logit) per expert** (one simple linear layer):
   $$s = W_{\text{router}}\, x \qquad \text{(shape: } E \text{ scores)}$$
2. **Pick Top-$K$ highest scores & apply Softmax** (so active weights sum to `1.0`):
   $$g = \text{softmax}\big(\text{TopK}(s,\ K)\big)$$
3. **Run ONLY those Top-$K$ experts & take weighted sum:**
   $$\text{MoE}(x) = \sum_{i \in \text{TopK}} g_i \cdot \text{Expert}_i(x)$$

#### Tiny Solved Example (`E = 4`, `Top-K = 2`)
1. Raw router scores: $s = W_{\text{router}}\, x = [0.2,\ \mathbf{3.1},\ -0.5,\ \mathbf{2.4}]$
2. Pick **Top-2**: **Expert 2** (`3.1`) and **Expert 4** (`2.4`) *(Experts 1 & 3 are skipped — zero compute!)*
3. Softmax over just `[3.1, 2.4]`:
   $$g_2 = \frac{e^{3.1}}{e^{3.1} + e^{2.4}} \approx \mathbf{0.67}, \qquad g_4 = \frac{e^{2.4}}{e^{3.1} + e^{2.4}} \approx \mathbf{0.33}$$
   *(Check: `0.67 + 0.33 = 1.00`!)*
4. Final output:
   $$\text{MoE}(x) = 0.67 \cdot \text{Expert}_2(x) + 0.33 \cdot \text{Expert}_4(x)$$

### Real Example: Mixtral 8×7B Numbers!
* **Total parameters:** **`46.7B`** *(all 8 experts stored in memory)*
* **Active parameters per token:** **Only `~12.9B`!** *(only 2 experts run!)*
* **Result:** Almost **4× faster** than a dense 47B model — while matching or beating dense 70B models!

### Dense vs MoE Comparison Table

| Feature | Dense Model | Mixture of Experts (MoE) |
| :--- | :--- | :--- |
| **FFN per block** | 1 big FFN | `E` smaller Expert FFNs + 1 Router |
| **Params used per token** | **100%** of all parameters | Only **Top-K** experts (e.g., 2 of 8 = ~25%) |
| **Speed / Compute per token** | Slower for huge models | **Much faster & cheaper!** |
| **VRAM / Memory to load** | Matches active params | **High!** (ALL experts must sit in memory!) |
| **Training stability** | Simpler | Needs load-balancing loss (so 1 expert isn't overworked!) |
| **Examples** | LLaMA-3 8B / 70B, Mistral 7B | **Mixtral 8×7B**, DeepSeek-V3, Qwen-MoE |

> **Interview-Critical Failure Mode — Expert Collapse & Load-Balancing Loss:**
> * During MoE training, a naive Router quickly discovers a shortcut: keep picking the **same 1–2 experts** over and over while the other experts stop receiving gradients and "die" (**expert collapse** — wasting the whole point of MoE!).
> * To prevent this, MoE adds an **auxiliary load-balancing loss** that gently penalizes uneven routing and encourages tokens to spread fairly across all experts! *(Modern architectures like DeepSeek-V3 even use auxiliary-loss-free dynamic bias adjustments.)*

---

## Summary Key Points

* **Mistral:** Efficient LLaMA-style Decoder-Only using **Sliding Window Attention**, GQA, and pioneering open **MoE (Mixtral)**.
* **Qwen:** LLaMA-style Decoder-Only with a **~151K multilingual tokenizer**, strong coding/math, dense & MoE variants.
* **Dense vs MoE:** Dense runs **100%** of parameters on every token; **MoE** uses a **Router** to activate only the **Top-K specialists** (fast compute, high total memory!).
