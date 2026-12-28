# 05. Rotary Positional Embeddings (RoPE)

On **Day 2**, you learned two ways to tell a Transformer where each word sits:
* **Sinusoidal PE** (fixed sine/cosine waves added to input)
* **Learnable PE** (lookup table added to input)

→ Refresher: [Day 2 — 02_input_embeddings_and_positional_encoding.md](../02-Complete_Transformer_Architecture/02_input_embeddings_and_positional_encoding.md)

Today, **almost every modern LLM (LLaMA, Mistral, Qwen, Gemma, DeepSeek)** replaced BOTH of those with **RoPE (Rotary Positional Embeddings)**!

---

## 1. The Big Idea: Rotate `Q` and `K` Instead of Adding!

Instead of **adding** a position vector to the input word embedding at Layer 1:
* **RoPE** goes **inside every Attention layer** and **rotates** the **`Q`** and **`K`** vectors by an angle that depends on the token's position!
  * Position `0` → rotate by **`0 × θ`**
  * Position `1` → rotate by **`1 × θ`**
  * Position `2` → rotate by **`2 × θ`**
  * Position `m` → rotate by **`m × θ`**

### Real-World Analogy: Clock Arrows! 🕒
Imagine drawing an arrow on a clock face for every word:
* **The word's meaning** = the arrow's **initial direction & length**.
* **The word's position** = **how many clicks clockwise** you turn that arrow!
  * Token 0: turn 0 clicks
  * Token 1: turn 1 click
  * Token 2: turn 2 clicks

Now when you take the **dot product `Q · K`** in Attention, remember dot product depends on the **angle BETWEEN the two arrows**!
* So `Q` (at position `m`) and `K` (at position `n`) automatically see **only their relative angle: `(m - n) × θ`**!

```
Position 0 (0°) vs Position 1 (90°)   ──► Angle difference = 90°  (distance = 1!)
Position 1 (90°) vs Position 2 (180°) ──► Angle difference = 90°  (EXACT same distance = 1!)
Position 5 (450°) vs Position 6 (540°)──► Angle difference = 90°  (EXACT same distance = 1!)
```

> **Magic result:** Whether `"black"` and `"cat"` appear at positions **`(0, 1)`** or **`(500, 501)`**, their Attention score is **mathematically identical** — because they are **1 word apart!**

---

## 2. Tiny 2D Worked Numerical Example!

Take a simple 2D vector $q = k = [1,\ 0]$ and step angle **$\theta = 90^\circ$** per position.
Recall the 2D rotation formula (rotate counter-clockwise by angle $\alpha$):

$$\begin{bmatrix} x' \\ y' \end{bmatrix} = \begin{bmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix}$$

### Check 1: Tokens at positions `m = 1` and `n = 0` (distance = **`1`**)
* Rotate `q` at `pos = 1` ($90^\circ$): $[1, 0] \to \mathbf{[0, 1]}$
* Rotate `k` at `pos = 0` ($0^\circ$): $[1, 0] \to \mathbf{[1, 0]}$
* **Dot product `q₁ · k₀`:** $0(1) + 1(0) = \mathbf{0}$

### Check 2: Shift BOTH tokens forward by `+1` → positions `m = 2` and `n = 1` (still distance = **`1`**!)
* Rotate `q` at `pos = 2` ($180^\circ$): $[1, 0] \to \mathbf{[-1, 0]}$
* Rotate `k` at `pos = 1` ($90^\circ$): $[1, 0] \to \mathbf{[0, 1]}$
* **Dot product `q₂ · k₁`:** $(-1)(0) + 0(1) = \mathbf{0}$  *(Exact same score!)*

### Check 3: Same position `m = 2, n = 2` (distance = **`0`**)
* `q₂ · k₂` = $(-1)(-1) + 0(0) = \mathbf{1}$ *(same as `q₀ · k₀ = 1`!)*

*(For high-dimensional LLMs like `head_dim = 128`, RoPE simply pairs the numbers into **64 tiny 2D pairs** and rotates each pair at a different speed — just like the clock hands in Sinusoidal PE!)*

---

## 3. Why Modern LLMs Love RoPE

| Feature | Learned Pos Emb (GPT-2/3) | Sinusoidal PE (2017) | **RoPE (LLaMA, Mistral, Qwen)** |
| :--- | :--- | :--- | :--- |
| **Where applied?** | Added to input | Added to input | **Rotates `Q` and `K` inside Attention** |
| **Encodes relative distance `(m-n)`?** | Implicitly (weak) | Partially | **✅ Naturally & mathematically exact!** |
| **Extra trainable parameters?** | Yes (`max_len × d_model`) | `0` | **`0`** |
| **Long-context scaling?** | ❌ Hard limit | Decent | **✅ Very strong** (easy to extend with scaling!) |

---

## Summary Key Points

* **RoPE** encodes position by **rotating `Q` and `K` vectors** in 2D pairs by angle `pos × θ` inside every Attention layer.
* **Relative distance comes free:** `Q_m · K_n` depends only on **`m - n`**, so `"black cat"` scores the same at positions `(1, 2)` and `(500, 501)`!
* **Zero extra parameters** and **great long-context behavior** — the standard in LLaMA, Mistral, Qwen, and Gemma.
