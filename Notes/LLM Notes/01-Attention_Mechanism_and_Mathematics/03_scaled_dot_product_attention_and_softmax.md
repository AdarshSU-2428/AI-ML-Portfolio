# 03. Scaled Dot-Product Attention & Softmax

In Note 02, we turned our input sentence into three matrices: **$Q$**, **$K$**, and **$V$**.

Now let's answer the big question:
> **How do we actually compute the final Attention output from $Q$, $K$, and $V$?**

The famous formula from *"Attention Is All You Need"* is:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Don't let the formula intimidate you! It is literally **just 4 tiny steps** that you can do on a napkin.

![Scaled Dot-Product Attention Flowchart](./assets/scaled_dot_product_attention.jpg)

---

## 1. Step 1: Attention Scores ($QK^T$) — Measuring Similarity

First, we want to know: **"How strongly does each word's Query match every other word's Key?"**

In ML/DL, the simplest way to measure similarity between two vectors is the **dot product** ($a \cdot b$):
* **Point in the same direction** (great match) → **large positive score**!
* **Unrelated / perpendicular** → score near **0**.
* **Opposite direction** → **negative score**.

### Real-World Analogy: Matching Interests
Suppose two people have 2 interests: `[Coding, Cricket]`:
* You (`Q`): `[1, 0]` (loves coding)
* Friend A (`K`): `[1, 0]` (loves coding) → Dot product = `1×1 + 0×0 = 1` (great match!)
* Friend B (`K`): `[0, 1]` (only cricket) → Dot product = `1×0 + 0×1 = 0` (no match!)

When we compute **$QK^T$**, we do this dot product for **every pair of words at once**:
* Shape: $(n, d_k) \times (d_k, n) = \mathbf{(n, n)}$
* That $(n, n)$ grid is the **Attention Score Matrix**!
  * Row $i$, Column $j$ = *"How much should word $i$ pay attention to word $j$?"*

---

## 2. Step 2: Scaling ($\div \sqrt{d_k}$) — Why Do We Divide?

This is a **very common interview question!** Why not just put $QK^T$ straight into Softmax?

**The Problem:** When the dimension $d_k$ is large (e.g., $d_k = 64$ or $512$), dot products add up *many* numbers together, so the raw scores become **huge** (like `+50` or `-40`).

And remember what **Softmax** does to huge numbers!

```
Raw scores = [ 1,  2,  3 ]       ──► Softmax ──► [ 0.09,  0.24,  0.67 ]  (Healthy, smooth!)
Raw scores = [ 10, 20, 30 ]      ──► Softmax ──► [ 0.0000, 0.00005, 0.99995 ] (Saturated!)
```

When Softmax outputs `[0.0000, 0.00005, 0.99995]`:
1. The model puts **100% blind focus** on one word and ignores everything else.
2. **Vanishing Gradients!** The slope (derivative) of Softmax becomes nearly **zero**, so backpropagation gets stuck and the model **stops learning**!

### The Simple Fix: Divide by $\sqrt{d_k}$
Statistically, if elements of $Q$ and $K$ have mean `0` and variance `1`, their dot product has variance **$d_k$**. Dividing by **$\sqrt{d_k}$** brings the variance right back down to **`1`**, keeping scores in a nice, safe range for Softmax!

* **Real-World Analogy:** Turning down a loudspeaker volume knob from `100` to `10` so your speakers don't clip and distort the music.

---

## 3. Step 3: Softmax — Turning Scores Into Attention Weights

After scaling, scores can still be any real numbers (like `-1.2`, `0.5`, `3.4`). They are hard to interpret as percentages.

So we apply **Softmax row-by-row**:

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

This turns every row into **Attention Weights**:
* Every weight is between **0 and 1**.
* Every row **sums to exactly 1.0 (100%)**!

Think of a row of Attention Weights as a **pie chart of focus**:
> When reading the word `"it"` in *"The cat sat on the mat because it was tired"*:
> * `cat`: **70%** focus (`0.70`)
> * `tired`: **20%** focus (`0.20`)
> * `mat`: **5%** focus (`0.05`)
> * all other words: **5%** focus (`0.05`)
> * **Total = 100% (`1.00`)**

---

## 4. Step 4: Weighted Sum With $V$ — Getting the Final Output

Now we multiply the **Attention Weights matrix** $(n, n)$ by the **Value matrix $V$** $(n, d_v)$:

$$\text{Output} = \text{Attention Weights} \times V$$

* Shape: $(n, n) \times (n, d_v) = \mathbf{(n, d_v)}$

What does this produce for word $i$?
A **blend (weighted average)** of all words' Value vectors, where the most relevant words contribute the most!

* **Real-World Analogy (Fruit Smoothie):**
  * Suppose your attention weights say: `70% Mango + 20% Banana + 10% Milk`.
  * You blend those ingredients (the **Value vectors**) together.
  * The final glass of smoothie is the **contextualized output vector** for that word!

---

## 5. Complete Numerical Walkthrough (Continuing Note 02)

Using our exact matrices from **`["Cats", "chase", "mice"]`** ($n = 3, d_k = 2, d_v = 2$):

```
Q = [ 2, 1 ]      K = [ 1, 2 ]      V = [ 1, 1 ]
    [ 0, 4 ]          [ 2, 2 ]          [ 2, 2 ]
    [ 1, 2 ]          [ 2, 2 ]          [ 2, 1 ]
```

### Step 1: Compute $QK^T$ (shape `3 × 3`)
* Row 1 (`Cats`, `[2, 1]`) vs all Keys:
  * vs `Cats` `[1, 2]`: $2(1) + 1(2) = \mathbf{4}$
  * vs `chase` `[2, 2]`: $2(2) + 1(2) = \mathbf{6}$
  * vs `mice` `[2, 2]`: $2(2) + 1(2) = \mathbf{6}$
* Row 2 (`chase`, `[0, 4]`) vs all Keys: `[8, 8, 8]`
* Row 3 (`mice`, `[1, 2]`) vs all Keys: `[5, 6, 6]`

```
Scores = QK^T =
        Cats  chase  mice
Cats   [  4,    6,    6  ]
chase  [  8,    8,    8  ]
mice   [  5,    6,    6  ]
```

### Step 2: Divide by $\sqrt{d_k} = \sqrt{2} \approx 1.414$

```
Scaled Scores =
        Cats  chase  mice
Cats   [ 2.83, 4.24, 4.24 ]
chase  [ 5.66, 5.66, 5.66 ]
mice   [ 3.54, 4.24, 4.24 ]
```

### Step 3: Apply Softmax to each row (sums to `1.00`)
* Row 1 (`Cats`): $[e^{2.83}, e^{4.24}, e^{4.24}] \approx [16.95, 69.41, 69.41]$ → Sum $= 155.77$
  * Weights $\approx$ **`[0.11, 0.445, 0.445]`**
* Row 2 (`chase`): all equal → **`[0.333, 0.333, 0.333]`**
* Row 3 (`mice`): $[e^{3.54}, e^{4.24}, e^{4.24}] \approx [34.47, 69.41, 69.41]$ → Sum $= 173.29$
  * Weights $\approx$ **`[0.20, 0.40, 0.40]`**

```
Attention Weights (each row = 100%):
        Cats   chase  mice
Cats   [ 0.11, 0.445, 0.445 ]  (sum = 1.00)
chase  [ 0.33, 0.33,  0.33  ]  (sum = 1.00)
mice   [ 0.20, 0.40,  0.40  ]  (sum = 1.00)
```

### Step 4: Multiply Weights × $V$ (shape `3 × 2`)
For **`Cats`**:
$$0.11 \cdot [1, 1] + 0.445 \cdot [2, 2] + 0.445 \cdot [2, 1] = [1.89,\ 1.445]$$

That new vector **`[1.89, 1.445]`** is no longer just the isolated word `"Cats"` — it is a **context-aware vector** enriched with information from `"chase"` and `"mice"`!

---

## 6. Tensor Shape Tracker (Quick Reference)

| Step | Operation | Output Shape |
| :--- | :--- | :--- |
| Input | $Q, K, V$ | $Q:(n, d_k),\ K:(n, d_k),\ V:(n, d_v)$ |
| 1 | $QK^T$ | $(n, n)$ |
| 2 | $QK^T / \sqrt{d_k}$ | $(n, n)$ |
| 3 | $\text{softmax}(\dots)$ | $(n, n)$ — every row sums to 1 |
| 4 | $\text{Weights} \times V$ | $(n, d_v)$ |

> **Interview-Critical Complexity Point:**
> * Computing $QK^T$ multiplies `(n, d_k) @ (d_k, n)` → **$O(n^2 d)$ FLOPs (compute)** and stores an **`(n, n)`** score matrix → **$O(n^2)$ memory** per head!
> * That quadratic $n^2$ growth is why doubling sequence length **4×** attention memory & compute (the core reason FlashAttention & sliding-window attention exist).

---

## Summary Key Points

* **Dot Product ($QK^T$):** Measures similarity between every word's Query and every word's Key.
* **Scaling ($\div \sqrt{d_k}$):** Prevents large dot products from pushing Softmax into flat regions (stops vanishing gradients!).
* **Softmax:** Converts raw scores into clean attention probabilities between `0` and `1` (each row sums to `1`).
* **Weighted Sum ($\times V$):** Mixes Value vectors according to attention weights to produce rich, context-aware word vectors.
