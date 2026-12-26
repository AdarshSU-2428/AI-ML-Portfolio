# 04. Layer Normalization, RMSNorm & Pre-Norm vs Post-Norm

When numbers pass through dozens of Attention layers, FFN layers, and residual additions, their values can easily grow **way too huge** (`+5000`) or **shrink way too tiny** (`0.0001`).

**Normalization** keeps every token's numbers nicely balanced and well-behaved so training stays fast and stable!

---

## 1. Layer Normalization (LayerNorm) — Connected to DL!

In CNNs (Deep Learning), you probably learned **Batch Normalization** (normalizes each feature across a *batch of images*).

**Why doesn't BatchNorm work well for LLMs?**
* Sentences have **different lengths** (padded tokens mess up batch averages!).
* During text generation, batch size can be just **`1`** (one user chatting at a time!).

So Transformers use **Layer Normalization (LayerNorm)** instead:
> **Normalize every single token vector independently across its own `d_model` features!**

```
BatchNorm (CNNs):   looks DOWN a column (across different examples in a batch)
LayerNorm (LLMs):   looks ACROSS a row  (inside ONE single token's d_model numbers)
```

### The Formula (Super Familiar!)
For a single token vector $x = [x_1, x_2, \dots, x_d]$:
1. Compute the **mean** $\mu$ and **variance** $\sigma^2$ across its own `d_model` values.
2. Normalize to mean `0` and std `1`.
3. Scale & shift using two learnable parameters **$\gamma$** (gamma) and **$\beta$** (beta):

$$\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

* **Real-World Analogy:** Converting everyone's exam scores from different teachers (one grades out of 20, another out of 500) onto the **same fair 0–100 scale**!

### Worked Mathematical Example: LayerNorm
Suppose one token has **`d_model = 4`** values: **$x = [2,\ 4,\ 6,\ 8]$**
Assume default learned parameters **$\gamma = [1, 1, 1, 1]$**, **$\beta = [0, 0, 0, 0]$**, and tiny $\epsilon \approx 0$.

1. **Mean ($\mu$):**
   $$\mu = \frac{2 + 4 + 6 + 8}{4} = \frac{20}{4} = \mathbf{5}$$
2. **Subtract mean ($x - \mu$):**
   $$x - \mu = [2-5,\ 4-5,\ 6-5,\ 8-5] = \mathbf{[-3,\ -1,\ 1,\ 3]}$$
3. **Variance ($\sigma^2$):**
   $$\sigma^2 = \frac{(-3)^2 + (-1)^2 + 1^2 + 3^2}{4} = \frac{9 + 1 + 1 + 9}{4} = \frac{20}{4} = \mathbf{5}$$
4. **Standard deviation ($\sigma$):**
   $$\sigma = \sqrt{5} \approx \mathbf{2.236}$$
5. **Divide by $\sigma$:**
   $$\text{LayerNorm}(x) = \left[\frac{-3}{2.236},\ \frac{-1}{2.236},\ \frac{1}{2.236},\ \frac{3}{2.236}\right] \approx \mathbf{[-1.342,\ -0.447,\ 0.447,\ 1.342]}$$

✅ **Quick check:** Mean is **`0.000`** and variance is $\frac{1.80+0.20+0.20+1.80}{4} = \mathbf{1.000}$!

---

## 2. RMSNorm (Root Mean Square Normalization)

In modern LLMs (**LLaMA 1/2/3, Mistral, Gemma, Qwen**), researchers noticed something cool:
> *"Do we really need to subtract the mean $\mu$ and add $\beta$? What if we just divide by the vector's size (RMS)?"*

That simpler version is **RMSNorm**:

$$\text{RMSNorm}(x) = \gamma \odot \frac{x}{\text{RMS}(x)}, \qquad \text{where } \text{RMS}(x) = \sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}$$

### Worked Mathematical Example: RMSNorm (Same Vector!)
Let's run **RMSNorm** on the **exact same token** **$x = [2,\ 4,\ 6,\ 8]$** (with $\gamma = [1, 1, 1, 1]$ and $\epsilon \approx 0$):

1. **Square every element:**
   $$x^2 = [2^2,\ 4^2,\ 6^2,\ 8^2] = [4,\ 16,\ 36,\ 64]$$
2. **Mean of squares:**
   $$\frac{4 + 16 + 36 + 64}{4} = \frac{120}{4} = \mathbf{30}$$
3. **Square root (RMS):**
   $$\text{RMS}(x) = \sqrt{30} \approx \mathbf{5.477}$$
4. **Divide each element by RMS:**
   $$\text{RMSNorm}(x) = \left[\frac{2}{5.477},\ \frac{4}{5.477},\ \frac{6}{5.477},\ \frac{8}{5.477}\right] \approx \mathbf{[0.365,\ 0.730,\ 1.095,\ 1.461]}$$

✅ **Notice the difference from LayerNorm:**
* **LayerNorm** gave `[-1.342, -0.447, 0.447, 1.342]` (shifted so **mean = 0**, variance = 1).
* **RMSNorm** gave `[0.365, 0.730, 1.095, 1.461]` (skipped subtracting the mean — just scaled so **mean of squares = 1**!). Fewer operations = **faster GPU training & inference**!

### LayerNorm vs RMSNorm

| Feature | LayerNorm | RMSNorm |
| :--- | :--- | :--- |
| **Subtracts mean ($\mu$)?** | ✅ Yes | ❌ No |
| **Uses shift parameter ($\beta$)?** | ✅ Yes | ❌ No |
| **Uses scale parameter ($\gamma$)?** | ✅ Yes | ✅ Yes |
| **Speed & Compute** | Slightly slower | **Faster & simpler** (fewer ops!) |
| **Accuracy / Quality** | Great | **Virtually identical!** |
| **Used in** | 2017 Transformer, BERT, GPT-2/3 | **LLaMA, Mistral, Gemma, Qwen** |

---

## 3. Pre-Norm vs Post-Norm (Where Do We Put the Norm?)

There are two places to put LayerNorm/RMSNorm around a sublayer (Attention or FFN):

### Post-Norm (Original 2017 Transformer)
Normalize **after** the residual addition:
$$x_{\text{out}} = \text{Norm}\big(x + \text{Sublayer}(x)\big)$$
* **Problem:** Every single gradient coming back through the skip connection gets squeezed through `Norm`! For very deep models (24+ layers), training becomes unstable and needs very careful learning-rate warmup.

### Pre-Norm (Modern LLMs!)
Normalize **before** the sublayer — leaving the residual skip connection **completely untouched**:
$$x_{\text{out}} = x + \text{Sublayer}\big(\text{Norm}(x)\big)$$
* **Big Win:** The residual connection becomes a **100% clean, uninterrupted highway** for gradients from layer 96 all the way back to layer 1!
* **Trade-off:** Needs one final `Norm` right after the last Transformer block before the output layer.

![Post-Norm vs Pre-Norm in Transformers](./assets/pre_norm_vs_post_norm.jpg)

### Worked Mathematical Example: Post-Norm vs Pre-Norm

Use the **exact same input vector** **$x = [2,\ 4,\ 6,\ 8]$** and a tiny toy sublayer **$\text{Sublayer}(v) = 2v$** (just doubles every number), with $\gamma = 1, \beta = 0$:

#### 1. Post-Norm: $\text{LayerNorm}(x + \text{Sublayer}(x))$
1. **Sublayer first:** $\text{Sublayer}(x) = 2 \cdot [2, 4, 6, 8] = [4,\ 8,\ 12,\ 16]$
2. **Add residual:** $x + \text{Sublayer}(x) = [2, 4, 6, 8] + [4, 8, 12, 16] = [6,\ 12,\ 18,\ 24]$
3. **LayerNorm the sum:**
   * Mean $\mu = \frac{6 + 12 + 18 + 24}{4} = 15$
   * Deviations: $[-9,\ -3,\ 3,\ 9]$
   * Variance $\sigma^2 = \frac{81 + 9 + 9 + 81}{4} = 45 \implies \sigma = \sqrt{45} \approx 6.708$
   * Output: $\mathbf{[-1.342,\ -0.447,\ 0.447,\ 1.342]}$

*(Notice the **entire original `x`** got squeezed and rescaled by `LayerNorm` — during backprop, every layer forces the gradient through `LayerNorm`, which can destabilize deep models!)*

#### 2. Pre-Norm: $x + \text{Sublayer}(\text{LayerNorm}(x))$
1. **LayerNorm first:** *(same result we already computed in Section 1!)*
   $$\text{LayerNorm}([2, 4, 6, 8]) \approx [-1.342,\ -0.447,\ 0.447,\ 1.342]$$
2. **Sublayer on normalized `x`:**
   $$\text{Sublayer}(\text{norm\_x}) = 2 \cdot [-1.342,\ -0.447,\ 0.447,\ 1.342] = [-2.684,\ -0.894,\ 0.894,\ 2.684]$$
3. **Add original `x` back untouched:**
   $$[2,\ 4,\ 6,\ 8] + [-2.684,\ -0.894,\ 0.894,\ 2.684] = \mathbf{[-0.684,\ 3.106,\ 6.894,\ 10.684]}$$

*(Notice the huge difference: **`x` stayed completely untouched** on the skip path! During backprop, $\frac{\partial x_{\text{out}}}{\partial x} = \mathbf{1} + \frac{\partial}{\partial x}\text{Sublayer}(\text{Norm}(x))$ — that clean **`+ 1`** keeps gradients flowing smoothly through 96+ layers!)*

---

## Summary Key Points

* **LayerNorm:** Normalizes each token independently across its own `d_model` features (no batch dependence!).
* **RMSNorm:** Drops mean-centering and $\beta$ — faster, simpler, equally strong (standard in LLaMA/Mistral/Gemma).
* **Pre-Norm vs Post-Norm:** Modern LLMs almost universally use **Pre-Norm** (`x + Sublayer(Norm(x))`) because it keeps the residual gradient highway completely clean!
