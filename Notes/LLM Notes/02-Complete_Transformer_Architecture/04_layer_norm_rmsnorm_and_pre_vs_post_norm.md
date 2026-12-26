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

---

## 2. RMSNorm (Root Mean Square Normalization)

In modern LLMs (**LLaMA 1/2/3, Mistral, Gemma, Qwen**), researchers noticed something cool:
> *"Do we really need to subtract the mean $\mu$ and add $\beta$? What if we just divide by the vector's size (RMS)?"*

That simpler version is **RMSNorm**:

$$\text{RMSNorm}(x) = \gamma \odot \frac{x}{\text{RMS}(x)}, \qquad \text{where } \text{RMS}(x) = \sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}$$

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

---

## Summary Key Points

* **LayerNorm:** Normalizes each token independently across its own `d_model` features (no batch dependence!).
* **RMSNorm:** Drops mean-centering and $\beta$ — faster, simpler, equally strong (standard in LLaMA/Mistral/Gemma).
* **Pre-Norm vs Post-Norm:** Modern LLMs almost universally use **Pre-Norm** (`x + Sublayer(Norm(x))`) because it keeps the residual gradient highway completely clean!
