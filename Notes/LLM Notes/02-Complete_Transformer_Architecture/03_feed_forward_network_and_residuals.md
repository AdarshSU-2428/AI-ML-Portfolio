# 03. Feed-Forward Network (FFN) & Residual Connections

After **Multi-Head Attention** runs inside a Transformer block, the vectors don't immediately leave the block! They pass through two crucial components:
1. A **Position-wise Feed-Forward Network (FFN)**
2. **Residual (Skip) Connections**

---

## 1. The Feed-Forward Network (FFN)

### Real-World Analogy: Team Meeting → Desk Work 💼
Think of one Transformer block like a workday at an office:
* **Multi-Head Attention = Team Meeting:** Everyone talks to each other and gathers context from teammates (*"Oh, 'it' refers to 'the fox'!"*).
* **Feed-Forward Network (FFN) = Going Back to Your Desk:** Each word sits alone, **no longer talking to other words**, and thinks deeply about what it just learned to transform and store knowledge!

That's why it's called **"position-wise"** — the **exact same small MLP** is applied independently to every single token position!

### Inside the FFN: Expand → Activate → Shrink

It's literally just **2 Linear layers with a non-linearity in between** (you already built this in ANN basics!):

$$\text{FFN}(x) = W_2 \, \big(\text{Activation}(W_1 x + b_1)\big) + b_2$$

```
Input token vector:   x           (d_model, e.g., 512)
                      │
                      ▼  Linear 1 (EXPAND ×4)
Hidden layer:                     (4 × d_model, e.g., 2048)
                      │
                      ▼  Non-linear Activation (ReLU / GELU / SwiGLU)
Activated hidden:                 (2048)
                      │
                      ▼  Linear 2 (SHRINK back)
Output token vector:              (d_model, e.g., 512)
```

### Why Expand to `4 × d_model`?
* The wider hidden layer acts like a **scratchpad / memory bank** where the model can mix features non-linearly and store factual knowledge.
* In fact, research shows that a huge chunk of an LLM's "facts" (like *"Paris is the capital of France"*) live inside the **FFN weights**!
* Without the FFN's non-linearity (`ReLU`, `GELU`), stacking 100 linear layers would just collapse into 1 linear layer!

### Common Activations in FFN
| Model | Activation Used | Note |
| :--- | :--- | :--- |
| Original 2017 Transformer | **ReLU** | Simple `max(0, x)` |
| GPT-2, GPT-3, BERT | **GELU** | Smooth version of ReLU |
| LLaMA, Mistral, Gemma | **SwiGLU** | Modern gated activation (better performance!) |

### Worked Mathematical Example: FFN Step-by-Step
Let's trace **one single token** with tiny numbers:
* `d_model = 2` → expanded to `d_ff = 4` (2× here to keep it short; real models use 4×)
* Input token: **$x = [1, 2]$**
* Activation: **ReLU** (`max(0, z)`)
* Biases: `b_1 = 0`, `b_2 = 0` (for simplicity)

**Step 1 — Expand (`d_model = 2 → 4`):** Compute $z = W_1 x$:
$$W_1 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & -1 \\ -1 & 1 \end{bmatrix}, \quad x = \begin{bmatrix} 1 \\ 2 \end{bmatrix} \implies z = \begin{bmatrix} 1(1)+0(2) \\ 0(1)+1(2) \\ 1(1)-1(2) \\ -1(1)+1(2) \end{bmatrix} = \begin{bmatrix} 1 \\ 2 \\ -1 \\ 1 \end{bmatrix}$$

**Step 2 — Activate (ReLU):** Turn any negative number into `0`:
$$h = \text{ReLU}([1,\ 2,\ -1,\ 1]) = \mathbf{[1,\ 2,\ 0,\ 1]}$$
*(Notice how `-1` gets filtered out to `0` — that non-linearity is what gives the FFN its learning power!)*

**Step 3 — Shrink back (`d_ff = 4 → d_model = 2`):** Compute $\text{FFN}(x) = W_2 h$:
$$W_2 = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & -1 \end{bmatrix}, \quad h = \begin{bmatrix} 1 \\ 2 \\ 0 \\ 1 \end{bmatrix} \implies \text{FFN}(x) = \begin{bmatrix} 1(1)+0(2)+1(0)+0(1) \\ 0(1)+1(2)+0(0)-1(1) \end{bmatrix} = \mathbf{\begin{bmatrix} 1 \\ 1 \end{bmatrix}}$$

* Input shape: `(2)` → Hidden shape: `(4)` → Output shape: **`(2)`** *(matches input!)*

---

## 2. Residual / Skip Connections (`x + Sublayer(x)`)

Imagine stacking **96 Transformer blocks** on top of each other (like GPT-3!).
Without a shortcut, a gradient travelling backward from layer 96 to layer 1 would have to multiply through 96 layers — and would quickly **vanish to zero** (just like deep CNNs before **ResNet**!).

### The Genius Shortcut (Borrowed From ResNet!)
Instead of replacing `x` with `Sublayer(x)`, we **ADD the original `x` right back**:

$$\text{output} = x + \text{Sublayer}(x)$$

```
      ┌─────────────── Direct Skip Highway (+) ───────────────┐
      │                                                       ▼
x ────┴───► [ Attention or FFN Sublayer ] ────────────────► ( + ) ──► x + Sublayer(x)
```

### Real-World Analogy: Editing a Draft With "Track Changes" 📝
* **Without Residual Connection:** Throw away the previous editor's draft and rewrite the whole article from memory every single round. Mistakes compound fast!
* **With Residual Connection:** Keep the original draft intact and let each layer just add **small improvements / edits (`Sublayer(x)`)** on top!

### Why Residual Connections Are Essential
1. **Gradient Highway:** During backpropagation, the derivative of `x + f(x)` contains a **`+ 1`** term — gradients flow straight back to layer 1 without vanishing!
2. **Easy Identity Learning:** If a layer doesn't help much for a token, it can simply output numbers close to `0`, and `x + 0 = x` passes through unharmed.
3. **Shape Requirement:** Because we do `x + Sublayer(x)`, the output shape of every Attention and FFN layer **must match `x` (`d_model`)!**

### Worked Mathematical Example: Forward + Backward (Gradient)

Continuing with our exact numbers above:
* **Original input:** $x = [1,\ 2]$
* **Sublayer output (from FFN):** $\text{FFN}(x) = [1,\ 1]$

**Forward pass (simple addition!):**
$$\text{output} = x + \text{FFN}(x) = [1,\ 2] + [1,\ 1] = \mathbf{[2,\ 3]}$$

**Backward pass (why gradients don't vanish!):**
By the chain rule:
$$\frac{\partial \text{output}}{\partial x} = \frac{\partial (x + f(x))}{\partial x} = \mathbf{1} + \frac{\partial f(x)}{\partial x}$$

Suppose a deep layer's gradient is tiny: $\frac{\partial f(x)}{\partial x} = 0.01$:
* ❌ **Without residual:** Gradient shrinks by **`× 0.01`**. Across 50 layers: $0.01^{50} \approx \mathbf{0}$ (completely dead!).
* ✅ **With residual:** Gradient becomes **`1 + 0.01 = 1.01`** — the **`+ 1`** carries the signal cleanly all the way back to Layer 1!

---

## Summary Key Points

* **FFN = "Thinking alone at your desk"** after Attention's "team meeting".
* **FFN shape flow:** `d_model → 4 × d_model (expand) → Activation (ReLU/GELU/SwiGLU) → d_model (shrink)`.
* **Residual Connection (`x + Sublayer(x)`):** A skip highway borrowed from ResNet that stops vanishing gradients and lets deep 100-layer Transformers train smoothly.
