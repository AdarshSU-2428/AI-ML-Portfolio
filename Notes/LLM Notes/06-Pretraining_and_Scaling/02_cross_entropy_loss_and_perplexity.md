# 02. Cross-Entropy Loss & Perplexity Intuition

When a Transformer runs forward on a batch, it outputs **logits** — a raw score for **every single word in the vocabulary** (e.g., `50,257` scores!).

Now we need a **single number** telling us:
> **"How WRONG was the model's prediction? Did it get better after training?"**

That's **Cross-Entropy Loss** (and its super-readable cousin, **Perplexity**)!

---

## 1. Cross-Entropy Loss (Next-Token Prediction)

First, **Softmax** converts the raw logits into probabilities `p` summing to `1.0`.
Then **Cross-Entropy Loss** simply looks at the probability $p_{\text{true}}$ the model assigned to the **EXACT correct next word**, and takes **`-ln(...)`**:

$$\mathcal{L} = -\ln\!\big(p_{\text{true}}\big)$$

*(For a whole sequence of $T$ tokens, we just **average** that loss across all $T$ positions!)*

### Real-World Intuition (With Numbers!)

| Model's Probability on the True Next Word ($p_{\text{true}}$) | Cross-Entropy Loss ($-\ln(p)$) | Meaning |
| :---: | :---: | :--- |
| **`0.99`** (99% sure & right!) | **`0.01`** | Amazing prediction — almost zero penalty! |
| **`0.90`** (90% confident) | **`0.11`** | Very good! |
| **`0.50`** (50/50 coin flip) | **`0.69`** | Unsure |
| **`0.10`** (only 10% chance) | **`2.30`** | Bad prediction |
| **`0.01`** (1% chance — shocked!) | **`4.61`** | Terrible! **Huge penalty** forces big weight update! |
| **`0.0001`** (completely missed!) | **`9.21`** | Massive penalty! |

> **Interview-Critical Sanity Check — Initial Loss at Step 0!**
> * When a brand-new LLM starts with **random weights**, it guesses **uniformly** across the whole vocabulary of size $V$: $p_{\text{true}} \approx \frac{1}{V}$.
> * So the **expected initial loss at step 0** is:
>   $$\mathcal{L}_0 \approx -\ln\!\left(\frac{1}{V}\right) = \ln(V)$$
> * Example for **GPT-2 (`V = 50,257`)**: $\ln(50,257) \approx \mathbf{10.82}$!
> * If your toy model's loss at Step 0 is way above or below $\ln(V)$ (say `2.0` or `50.0`), **you immediately know there's a bug** in initialization or loss masking!

---

## 2. Perplexity (PPL) — Turning Loss Into Plain English!

Raw cross-entropy values like `2.3` vs `3.1` are a bit abstract.
So LLM engineers exponentiate the loss to get **Perplexity**:

$$\text{Perplexity (PPL)} = e^{\mathcal{L}}$$

### What Does Perplexity Actually Mean?
> **Perplexity = the effective number of equally likely next words the model is "confused between"!**

* **Analogy: Multiple-Choice Quiz!**
  * **`PPL = 1`** (`loss = 0.00`): Model knows the **exact 1 right word** with 100% certainty! *(Impossible on real language because multiple words can be valid!)*
  * **`PPL = 2`** (`loss = 0.69`): On average, the model is choosing between **2 equally likely words** (like `"a"` vs `"the"`).
  * **`PPL = 20`** (`loss = 3.00`): Model is confused among **20 options** at each step.
  * **`PPL = 50,257`** (`loss = 10.82`): Pure random guessing across the entire GPT-2 dictionary!

### Lower Loss & Lower Perplexity = Better!
| Stage | Loss ($\mathcal{L}$) | Perplexity ($e^{\mathcal{L}}$) | What Text Looks Like |
| :--- | :---: | :---: | :--- |
| Step 0 (Untrained GPT-2) | `10.82` | `50,257` | Total random word salad |
| Early training | `5.0` | `148.4` | Basic short words, broken grammar |
| Decently trained small LM | `3.5` | `33.1` | Readable English, loose facts |
| Strong pretrained LLM (on clean text) | `1.8 – 2.5` | `6 – 12` | Fluent, coherent, knowledgeable! |

### Important Limitation (Preview of Day 8!)
* **Never compare perplexity across two models with *different tokenizers*!** A larger vocab splits text into fewer, rarer tokens, shifting the token-level loss scale!
* Low perplexity measures **text prediction accuracy**, NOT honesty, instruction-following, or safety (a model can have low PPL and still hallucinate!).

---

## Summary Key Points

* **Cross-entropy loss** $-\ln(p_{\text{true}})$ punishes confident wrong predictions heavily.
* **Step 0 sanity check:** initial loss should always be right around **`ln(vocab_size)`**!
* **Perplexity** $e^{\mathcal{L}}$ tells you **how many words the model is effectively guessing between** (lower = better!).
