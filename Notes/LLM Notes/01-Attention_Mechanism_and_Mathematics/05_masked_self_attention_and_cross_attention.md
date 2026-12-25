# 05. Masked Self-Attention & Cross-Attention

So far, we learned **Self-Attention**, where every word can see **every other word** in the sentence (both *past* words and *future* words).

That works great when **reading** a finished sentence (like BERT).
**WAIT — what happens when an LLM like ChatGPT is *generating* a sentence word by word?**

---

## 1. Masked Self-Attention & Causal Masking (No Cheating!)

### The Problem: Looking Into the Future Is Cheating!
During training, we give the model a complete sentence:
> **`"I love deep learning"`**

And we ask it to predict the **next word** at every position:
* Given `"I"` → predict `"love"`
* Given `"I love"` → predict `"deep"`
* Given `"I love deep"` → predict `"learning"`

If we used normal (unmasked) self-attention, the token `"I"` could peek ahead and **literally read the word `"love"` right next to it!**

* **Real-World Analogy:** Studying for an exam with the **answer key uncovered directly beside every question**. You'd score 100% in practice, learn *nothing*, and fail completely on the real exam (where future words haven't been generated yet!).

### The Solution: Causal Masking
**Causal masking** blocks every token from seeing **future tokens** (tokens to its right). Each token can **only** see itself and tokens to its **left (past)**:

```
Token "I"        can see:  [ "I" ]                           (cannot see "love", "deep", "learning")
Token "love"     can see:  [ "I", "love" ]                   (cannot see "deep", "learning")
Token "deep"     can see:  [ "I", "love", "deep" ]           (cannot see "learning")
Token "learning" can see:  [ "I", "love", "deep", "learning" ]
```

### How Do We Block Future Tokens in Math? (Why **$-\infty$** and NOT `0`?)

This is another classic beginner trap — pay close attention!

We add an **upper-triangular Mask Matrix $M$** *right after scaling and right before Softmax*:

```
Raw Scaled Scores (4 × 4)      +      Causal Mask M              =      Masked Scores
   I    love  deep  learn              I   love  deep  learn             I     love  deep  learn
[ 1.2,  0.8,  0.5,  0.2 ]           [  0,  -∞,   -∞,   -∞ ]           [ 1.2,  -∞,   -∞,   -∞ ]
[ 0.9,  1.5,  0.7,  0.4 ]     +     [  0,   0,   -∞,   -∞ ]     =     [ 0.9,  1.5,  -∞,   -∞ ]
[ 0.3,  1.1,  1.8,  0.9 ]           [  0,   0,    0,   -∞ ]           [ 0.3,  1.1,  1.8,  -∞ ]
[ 0.6,  0.5,  1.0,  2.0 ]           [  0,   0,    0,    0 ]           [ 0.6,  0.5,  1.0,  2.0 ]
```

Now apply **Softmax**! Remember: **$e^0 = 1$**, while **$e^{-\infty} = 0$**!

* ❌ **If you put `0` in the mask:** Softmax computes $e^0 = 1$ → the future token would STILL get a **non-zero probability** (the model would still peek!).
* ✅ **If you put **$-\infty$** in the mask:** Softmax computes $e^{-\infty} = \mathbf{0.000}$ → the future token gets **EXACTLY 0% attention**, and the remaining allowed tokens cleanly sum to **100%**!

```
After Softmax (Causal Attention Weights):
             I     love   deep   learn
I         [ 1.00,  0.00,  0.00,  0.00 ]   ◄── 100% on itself
love      [ 0.35,  0.65,  0.00,  0.00 ]   ◄── only past + self (sum = 1.00)
deep      [ 0.13,  0.29,  0.58,  0.00 ]   ◄── only past + self (sum = 1.00)
learning  [ 0.13,  0.12,  0.20,  0.55 ]   ◄── sees entire sentence (sum = 1.00)
```

![Causal Masking Diagram](./assets/causal_masking.jpg)

> **In PyTorch:** We typically use `-1e9` or `float('-inf')` with `torch.triu(..., diagonal=1)` (upper triangle above the diagonal).

The updated formula is simply:

$$\text{MaskedAttention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V$$

*(GPT, Gemini, LLaMA, and Claude all use **Masked (Causal) Self-Attention**!)*

---

## 2. Cross-Attention (Connecting Two Different Sequences)

In **Self-Attention**, $Q$, $K$, and $V$ all come from the **same sentence**.

In **Cross-Attention**, $Q$ comes from **one sequence**, while $K$ and $V$ come from a **different sequence**!

```
Sequence B (e.g., Decoder / Hindi output) ──►  Q  (Query: "What word should I write next?")
                                                    \
                                                     ├──► Scaled Dot-Product Attention ──► Output
                                                    /
Sequence A (e.g., Encoder / English input) ──► K, V (Keys & Values: "Source information to pull from")
```

### Real-World Analogies for Cross-Attention:
1. **Language Translation (English → Hindi):**
   * **Encoder** reads the English sentence: *"The cat is sleeping."* → provides **`K` and `V`**.
   * **Decoder** is currently writing Hindi: *"बिल्ली ..."* → sends **`Q`** asking *"What English word should I translate next?"*.
   * Cross-Attention points strongly to **`"is sleeping"`** and brings its **`V`** over!
2. **Answering a Question From a Textbook:**
   * Your **question** = **`Q`** (Decoder)
   * The **textbook page** = **`K` and `V`** (Encoder)
   * Cross-Attention matches your question to the exact paragraph in the textbook and pulls out the answer!

---

## 3. Comparison Table: All 3 Types of Attention

| Type | Where Q Comes From | Where K & V Come From | Sees Future? | Used In |
| :--- | :--- | :--- | :---: | :--- |
| **Self-Attention** | Same sentence ($X$) | Same sentence ($X$) | ✅ Yes (all words) | Transformer **Encoder** (e.g., BERT) |
| **Masked Self-Attention** | Same sentence ($X$) | Same sentence ($X$) | ❌ No ($-\infty$ mask) | Transformer **Decoder** / LLMs (GPT, LLaMA, Claude) |
| **Cross-Attention** | Target / Decoder ($Y$) | Source / Encoder ($X$) | ✅ Sees full source | **Encoder–Decoder** models (T5, Translation, Whisper) |

---

## Summary Key Points

* **Masked (Causal) Self-Attention:** Stops a generative LLM from peeking at future tokens during training by adding an upper-triangular mask filled with **$-\infty$** before Softmax.
* **Why $-\infty$ (not `0`)?** Because $e^{-\infty} = 0$, guaranteeing **0%** attention on future tokens, whereas $e^0 = 1$ would leak information.
* **Cross-Attention:** Lets one sequence (**Q**, Decoder) pull relevant information from another sequence (**K, V**, Encoder) — essential for translation and Encoder–Decoder models.
