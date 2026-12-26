# 02. Input Embeddings & Positional Encoding

Before a sentence can enter a Transformer block, two things must happen:
1. Turn each word (token ID) into a **meaning vector** → **Input Embedding**
2. Tell the model **what order the words appear in** → **Positional Encoding**

---

## 1. Input Embeddings (Turning Token IDs Into Meaning)

Neural networks cannot multiply words like `"cat"` or `"king"` — they only understand numbers.

So first, a tokenizer assigns every word/subword an integer **Token ID** (we'll study tokenization deeply on Day 3!), like:
* `"Dog"` → `142`
* `"bites"` → `891`
* `"man"` → `55`

Then an **Embedding Layer** (`nn.Embedding(vocab_size, d_model)`) works just like a **giant lookup table**:
* It takes Token ID `142` and returns row `142` — a vector of **`d_model` numbers** (e.g., 512 or 4096 floats).
* During training, **similar words drift close together** in this space (`"dog"` is near `"cat"`, `"king"` is near `"queen"`).

```
Token ID 142 ("Dog")  ──►  Embedding Table Lookup  ──►  [0.21, -0.45, 0.88, ..., 0.12]  (length d_model)
```

> **Quick detail from the 2017 paper:** The original Transformer multiplies the embedding vector by **$\sqrt{d_{\text{model}}}$** before adding Positional Encoding, so the word's *meaning* signal isn't drowned out by the *position* signal!

---

## 2. Why Do Transformers Need Positional Encoding?

Unlike **RNNs** (which read word 1, then word 2, then word 3), a **Transformer reads ALL words at the exact same time in parallel!**

That's amazing for GPU speed — **but it creates a huge problem**:
> **Without positional encoding, a Transformer is completely blind to word order!**

Look at these two sentences:
* Sentence A: **`"Dog bites man"`** (ordinary news)
* Sentence B: **`"Man bites dog"`** (front-page headline!)

Both sentences have the **exact same 3 words**! Without position info, Self-Attention treats them like a **scrambled bag of words** and produces the **exact same output**!

### The Simple Fix: Add a Position Vector!
To every word's embedding vector, we **element-wise ADD** a unique **Positional Encoding vector** of the exact same shape `d_model`:

$$\text{Final Input} = \text{Input Embedding} + \text{Positional Encoding}$$

*(Same word `"Dog"` at position 0 vs position 2 gets two different final vectors!)*

![Input Embeddings and Positional Encoding](./assets/positional_encoding_diagram.jpg)

---

## 3. Sinusoidal Positional Encoding (The 2017 Paper Method)

How do you invent a unique, smooth vector for every position `pos = 0, 1, 2, 3, ...` without adding *any* learnable parameters?

Google researchers used **sine and cosine waves** of different frequencies:

$$PE_{(pos,\ 2i)} = \sin\!\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)$$

$$PE_{(pos,\ 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)$$

Don't worry about memorizing the fraction! Look at the intuition:

### Real-World Analogy: The Hands of a Clock 🕰️
Imagine a clock with multiple hands spinning at different speeds:
* **Dimension 0–1 (fast wave):** Like the **seconds hand** — changes rapidly from word `0 → 1 → 2`.
* **Dimension 2–3 (medium wave):** Like the **minutes hand** — changes steadily over 10–20 words.
* **Dimension 4–5 (slow wave):** Like the **hours hand** — changes slowly across long paragraphs.

Together, the combination of all wave values gives **every single position a unique fingerprint!**

### Why Is Sinusoidal So Clever?
1. **Zero extra parameters to train:** It's pure fixed math!
2. **Smooth & bounded:** Every value stays cleanly between **`-1` and `+1`**.
3. **Relative distance built in:** Because of trig identities, the vector for position `pos + k` is a simple linear rotation of position `pos` — so the model can easily learn concepts like *"3 words to the left"*!
4. **Can theoretically generalize** to longer sentences than seen during training.

---

## 4. Learnable Positional Embeddings

Instead of fixed sine/cosine formulas, some models (like **BERT**, **GPT-2**, **GPT-3**) use a **second lookup table** (`nn.Embedding(max_seq_len, d_model)`):
* Position `0` has a learnable vector `[p0_0, p0_1, ...]`
* Position `1` has a learnable vector `[p1_0, p1_1, ...]`
* Backpropagation learns the best position vectors directly from data!

**The one downside:** If you train with `max_seq_len = 1024`, position `1025` literally doesn't exist in the table — the model **cannot easily go past its trained context length**.

*(Bonus preview for Day 4: Modern LLMs like LLaMA, Mistral, and Gemma upgraded again to **RoPE — Rotary Positional Embeddings**, which rotates `Q` and `K` directly!)*

---

## 5. Sinusoidal vs Learnable Positional Embeddings

| Feature | Sinusoidal Positional Encoding | Learnable Positional Embeddings |
| :--- | :--- | :--- |
| **How it's created** | Fixed `sin` / `cos` math formula | Trainable `nn.Embedding` lookup table |
| **Extra parameters** | `0` (none!) | `max_seq_len × d_model` |
| **Handles unseen longer lengths?** | Better (formula works for any `pos`) | ❌ Limited to `max_seq_len` |
| **Used in** | Original 2017 Transformer | BERT, GPT-2, GPT-3 |

---

## Summary Key Points

* **Input Embeddings:** A lookup table converting Token IDs into dense meaning vectors of size `d_model`.
* **Why Positional Encoding?** Transformers process all words in parallel, so without it `"Dog bites man"` and `"Man bites dog"` look identical!
* **How it's combined:** `final_input = token_embedding + positional_encoding` (element-wise addition, same shape!).
* **Sinusoidal PE:** Fixed sine/cosine waves at different speeds (like clock hands).
* **Learnable PE:** A trainable lookup table per position (simple, used in BERT & GPT-2/3).
