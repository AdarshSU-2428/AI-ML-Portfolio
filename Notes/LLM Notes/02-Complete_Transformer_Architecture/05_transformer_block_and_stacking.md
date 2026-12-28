# 05. The Complete Transformer Block & Stacking Layers

Now we snap **all 4 pieces together** into ONE reusable Lego brick: the **Transformer Block**!

* Piece 1: **Multi-Head Attention** (Day 1)
* Piece 2: **Feed-Forward Network (FFN)** (Note 03)
* Piece 3: **Residual Skip Connections (`+`)** (Note 03)
* Piece 4: **LayerNorm / RMSNorm** (Note 04)

![Inside One Transformer Block (Pre-Norm)](./assets/transformer_block_architecture.jpg)

---

## 1. Transformer Encoder Block (e.g., BERT)

Reads the **entire sentence at once** (bidirectional — no causal mask):

```python
# Clean Pre-Norm Encoder Block pseudocode:
x = x + MultiHeadSelfAttention(Norm(x), causal=False)   # Gather context from ALL words
x = x + FFN(Norm(x))                                     # Think independently at each position
```

* **Input shape:** `(B, seq_len, d_model)`
* **Output shape:** `(B, seq_len, d_model)` *(EXACT same shape!)*

---

## 2. Transformer Decoder Block (Two Versions!)

### Version A: Modern Decoder-Only LLM Block (GPT, LLaMA, Claude, Gemini)
No encoder exists, so there is **no Cross-Attention** — just **Causal Self-Attention + FFN**!

```python
# Clean Pre-Norm Decoder-Only Block (LLMs!):
x = x + MultiHeadSelfAttention(Norm(x), causal=True)    # Only look at self + past words!
x = x + FFN(Norm(x))                                     # Think independently
```

### Version B: Original Encoder–Decoder Block (2017 Transformer, T5)
Has **3 sublayers** instead of 2:
1. **Masked (Causal) Self-Attention** — looks at output words written so far
2. **Cross-Attention** — `Q` from decoder, `K, V` from encoder output!
3. **Feed-Forward Network (FFN)**

```python
# Original Encoder-Decoder Decoder Block:
x = x + MaskedSelfAttention(Norm(x))
x = x + CrossAttention(Q=Norm(x), K=enc_out, V=enc_out)
x = x + FFN(Norm(x))
```

| Block Type | Sublayers Inside | Causal Mask? | Cross-Attention? |
| :--- | :--- | :---: | :---: |
| **Encoder Block** (BERT) | Self-Attn → FFN | ❌ No | ❌ No |
| **Decoder-Only Block** (GPT/LLaMA) | Causal Self-Attn → FFN | ✅ Yes | ❌ No |
| **Encoder–Decoder Block** (T5) | Causal Self-Attn → Cross-Attn → FFN | ✅ Yes (first sublayer) | ✅ Yes |

---

## 3. Stacking Multiple Transformer Layers

Because **every Transformer block outputs the exact same shape it receives**:
`(B, seq_len, d_model) → (B, seq_len, d_model)`

We can stack them like **Lego bricks** — 6, 12, 32, 80, or 96 layers tall!

![Stacking Multiple Transformer Layers](./assets/stacking_transformer_layers.jpg)

```
Input (Embedding + Positional Encoding)
        │
        ▼
  [ Block 1 ]  ──► Early layers: basic grammar, spelling, nearby words
        │
        ▼
  [ Block 2 ]  ──►
       ...
        ▼
  [ Block K ]  ──► Middle layers: facts, entities, pronoun links, concepts
       ...
        ▼
  [ Block N ]  ──► Top layers: deep reasoning & choosing the exact next word!
        │
        ▼
   Final Norm  ──►  Linear Head (d_model → vocab_size)  ──►  Next-Token Logits!
```

### Real-World Analogy: A Car Factory Assembly Line 🏭
* **Station 1** bolts the frame (grammar & word forms).
* **Station 10** wires the electronics (relationships & meaning).
* **Station 32** paints and polishes the final car (exact next-word prediction!).

### Real LLM Layer Counts (Just for Perspective!)
| Model | Number of Layers (`N`) | `d_model` | Attention Heads (`h`) |
| :--- | :---: | :---: | :---: |
| Original Transformer (2017) | 6 enc + 6 dec | 512 | 8 |
| GPT-2 (Small) | 12 | 768 | 12 |
| LLaMA-3 (8B) | 32 | 4,096 | 32 |
| GPT-3 (175B) | 96 | 12,288 | 96 |

> Notice: Even a massive model like **LLaMA-3 8B** is literally just **one Decoder-Only Transformer block repeated 32 times**!

> **Interview-Critical Detail — Weight Tying (Embedding ↔ LM Head):**
> * The Input Embedding matrix has shape `(vocab_size, d_model)` and the final Linear Language Modeling Head has shape `(d_model, vocab_size)` — exact transposes of each other!
> * Many LLMs (like **GPT-2** and **T5**) **tie (share)** these two matrices so the same weights convert token IDs → vectors AND vectors → next-token logits. That saves tens to hundreds of millions of parameters (e.g., in GPT-2 Small: `50,257 × 768 ≈ 38.6M` params saved — ~30% of the entire model!).

---

## Summary Key Points

* **Every Transformer block** pairs **Multi-Head Attention** + **FFN**, wrapped in **Residual (`+`)** and **Norm** layers.
* **Exact same shape in & out** `(B, seq_len, d_model)` makes stacking `N` layers effortless.
* **Layer hierarchy:** Early layers learn surface/grammar patterns, middle layers build meaning & facts, and top layers focus on next-token prediction.
