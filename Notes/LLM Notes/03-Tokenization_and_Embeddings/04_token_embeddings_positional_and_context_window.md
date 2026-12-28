# 04. Token Embeddings, Positional Embeddings, Context Window & Training a Tokenizer

In Notes 01–03, we turned raw text into integer **Token IDs** like `[40, 1842, 4673]`.

Now let's answer the final 3 beginner questions of Day 3:
1. Why aren't Token IDs enough — what are **Token Embeddings**?
2. What is a **Context Window**?
3. Should you **train your own tokenizer** or **use a pretrained tokenizer**?

---

## 1. Token Embeddings (Turning IDs Into Meaning Vectors)

Look at these Token IDs:
* `"dog"` → ID `120`
* `"cat"` → ID `8452`
* `"banana"` → ID `121`

**Notice the problem:** ID `120` (`"dog"`) and ID `121` (`"banana"`) are right next to each other numerically — even though dogs and bananas have **nothing in common**! Token IDs are just random serial numbers, carrying **zero meaning**!

### The Solution: Token Embeddings (`nn.Embedding`)
An **Embedding Layer** is a learnable table of shape **`(vocab_size, d_model)`**.
* Pass in Token ID `120` (`"dog"`), and it fetches **row 120** — a dense vector of `d_model` numbers (e.g., 768 or 4096 floats).
* During training on billions of sentences, **words used in similar contexts move close together** in this space!

```
Token "king" ──► ID 4215 ──► Embedding [0.82, -0.14, 0.55, ...] ──► point in meaning space!
```

```
                      MEANING SPACE (2D simplification)

         Royalty Cluster                 Animals Cluster
          • queen                         • cat
      • king   • princess                   • dog   • lion
                                                • tiger

                      Fruits Cluster
                       • apple   • mango
                       • banana

      Famous vector math:  vector("king") - vector("man") + vector("woman") ≈ vector("queen")!
```

### Real-World Analogy: GPS Coordinates of Meaning 📍
* **Token ID** = a house number (tells you *nothing* about the neighborhood).
* **Token Embedding** = GPS coordinates `(latitude, longitude, ...)` — places that are similar (`"Mumbai"` and `"Delhi"`, or `"king"` and `"queen"`) literally live in the **same neighborhood**!

---

## 2. Token Embeddings + Positional Embeddings (Quick Recap from Day 2)

Once we fetch each token's **Token Embedding** (meaning), we **add** its **Positional Embedding** (order) element-wise:

```
Token Embedding ("Dog"):     [ 0.21, -0.45,  0.88,  0.12 ]   (what the word MEANS)
+ Positional Embedding (0):  [ 0.00,  1.00,  0.00,  1.00 ]   (WHERE the word sits)
──────────────────────────────────────────────────────────
= Final Transformer Input:   [ 0.21,  0.55,  0.88,  1.12 ]   (meaning + order!)
```

* Both vectors have the **exact same shape** `(B, seq_len, d_model)`.
* That combined matrix is literally the **`x`** that enters **Transformer Block 1** (Day 2)!

---

## 3. What Is a Context Window?

The **Context Window** (or `max_seq_len`) is the **maximum number of tokens an LLM can read and remember at one single time** (input prompt + chat history + generated output combined!).

```
┌──────────────────┐  ┌──────────────────────────────────────────────────────────┐
│  Forgotten Text  │  │            CONTEXT WINDOW (e.g., 4K / 128K tokens)       │
│  (Older pages    │  │  [System Prompt] [Recent Chat] [Your Question] [Answer]  │
│   fall off desk) │  │                        ▲ LLM Brain reads THIS            │
└──────────────────┘  └──────────────────────────────────────────────────────────┘
```

### Real-World Analogy: Your Study Desk 🪑
* Imagine your desk can only hold **4 open pages** at a time (`context window = 4 pages`).
* When you open **Page 5**, **Page 1 falls off the desk** — you literally **cannot see it anymore**!
* A bigger context window = a **bigger desk** (can hold an entire book or codebase at once!).

```
Conversation: [Old msg 1] [Old msg 2] | [Msg 3] [Msg 4] [Your Question] [LLM Answer] |
              ◄── Falls off window! ──► ◄────── INSIDE CONTEXT WINDOW (Seen!) ───────►
```

### Real LLM Context Window Evolution
| Model | Context Window (Tokens) | Roughly How Much Text? |
| :--- | :---: | :--- |
| GPT-2 (2019) | **1,024** | ~2 pages |
| GPT-3 (2020) | **2,048** | ~4 pages |
| GPT-3.5 / Early GPT-4 | **4K – 32K** | ~8 – 60 pages |
| LLaMA-3.1 / GPT-4o | **128,000** | ~250 pages (a whole novel!) |
| Gemini 1.5 Pro / 2.5 | **1,000,000+** | ~2,000 pages (multiple books!) |

> **Why can't every LLM have an infinite context window?**
> Because standard Self-Attention builds an **`n × n`** score matrix! Doubling the context window **4×** the attention memory and compute! *(On Day 9, we'll learn KV cache & optimizations that make long contexts practical.)*

> **Interview-Critical Impact — Tokenization Efficiency, Cost & Fairness:**
> * APIs bill **per token** and context limits count **tokens** (not words!).
> * If a tokenizer was trained mostly on English, **non-English text (e.g., Hindi, Arabic, regional languages)**, math, or code can split into **2–4× more tokens** for the same sentence — meaning **higher cost, slower generation, and smaller effective context window**!

---

## 4. Training a Tokenizer vs Using a Pretrained Tokenizer

| Scenario | What to Do | Why? |
| :--- | :--- | :--- |
| **Fine-tuning / using GPT, BERT, LLaMA, Mistral** | **✅ Use its exact pretrained tokenizer!** | The model's `nn.Embedding` rows were trained on those *exact* Token IDs! Swapping tokenizers gives total gibberish! |
| **Building a brand-new LLM from scratch on a special language/domain** (e.g., DNA sequences, regional Indian languages, custom code) | **Train your own tokenizer** (e.g., BPE / SentencePiece on your corpus) | A custom tokenizer splits domain words into **fewer, smarter tokens**, making training faster & better! |

### Golden Rule (Never Forget!):
> **Model + Tokenizer are a matched pair** — like a lock and its key! Never feed BERT's Token IDs into GPT-2!

---

## Summary Key Points

* **Token IDs** are arbitrary serial numbers; **Token Embeddings** (`nn.Embedding`) give them rich GPS-like meaning coordinates.
* **Final Input** to Transformer = `Token Embedding + Positional Embedding`.
* **Context Window** = maximum number of tokens the model can see at once (like a study desk).
* **Always match** a pretrained model with its **own pretrained tokenizer**; only train a new tokenizer when pretraining from scratch on a new domain/language!
