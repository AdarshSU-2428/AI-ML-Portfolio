# 01. Quick Recap, BERT Architecture & GPT Architecture

Today on **Day 4**, we take everything you built on Days 1–3 and explore **how real famous LLMs** (**BERT, GPT, LLaMA, T5, Mistral, Qwen**) are actually designed!

---

## 1. Quick Recap (Already Covered in Days 1–2!)

Since two items on Day 4's checklist were already covered in detail earlier, jump back to those notes if you want a quick refresher:

* **What a Large Language Model (LLM) is:** A giant Transformer-based neural network trained on massive text to predict tokens → see [Day 1 — 00_llm_big_picture_for_beginners.md](../01-Attention_Mechanism_and_Mathematics/00_llm_big_picture_for_beginners.md)
* **Encoder-Only, Decoder-Only & Encoder–Decoder architectures:** The 3 ways to wire Transformer blocks → see [Day 2 — 01_transformer_overview_and_architectures.md](../02-Complete_Transformer_Architecture/01_transformer_overview_and_architectures.md)

---

## 2. BERT Architecture (Bidirectional Encoder Representations from Transformers)

**Release:** Google (2018) | **Family:** **Encoder-Only** | **Tokenizer:** WordPiece (`30,522` vocab)

### Big Idea: "Read Both Left AND Right!"
Before BERT, models read sentences strictly left-to-right. BERT uses **Bidirectional (Unmasked) Self-Attention** so every word sees **all words to its left AND right simultaneously**!

![BERT Architecture](./assets/bert_architecture.jpg)

```
   Classification Head (from [CLS])        MLM Head (predicts masked word: "cat"!)
                  ▲                                      ▲
          ┌───────┴──────────────────────────────────────┴───────┐
          │         N × Transformer Encoder Blocks               │
          │  (Bidirectional Self-Attention — sees ALL tokens!)   │
          │       • BERT-Base:  12 layers, d=768,  12 heads      │
          │       • BERT-Large: 24 layers, d=1024, 16 heads      │
          └──────────────────────────▲───────────────────────────┘
                                     │
                 Token + Segment + Learned Position Embeddings
                                     ▲
   Input:  [CLS]   "The"   "[MASK]"   "sat"   "on"   "mat"   [SEP]
```

### Key Building Blocks of BERT
1. **3 Embeddings added together:**
   * **Token Embedding** (WordPiece ID meaning)
   * **Segment Embedding** (`Sentence A` vs `Sentence B` — tells BERT which sentence a word belongs to!)
   * **Learned Positional Embedding** (max length `512` tokens)
2. **Special Tokens:**
   * **`[CLS]`** at the start → its final vector summarizes the *whole sentence* (great for sentiment/spam classification!).
   * **`[SEP]`** → separates two sentences or marks the end.
   * **`[MASK]`** → hides a word during training.
3. **Training Objectives (How BERT Learns):**
   * **Masked Language Modeling (MLM):** Hide ~15% of words with `[MASK]` and ask BERT to guess them!
     * Example: `"The [MASK] sat on the mat."` → predicts **`"cat"`**!
   * **Next Sentence Prediction (NSP):** Given Sentence A & B, predict whether B actually follows A. *(Later models like RoBERTa dropped NSP because MLM worked better alone.)*

### Real-World Uses of BERT
* Google Search ranking, spam/fraud detection, sentiment analysis, extracting names/dates (NER), embedding text for **RAG search**!

---

## 3. GPT Architecture (Generative Pre-trained Transformer)

**Release:** OpenAI (GPT-1: 2018, GPT-2: 2019, GPT-3: 2020) | **Family:** **Decoder-Only** | **Tokenizer:** Byte-Level BPE (`50,257` vocab in GPT-2)

### Big Idea: "Predict the Next Token, One Step at a Time!"
GPT throws away the Encoder completely and stacks **only Decoder blocks** with **Causal (Masked) Self-Attention**.

![GPT Architecture](./assets/gpt_architecture.jpg)

```
            Next Token Probabilities:  "the" (65%), "a" (20%), "my" (8%)
                                     ▲
                         [ Linear Head + Softmax ]
                                     ▲
                           [ Final LayerNorm ]
                                     ▲
          ┌──────────────────────────┴───────────────────────────┐
          │         N × Transformer Decoder Blocks               │
          │   (Pre-Norm + Causal Masked Self-Attention + FFN)    │
          │   • GPT-2 Small: 12 layers, d=768,   12 heads (124M) │
          │   • GPT-3 175B:  96 layers, d=12288, 96 heads (175B) │
          └──────────────────────────▲───────────────────────────┘
                                     │
                    Token + Learned Position Embeddings
                                     ▲
                 Input:  "The"   "cat"   "sat"   "on"
                                                  └─► predicts "the" ─► append & repeat!
```

### Key Building Blocks of GPT
1. **No Segment Embedding** — just **Token Embedding + Learned Positional Embedding**.
2. **Pre-Norm** (starting from GPT-2!) — `LayerNorm` placed *before* Attention and FFN for stable deep training (see [Day 2 — Note 04](../02-Complete_Transformer_Architecture/04_layer_norm_rmsnorm_and_pre_vs_post_norm.md)).
3. **GELU activation** inside FFN (`d_model → 4 × d_model → d_model`).
4. **Causal (Autoregressive) Training Objective:**
   * Given `"The cat sat"`, predict `"on"`.
   * Given `"The cat sat on"`, predict `"the"`.
   * **Every single token** in the sentence gives a training signal! (Way more efficient than BERT's 15% masked tokens!)

### Real-World Uses of GPT
* Chatbots, writing essays/emails, code generation, summarization, reasoning, translation — *any open-ended text generation!*

---

## 4. BERT vs GPT Side-by-Side Comparison

| Feature | BERT | GPT (GPT-2 / GPT-3) |
| :--- | :--- | :--- |
| **Architecture Family** | **Encoder-Only** | **Decoder-Only** |
| **Attention Type** | Bidirectional (sees left & right) | **Causal Masked** (only sees left/past) |
| **Norm Placement** | Post-Norm | **Pre-Norm** (GPT-2+) |
| **Tokenizer** | WordPiece (`30,522`) | Byte-Level BPE (`50,257`) |
| **Training Objective** | Masked LM (`[MASK]` fill-in-the-blank) | **Next-Token Prediction** (Causal LM) |
| **Best At** | Understanding, classifying, search, embeddings | **Generating text**, chat, coding, reasoning |
| **Simple Analogy** | Detective reading a finished book | Author writing a book word by word |

---

## Summary Key Points

* **BERT** = Encoder-only, bidirectional, WordPiece, trained with **MLM** → king of *understanding & classification*.
* **GPT** = Decoder-only, causal masked, Byte-Level BPE, trained with **next-token prediction** → king of *generation & chat*.
* Modern chatbots (ChatGPT, Claude, Gemini, LLaMA) all descend from the **GPT Decoder-Only** blueprint!
