# 01. Transformer Architecture Overview & The 3 Model Families

On **Day 1**, you learned how the **engine** of an LLM works: **Attention** (and Multi-Head Causal Self-Attention).

Today on **Day 2**, we build the **complete car** around that engine: the **Transformer Architecture** (introduced by Vaswani et al., 2017 in *"Attention Is All You Need"*).

---

## 1. The Big Picture Data Flow (From Text to Prediction)

Before zooming into each piece, look at the whole journey of a sentence going through a Transformer:

```
Raw Text:  "I love deep learning"
               │
               ▼
   1. Tokenize & Look Up Input Embeddings     (turns words into meaning vectors)
               │
               ▼
   2. + Add Positional Encoding               (adds word ORDER: 1st, 2nd, 3rd, 4th)
               │
               ▼
   ┌──────────────────────────────────────────┐
   │  3. Stack of N Identical Transformer     │
   │     Blocks (e.g., 12, 32, or 96 layers!) │
   │     Each block has:                      │
   │     • Multi-Head Attention (communicate) │
   │     • Feed-Forward Network (think)       │
   │     • Residual (+) + LayerNorm/RMSNorm   │
   └──────────────────────────────────────────┘
               │
               ▼
   4. Final Linear Layer + Softmax            (probability for EVERY word in vocab!)
               │
               ▼
   Next Word Prediction:  "!" (40%), "because" (25%), "models" (20%), ...
```

### Real-World Analogy: A Magazine Editing Team 📰
* **Embeddings + Positional Encoding:** Taking raw words and pinning them in order on a whiteboard with sticky notes explaining what each word means.
* **N Transformer Blocks:** Passing the whiteboard through **N rounds of editors** (junior editor → senior editor → chief editor). Each round makes the understanding deeper and smarter.
* **Final Linear + Softmax:** Deciding the single best next word to print!

---

## 2. The Full Transformer Architecture (Encoder + Decoder Connected)

Here is the iconic **complete Transformer architecture** (*"Attention Is All You Need"*, 2017) showing how the **Encoder** (left) and **Decoder** (right) connect together:

![Full Transformer Architecture (Encoder-Decoder)](./assets/full_transformer_architecture.jpg)


### How the Two Halves Connect (In Plain English):
1. **Left Side (Encoder × N):** Reads the entire input sentence (e.g., *"I love AI"*) in parallel and builds rich, context-aware vectors for every word.
2. **The Bridge (`K, V`):** The final Encoder output is sent across to **every** Decoder layer as **Keys (`K`) and Values (`V`)**.
3. **Right Side (Decoder × N):**
   * First runs **Masked Self-Attention** so it only looks at words generated *so far* (`Outputs Shifted Right`).
   * Then runs **Cross-Attention** using its own **Query (`Q`)** to ask the Encoder's **`K, V`**: *"Which input word should I translate/focus on right now?"*
   * Then runs a **Feed-Forward Network** to refine its representation.
4. **Top Output (`Linear → Softmax`):** Converts the final Decoder vector into probabilities over the entire vocabulary to predict the next token!

> **Modern LLM Note:** Today's chatbots (GPT, LLaMA, Claude, Gemini) simply **drop the left side (Encoder)** and **drop Cross-Attention**, keeping **only the right side (Decoder × N)**!

---

## 3. Encoder, Decoder, and Encoder–Decoder Architectures

When you hear about famous models like **BERT**, **GPT**, **LLaMA**, **Claude**, or **T5**, they are ALL built from the same Transformer building blocks — just arranged in **3 different ways**!

![Three Types of Transformer Architectures](./assets/transformer_architectures_overview.jpg)

### Type 1: Encoder-Only (The "Reader / Understander")
* **Attention type:** **Unmasked (Bidirectional) Self-Attention** — every word sees **both left and right** words at the same time.
* **Best for:** Understanding & classifying existing text (NOT writing long essays).
* **Real-world uses:** Spam detection, sentiment analysis, search engines, extracting names/dates.
* **Famous models:** **BERT**, RoBERTa, DistilBERT.
* **Analogy:** A **detective reading a complete diary** from start to finish to understand the full story.

### Type 2: Decoder-Only (The "Writer / Generator")
* **Attention type:** **Masked (Causal) Self-Attention** — every word sees **only itself and earlier words** (no peeking ahead!).
* **Best for:** Generating text one token at a time (predicting the next word).
* **Real-world uses:** Chatbots, coding assistants, writing emails, summarizing, reasoning — **almost all modern LLMs!**
* **Famous models:** **GPT-2 / GPT-3 / GPT-4**, **LLaMA**, **Mistral**, **Claude**, **Gemini**.
* **Analogy:** An **author writing a novel sentence by sentence**, only able to look back at what they already wrote.

### Type 3: Encoder–Decoder (The "Translator / Transformer")
* **Attention type:**
  * **Encoder** reads input with bidirectional Self-Attention → produces `K, V`.
  * **Decoder** writes output with Causal Self-Attention **AND** looks back at the Encoder using **Cross-Attention** (`Q` from decoder, `K, V` from encoder).
* **Best for:** Taking one sequence and converting it into a *different* sequence.
* **Real-world uses:** Language translation (English → Hindi), speech-to-text, document summarization.
* **Famous models:** **Original 2017 Transformer**, **T5**, **BART**, **Whisper** (speech-to-text).
* **Analogy:** A **human translator** who reads the full English sentence (Encoder) and writes the Hindi sentence word-by-word while glancing back at the English (Decoder + Cross-Attention).

---

## 4. Side-by-Side Comparison Table

| Architecture | Attention Used | Sees Future? | Best For | Famous Models |
| :--- | :--- | :---: | :--- | :--- |
| **Encoder-Only** | Bidirectional Self-Attention | ✅ Yes | Understanding, classification, search | BERT, RoBERTa |
| **Decoder-Only** | Causal (Masked) Self-Attention | ❌ No | Text generation, chat, code | GPT, LLaMA, Claude, Gemini |
| **Encoder–Decoder** | Encoder Self + Decoder Causal + Cross | Enc: ✅ / Dec: ❌ | Translation, seq-to-seq | Original Transformer, T5, Whisper |

---

## Summary Key Points

* **Day 1 was the engine (Attention); Day 2 is the whole car (Transformer).**
* **3 Transformer families:** Encoder-only (BERT — understands), Decoder-only (GPT/LLaMA — generates), Encoder–Decoder (T5/Translation — transforms).
* **Almost all modern chat LLMs** use the **Decoder-Only** architecture with Causal Self-Attention.
