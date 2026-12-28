# 06. Complete Day 4 Summary & Master Model Cheat Sheet

Everything from **Day 4 — LLM Architectures & Popular Models** on **one single page**!

---

## 1. Master Comparison Table: All Popular LLM Architectures

| Model | Family | Attention | Pos Encoding | Norm | FFN Activation | Tokenizer | Key Superpower |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BERT** | Encoder-Only | MHA (Bidirectional) | Learned | LayerNorm (Post) | GELU | WordPiece (30.5K) | Understanding, classification, search |
| **GPT-2 / 3** | Decoder-Only | MHA (Causal) | Learned | LayerNorm (Pre) | GELU | Byte-Level BPE (50K) | Pioneer of generative LLMs |
| **T5** | Encoder–Decoder | MHA + Cross-Attn | Relative Bias | RMSNorm-style | ReLU / GEGLU | SentencePiece (32K) | *"Everything is text-to-text"* |
| **LLaMA-3** | Decoder-Only | **GQA** (Causal) | **RoPE** | **RMSNorm** (Pre) | **SwiGLU** | Byte-Level BPE (128K) | Modern open-weight blueprint! |
| **Mistral** | Decoder-Only | **GQA + SWA** | **RoPE** | **RMSNorm** (Pre) | **SwiGLU** | SentencePiece / BPE | Efficient sliding window + **Mixtral MoE** |
| **Qwen** | Decoder-Only | **GQA** (Causal) | **RoPE** | **RMSNorm** (Pre) | **SwiGLU** | Multilingual BPE (~151K) | Huge multilingual + strong code/math |

---

## 2. Quick Analogies Recap

| Concept | One-Line Analogy |
| :--- | :--- |
| **BERT** | Detective reading a finished book (left + right!) |
| **GPT** | Author writing a book word-by-word (left only) |
| **LLaMA** | Upgraded sports-car version of GPT (`RMSNorm + RoPE + GQA + SwiGLU`) |
| **T5** | Universal translator (*text in → text out*) |
| **Dense Model** | 1 giant doctor seeing every patient (100% active) |
| **MoE (Mixture of Experts)** | Receptionist (**Router**) sending each patient to **Top-2 specialists** |
| **MHA / MQA / GQA** | Private textbook per student / 1 shared textbook / **1 shared textbook per group!** |
| **RoPE** | Rotating **clock arrows** for `Q` and `K` so dot product measures `(m - n)` |
| **SwiGLU** | **Smart water valve** (`Swish(gate) ⊙ signal`) filtering FFN features (*Note 02*) |

---

## 3. Day 4 Theory Checklist Coverage

Every single item from Day 4 of `10_Day_LLM_Daily_Progress_Journal.md` is covered:

- [x] What a Large Language Model is → *Cross-linked to Day 1 Note 00*
- [x] Encoder-only, decoder-only and encoder–decoder models → *Cross-linked to Day 2 Note 01*
- [x] BERT architecture → *Note 01*
- [x] GPT architecture → *Note 01*
- [x] LLaMA architecture → *Note 02*
- [x] T5 architecture → *Note 02*
- [x] Mistral and Qwen (high-level design) → *Note 03*
- [x] Dense models vs Mixture of Experts (MoE) → *Note 03*
- [x] Multi-Head Attention (MHA) → *Note 04 & Day 1 Note 04*
- [x] Multi-Query Attention (MQA) → *Note 04*
- [x] Grouped Query Attention (GQA) → *Note 04*
- [x] Rotary Positional Embeddings (RoPE) → *Note 05*
