# 05. Complete Day 3 Summary & Cheat Sheet

Everything from **Day 3 — Tokenization & Embeddings** on **one single page** for fast revision before coding `day_03_tokenization_experiments.ipynb`!

---

## 1. End-to-End Pipeline: Raw Text → Transformer Input

```
Raw Sentence:       "I love unbelievable AI!"
                            │
                            ▼  1. Tokenizer (BPE / WordPiece / SentencePiece)
Subword Tokens:     ["I", " love", " un", "believ", "able", " AI", "!"]
                            │
                            ▼  2. Vocabulary Lookup (encode)
Token IDs:          [40, 1842, 555, 29481, 540, 9552, 0]   shape: (seq_len,)
                            │
                            ▼  3. nn.Embedding(vocab_size, d_model)
Token Embeddings:   shape: (B, seq_len, d_model)            (MEANING vectors)
                            │
                            ▼  4. + Positional Embeddings (Day 2)
Combined Input x:   shape: (B, seq_len, d_model)            (MEANING + ORDER!)
                            │
                            ▼  5. Enters Transformer Blocks (Day 2)!
```

---

## 2. Quick Analogies Recap

| Concept | One-Line Analogy |
| :--- | :--- |
| **Tokenization** | Waiter turning English orders into menu item codes (`#104`) |
| **Subword Tokenization** | **Lego bricks** (`un-`, `play`, `-ing`) — compact set builds any word |
| **BPE** | Repeatedly merging the **most frequent neighboring pair** |
| **WordPiece** | BPE using likelihood ratio + **`##`** continuation markers (BERT) |
| **SentencePiece** | Treats text as one raw stream with **`▁`** spaces (great for Japanese/Chinese) |
| **Special Tokens** | **Traffic signs** (`<PAD>`, `<BOS>`, `<EOS>`, `<SEP>`, `<MASK>`, `<UNK>`) |
| **Token Embedding** | **GPS coordinates** of meaning (`"dog"` close to `"cat"`) |
| **Context Window** | **Study desk** — only the pages that fit on the desk can be read at once |
| **Tokenizer + Model** | **Lock & key** — always use the pretrained model's exact matching tokenizer! |

---

## 3. Day 3 Theory Checklist Coverage

Every single item from Day 3 of `10_Day_LLM_Daily_Progress_Journal.md` is covered:

- [x] What tokenization is and why it is needed → *Note 01*
- [x] Character-, word- and subword-level tokenization → *Note 01*
- [x] Byte Pair Encoding (BPE) → *Note 02*
- [x] WordPiece → *Note 02*
- [x] SentencePiece → *Note 02*
- [x] Vocabulary, token IDs and special tokens → *Note 03*
- [x] Unknown tokens and tokenizer vocabulary → *Note 03*
- [x] Token embeddings and positional embeddings → *Note 04*
- [x] Context window → *Note 04*
- [x] Training a tokenizer vs using a pretrained tokenizer → *Note 04*
