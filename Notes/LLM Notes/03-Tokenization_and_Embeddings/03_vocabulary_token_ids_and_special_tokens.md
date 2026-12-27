# 03. Vocabulary, Token IDs, Special Tokens & `<UNK>`

Now let's understand the exact **dictionary** behind every tokenizer and those weird tokens you'll see in code like `[CLS]`, `[SEP]`, `<|endoftext|>`, and `<PAD>`!

---

## 1. Vocabulary & Token IDs

A tokenizer's **Vocabulary (`vocab`)** is literally a giant Python dictionary mapping **every known token string → a unique integer ID**:

```python
vocab = {
    "<PAD>": 0,
    "<UNK>": 1,
    "I": 2,
    "love": 3,
    "deep": 4,
    "learning": 5,
    ...
    "ization": 49999
}
```

* **`encode(text)`:** Turns text → list of Token IDs:
  `"I love learning"` → `[2, 3, 5]`
* **`decode(ids)`:** Turns Token IDs → text back again:
  `[2, 3, 5]` → `"I love learning"`

### Typical Vocabulary Sizes in Real LLMs
| Model | Vocabulary Size | Tokenizer Type |
| :--- | :---: | :--- |
| BERT (base) | **30,522** | WordPiece |
| GPT-2 | **50,257** | Byte-Level BPE |
| LLaMA-2 | **32,000** | SentencePiece |
| GPT-4 (`cl100k_base`) | **100,277** | Byte-Level BPE |
| LLaMA-3 | **128,256** | Byte-Level BPE (tiktoken) |

> **Why did vocab size grow from 32K → 128K?**
> Bigger vocab = common words, code keywords, and multilingual words stay as **1 token instead of 3–4**, making the LLM **faster** and fitting **more text** in its context window!

---

## 2. Special Tokens (Traffic Signs for LLMs!) 🚦

LLMs need special "control tokens" that don't represent normal English words — they act like **traffic signs** telling the model where a sentence starts, ends, or how to behave:

| Special Token | Other Names | What It Means (Simple Words) | Example |
| :--- | :--- | :--- | :--- |
| **`<PAD>`** | `[PAD]` | **Padding:** Fills shorter sentences in a batch so all rows have the exact same length! | `["Hi", "<PAD>", "<PAD>"]` |
| **`<UNK>`** | `[UNK]` | **Unknown:** Replaces a word/character the tokenizer has never seen before. | `"xyzqwerty"` → `[UNK]` |
| **`<BOS>`** | `<SOS>`, `[CLS]` | **Beginning of Sequence:** Marks the start of text (`[CLS]` in BERT also summarizes the whole sentence!). | `<BOS> I love AI` |
| **`<EOS>`** | `<\|endoftext\|>`, `</s>` | **End of Sequence:** Tells the LLM **"STOP generating now!"** | `I love AI <EOS>` |
| **`<SEP>`** | `[SEP]` | **Separator:** Splits two different sentences or a question and context. | `[CLS] Q? [SEP] Answer [SEP]` |
| **`<MASK>`** | `[MASK]` | **Mask:** Hides a word during BERT's fill-in-the-blank training! | `"The [MASK] sat on the mat."` |

### Real-World Example: Batch Padding
Suppose you pass 2 sentences together into a GPU batch:
* Sentence 1: `"I love AI"` → 3 tokens
* Sentence 2: `"Hi"` → 1 token

GPUs require **rectangular matrices** (same length in every row!), so the tokenizer adds **`<PAD>`**:
```
Row 1: [ "I",  "love",  "AI"  ]   (length 3)
Row 2: [ "Hi", "<PAD>", "<PAD>" ] (length 3 — padded!)
```
*(And an **attention mask** tells the model to ignore `<PAD>` tokens!)*

---

## 3. Unknown Tokens (`<UNK>`) — Why Subword Tokenizers Win

With old **Word-Level** tokenizers:
* If a medical word like `"electrocardiogram"` or a typo like `"amaziing"` wasn't in the dictionary, it turned into **`<UNK>`**.
* That means the LLM literally became **blind** to that word!

With modern **Subword / Byte-Level BPE** tokenizers:
* `"electrocardiogram"` → `["electro", "card", "i", "ogram"]` ✅
* `"amaziing"` → `["amaz", "ii", "ng"]` ✅
* `"🔥"` (emoji) → raw UTF-8 bytes ✅

Result: **Practically ZERO `<UNK>` tokens!** Every weird typo, URL, code snippet, or emoji still gets tokenized cleanly!

---

## Summary Key Points

* **Vocabulary:** A dictionary mapping every known token string to a unique integer **Token ID**.
* **Special tokens** (`<PAD>`, `<BOS>`, `<EOS>`, `<SEP>`, `<MASK>`, `<UNK>`) act like **traffic signs** controlling batching, sentence boundaries, and when to stop generating.
* **Subword / Byte-Level BPE** dramatically reduces or eliminates **`<UNK>`** errors on rare words, typos, code, and emojis.
