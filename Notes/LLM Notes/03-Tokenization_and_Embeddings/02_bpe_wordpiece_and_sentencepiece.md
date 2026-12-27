# 02. Subword Algorithms: BPE, WordPiece & SentencePiece

In Note 01, we learned that **subword tokenization** is the sweet spot used by modern LLMs.

Now a natural question is:
> *"How does a computer **automatically decide** where to split words like `'unbelievable'` → `['un', 'believ', 'able']`?"*

There are **3 famous algorithms** you need to know:
1. **Byte Pair Encoding (BPE)** — used by **GPT-2/3/4, LLaMA-3, Mistral**
2. **WordPiece** — used by **BERT, DistilBERT**
3. **SentencePiece** — used by **T5, LLaMA-1/2, Gemma, multilingual models**

---

## 1. Byte Pair Encoding (BPE) — The Most Popular Algorithm!

BPE starts with **single characters**, then repeatedly finds the **most frequent neighboring pair** and **merges it into a brand-new token**!

![Byte Pair Encoding Step by Step](./assets/bpe_step_by_step.jpg)

### Worked Hand-by-Hand Example!
Suppose our tiny training text is just 3 words:
* **`low`** (appears **1 time**)
* **`lower`** (appears **1 time**)
* **`newer`** (appears **1 time**)

**Step 1 — Start with single characters:**
* `["l", "o", "w"]`
* `["l", "o", "w", "e", "r"]`
* `["n", "e", "w", "e", "r"]`
* Initial vocab: `{"l", "o", "w", "e", "r", "n"}`

**Step 2 — Count all neighboring pairs:**
* `("l", "o")` → 2 times
* `("o", "w")` → 2 times
* `("e", "r")` → **2 times**
* `("w", "e")` → 2 times
* `("n", "e")` → 1 time
* `("e", "w")` → 1 time

**Step 3 — Merge the most frequent pair (`"l" + "o" → "lo"`):**
Add **`"lo"`** to vocabulary! Now the words become:
* `["lo", "w"]`
* `["lo", "w", "e", "r"]`
* `["n", "e", "w", "e", "r"]`

**Step 4 — Merge again (`"lo" + "w" → "low"`):**
Add **`"low"`** to vocabulary!
* `["low"]`
* `["low", "e", "r"]`
* `["n", "e", "w", "e", "r"]`

**Step 5 — Merge again (`"e" + "r" → "er"`):**
Add **`"er"`** to vocabulary!
* `["low"]`
* `["low", "er"]`
* `["n", "e", "w", "er"]`

**BOOM!** Look how smart BPE became purely from counting pairs:
* It discovered the root word **`"low"`** AND the English suffix **`"er"`**!
* If tomorrow it sees a brand-new word **`"newer"`** or **`"slower"`**, it splits it cleanly into **`["slow", "er"]`**!

### Bonus: Byte-Level BPE (Used in GPT-2/3/4!)
Instead of starting with characters (which can still miss emojis or rare scripts), **Byte-Level BPE** starts with the **256 possible raw bytes (`0–255`)**.
* Since *every* file, emoji (`🔥`), Hindi word (`नमस्ते`), or code snippet is made of bytes → **it can represent literally ANY text on Earth with ZERO `<UNK>` tokens!**

---

## 2. WordPiece (Used in BERT)

**WordPiece** works almost like BPE, with **2 key differences**:

1. **How it picks which pair to merge:**
   * **BPE** picks the pair with the **highest raw count**.
   * **WordPiece** picks the pair that boosts the **likelihood / probability score** the most:
     $$\text{Score}(a, b) = \frac{\text{freq}(a, b)}{\text{freq}(a) \times \text{freq}(b)}$$
     *(In plain English: if `"e"` and `"r"` appear together way more often than you'd expect by pure chance, merge them!)*
2. **How it marks mid-word pieces (`##`):**
   * Any subword that is **NOT at the start of a word** gets a **`##`** prefix!
   * Example: **`"playing"`** → `["play", "##ing"]`
   * Example: **`"unbelievable"`** → `["un", "##believ", "##able"]`
   * That way, the model knows `"##ing"` is a continuation of the previous word (not a standalone word!).

### Worked Hand-by-Hand Example: WordPiece
Suppose our tiny corpus has 5 words: **`hugs`, `hug`, `pug`, `pun`, `bun`** (each appears once).

**Step 1 — Split into characters with `##` for non-starting pieces:**
* `["h", "##u", "##g", "##s"]`
* `["h", "##u", "##g"]`
* `["p", "##u", "##g"]`
* `["p", "##u", "##n"]`
* `["b", "##u", "##n"]`

Individual token counts:
* `"##u"` = 5, `"##g"` = 3, `"h"` = 2, `"p"` = 2, `"##n"` = 2, `"b"` = 1, `"##s"` = 1

**Step 2 — Calculate the WordPiece score for neighboring pairs:**
$$\text{Score}(a, b) = \frac{\text{freq}(a, b)}{\text{freq}(a) \times \text{freq}(b)}$$

| Pair | Raw Count | Score Calculation | Score |
| :--- | :---: | :--- | :---: |
| `("##u", "##g")` | **3** *(highest count!)* | `3 / (5 × 3)` | `0.20` |
| `("h", "##u")` | 2 | `2 / (2 × 5)` | `0.20` |
| `("p", "##u")` | 2 | `2 / (2 × 5)` | `0.20` |
| `("##u", "##n")` | 2 | `2 / (5 × 2)` | `0.20` |
| `("b", "##u")` | 1 | `1 / (1 × 5)` | `0.20` |
| **`("##g", "##s")`** | 1 | `1 / (3 × 1)` | **`0.33` 🏆** |

**Step 3 — Merge the highest-SCORING pair (`"##g" + "##s" → "##gs"`):**
* Notice the big difference from BPE!
  * **BPE** would have picked `("##u", "##g")` just because its raw count is **3**.
  * **WordPiece** picks **`("##g", "##s")`** because `"##s"` **always** appears after `"##g"` — a stronger statistical bond!
* Now the words become:
  * `["h", "##u", "##gs"]`
  * `["h", "##u", "##g"]`
  * `["p", "##u", "##g"]`
  * `["p", "##u", "##n"]`
  * `["b", "##u", "##n"]`

**Step 4 — Encoding a brand-new word at runtime (Longest-Match-First):**
Once the vocabulary is trained (e.g., contains `"play"`, `"##ing"`, `"##er"`), WordPiece chops a word greedily from the left taking the **longest matching piece**:
* `"playing"` → longest match from start is `"play"`, remainder is `"##ing"` → **`["play", "##ing"]`**!

---

## 3. SentencePiece (Used in T5, LLaMA-1/2, Gemma)

Both BPE and WordPiece traditionally assume **words are separated by spaces** first.
* **Big problem:** Languages like **Japanese, Chinese, and Thai** do **NOT** use spaces between words!
  * Example (Japanese): `私はAIが好きです` *(zero spaces!)*

**SentencePiece** solves this brilliantly:
* It treats the **raw sentence as one continuous stream of characters** (no space-splitting first!).
* It even turns **spaces into a visible special symbol `▁`** (underscore-like character)!
  * Example: `"Hello world"` → `["▁Hello", "▁world"]`
  * Example: `"I love tokenization"` → `["▁I", "▁love", "▁token", "ization"]`
* To decode back to original text, just **glue all tokens together and replace `▁` with a space**! (100% lossless!)
* Note: **SentencePiece is actually a framework/library** that can run BPE or Unigram algorithm inside it.

### Worked Hand-by-Hand Example: SentencePiece
Suppose our tiny corpus has 2 short sentences: **`"hi Sam"`** and **`"hi Tom"`**.

**Step 1 — Keep raw text & replace spaces with `▁` (NO space-splitting first!):**
* `"hi Sam"` → `"▁hi▁Sam"`
* `"hi Tom"` → `"▁hi▁Tom"`

**Step 2 — Split into a raw character stream:**
* `["▁", "h", "i", "▁", "S", "a", "m"]`
* `["▁", "h", "i", "▁", "T", "o", "m"]`

**Step 3 — Merge frequent pairs (running BPE inside SentencePiece):**
* `("▁", "h")` appears **2 times** → merge into **`"▁h"`**:
  * `["▁h", "i", "▁", "S", "a", "m"]`
  * `["▁h", "i", "▁", "T", "o", "m"]`
* `("▁h", "i")` appears **2 times** → merge into **`"▁hi"`**:
  * `["▁hi", "▁", "S", "a", "m"]`
  * `["▁hi", "▁", "T", "o", "m"]`

*(With a larger corpus, `"▁Sam"` and `"▁Tom"` merge too → `["▁hi", "▁Sam"]`!)*

**Step 4 — Decode back to exact original text (100% lossless!):**
1. Glue tokens directly together: `"▁hi" + "▁Sam"` = `"▁hi▁Sam"`
2. Replace `▁` with `" "` (and strip leading space) → **`"hi Sam"`**!

*(And notice: if you feed Japanese `私はAI` with zero spaces, Steps 1–4 still work identically!)*

---

## 4. Side-by-Side Comparison

| Feature | BPE (Byte-Level BPE) | WordPiece | SentencePiece |
| :--- | :--- | :--- | :--- |
| **Merge rule** | Most frequent pair | Highest likelihood ratio $\frac{\text{freq}(ab)}{\text{freq}(a)\text{freq}(b)}$ | Runs BPE or Unigram on raw stream |
| **Continuation / space marker** | Often `Ġ` (GPT-2 byte space) | **`##`** prefix for mid-word pieces | **`▁`** prefix for spaces |
| **Needs pre-splitting by spaces?** | Usually yes (byte-level handles raw text) | Yes | **❌ No!** (Great for Japanese/Chinese!) |
| **Unknown `<UNK>` tokens?** | **None** with Byte-Level BPE | Uses `[UNK]` if char not in vocab | Rarely (supports byte fallback) |
| **Famous models** | GPT-2/3/4, RoBERTa, LLaMA-3 | **BERT**, DistilBERT | **T5**, LLaMA-1/2, Gemma |

---

## 5. When Do They Stop? (How Many Iterations?)

A super common question: *"Do we keep merging forever?"* **NO!**

Before training begins, **humans pick a `target_vocab_size`** (a hyperparameter). The algorithm simply keeps running until it hits that target!

$$\text{Number of Merges (Iterations)} \approx \text{Target Vocab Size} - \text{Starting Base Tokens} - \text{Special Tokens}$$

| Algorithm | How It Stops | Real-World Examples (Approx. Iterations) |
| :--- | :--- | :--- |
| **BPE (Byte-Level)** | **Bottom-up:** 1 merge per iteration until `vocab_size` is reached (each merge adds **+1** token) | **GPT-2:** `50,257 - 256 - 1` = **50,000 merges**<br>**GPT-4:** ~**100,000 merges**<br>**LLaMA-3:** ~**128,000 merges** |
| **WordPiece** | **Bottom-up:** 1 merge per iteration until `vocab_size` is reached | **BERT (base):** `30,522` vocab → **~29,000 merges** *(after base chars + special tokens)* |
| **SentencePiece (BPE mode)** | **Bottom-up:** merges pairs on raw stream until `vocab_size` is reached | **LLaMA-2:** `32,000` vocab → **~31,500 merges** |
| **SentencePiece (Unigram mode)** | **Top-down (reverse!):** starts with a *huge* vocab (100K+) and **deletes** the least useful tokens (often ~10–20% per round) until `vocab_size` is reached | **T5:** `32,128` vocab<br>**Gemma:** `256,000` vocab |

### Why Not Merge Too Little or Too Much?
* **Too few merges** (e.g., vocab = 500): Almost character-level → sentences become **very long** and slow for Attention ($O(n^2)$).
* **Too many merges** (e.g., vocab = 2,000,000): Giant `nn.Embedding` lookup table eats **huge GPU memory**, and rare whole-phrase tokens barely appear in training!
* **Sweet spot in modern LLMs:** **`32K` to `128K` tokens** (and up to `256K` for strongly multilingual models like Gemma).

---

## Summary Key Points

* **BPE:** Repeatedly merges the **most frequent neighboring pair** (`"e" + "r" → "er"`). Byte-level BPE eliminates `<UNK>` completely!
* **WordPiece (BERT):** Merges pairs by **likelihood ratio** and marks continuations with **`##`** (e.g., `["play", "##ing"]`).
* **SentencePiece (T5/LLaMA-1/2):** Treats text as a **raw stream** with **`▁`** for spaces — works seamlessly on languages without spaces!
