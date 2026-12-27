# 01. What Is Tokenization & The 3 Tokenization Levels

On **Days 1 and 2**, we pretended sentences magically started as matrices of numbers like `x = torch.randn(4, 8)`.

Today on **Day 3**, we learn the **very first step** that happens when you type a message into ChatGPT, Gemini, or Claude:
> **How does raw human text (`"I love LLMs!"`) turn into numbers a Transformer can read?**

That bridge is called **Tokenization + Embeddings**!

---

## 1. What Is Tokenization & Why Is It Needed?

Neural networks **cannot read letters or words**. They only do math (`+`, `×`, `softmax`) on **numbers**.

**Tokenization** is simply:
1. **Chopping** raw text into small pieces called **tokens** (words, subwords, characters, or punctuation).
2. **Converting** each token into a unique integer **Token ID** using a dictionary (called the **Vocabulary**).

```
Raw Text:    "I love deep learning!"
                    │
                    ▼  Tokenizer splits text into tokens
Tokens:      ["I", " love", " deep", " learning", "!"]
                    │
                    ▼  Look up each token's ID in Vocabulary
Token IDs:   [40, 1842, 2769, 4673, 0]
                    │
                    ▼  Feed Token IDs into nn.Embedding(...)
Embeddings:  [[0.12, -0.45, ...], [0.88, 0.21, ...], ...]  ──► Enters Transformer!
```

### Real-World Analogy: Restaurant Menu Codes 🍽️
When you order *"Butter Chicken, Garlic Naan, Mango Lassi"*, the waiter doesn't write long sentences in the billing machine — they punch in **menu item codes**:
* `Butter Chicken` → `#104`
* `Garlic Naan` → `#212`
* `Mango Lassi` → `#309`

A **Tokenizer** is the waiter turning English into fast numeric codes (`Token IDs`)!

> **Good rule of thumb:** In English, **1 token ≈ ¾ of a word** (or about **4 characters**). So **100 tokens ≈ 75 words**.

---

## 2. The 3 Levels of Tokenization

How should we chop up a sentence? There are **3 main ways**:

```
WORD: "unbelievable"

  1. Word-Level:       [ "unbelievable" ]                           (huge vocab, <UNK> on rare words!)
  2. Character-Level:  [ "u","n","b","e","l","i","e","v","a","b","l","e" ] (tiny vocab, very long!)
  3. Subword-Level:    [ "un" , "believ" , "able" ]                 (BEST — balanced & handles rare words!)
```

### Level 1: Word-Level Tokenization
Split text wherever there is a **space or punctuation**.
* `"I love learning"` → `["I", "love", "learning"]`
* **Problem 1 (Huge vocabulary):** English has hundreds of thousands of words — plus plurals, tenses (`run`, `runs`, `running`, `runner`), names, typos, and code variables!
* **Problem 2 (Unknown words `<UNK>`):** If your dictionary only has `"happy"`, what happens when it sees `"unhappiness"` or a typo like `"hppy"`? It crashes into `<UNK>` (**lost meaning!**).

### Level 2: Character-Level Tokenization
Split text into **single characters**.
* `"unbelievable"` → `["u", "n", "b", "e", "l", "i", "e", "v", "a", "b", "l", "e"]`
* **Pros:** Tiny vocabulary (just ~100 characters!) — **never** runs into unknown words!
* **Cons:**
  * A single character like `"e"` carries **almost zero meaning** by itself.
  * Sequences become **5× longer**! Remember Attention is **$O(n^2)$**, so 5× longer text = **25× slower & more GPU memory!**

### Level 3: Subword-Level Tokenization *(The Sweet Spot — Used by ALL Modern LLMs!)*
Split **common words** into 1 token, and split **rare/long words** into meaningful reusable pieces (**Lego bricks**)!
* `"cat"` (common) → `["cat"]` *(1 token!)*
* `"unbelievable"` (longer) → `["un", "believ", "able"]` *(3 meaningful pieces!)*
* `"tokenization"` → `["token", "ization"]`
* `"running"` → `["run", "ning"]`

**Real-World Analogy: Lego Bricks 🧱**
* **Word-level:** Buying a brand-new giant molded toy for every single object (runs out of shelf space fast!).
* **Character-level:** Building a house out of grains of sand (way too many tiny pieces!).
* **Subword-level:** Building with **Lego bricks** (`un-`, `play`, `-ing`, `-able`) — a compact box of bricks can build **almost ANY word in the universe!**

---

## 3. Comparison Table

| Method | Example (`"playing"`) | Vocab Size | Sequence Length | Handles New / Rare Words? | Used in Modern LLMs? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Word-Level** | `["playing"]` | Huge (500K+) | Short | ❌ Fails (`<UNK>`) | ❌ No |
| **Character-Level** | `["p","l","a","y","i","n","g"]` | Tiny (~100) | Very Long | ✅ Yes | ❌ Rarely |
| **Subword-Level** | `["play", "ing"]` | Balanced (32K–128K) | Medium | ✅ Yes | **✅ YES (GPT, BERT, LLaMA, Gemini)** |

---

## Summary Key Points

* **Tokenization** chops text into **tokens** and maps them to integer **Token IDs**.
* **Word-level** fails on rare words (`<UNK>`); **Character-level** makes sequences way too long.
* **Subword-level** (like Lego bricks) balances vocabulary size and sequence length — used by every modern LLM!
