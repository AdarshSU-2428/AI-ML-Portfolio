# 02. Data Cleaning, Deduplication & Quality Filtering

Imagine pouring **100 truckloads** of raw text scraped from the internet onto your floor. Before feeding a single token to a Transformer, you must **wash, deduplicate, and grade** it — typically throwing away **80%–95%** of the raw data!

---

## 1. Data Cleaning & Normalization

Raw web text is full of invisible junk that wastes tokens and confuses the model.

### Common Cleaning Steps (With Real Examples!)

| Step | Dirty Raw Text | After Cleaning |
| :--- | :--- | :--- |
| **Strip HTML / JS / CSS** | `<p>Hello <b>world</b>!</p><script>x=1</script>` | `Hello world!` |
| **Remove boilerplate** | `Home \| About \| Accept Cookies \| Subscribe...` + article | Keep only the article! |
| **Fix Unicode / encoding** | `cafÃ©` or weird control chars `\x00\u200b` | `café` (via UTF-8 & **Unicode NFC** normalization) |
| **Normalize whitespace** | `"Hello     \n\n\n\n   world"` | `"Hello\n\nworld"` |
| **Language identification** | Mixed random spam in wrong language | Tag with `fastText` / `langid` & keep target languages |
| **Remove empty / broken rows** | `""`, `"   "`, `"404 Not Found"`, `"Enable JavaScript"` | Dropped completely! |

### Real-World Analogy: Washing Vegetables Before Cooking 🥕
You wouldn't toss muddy, unpeeled potatoes straight into a curry. Cleaning removes the dirt (`HTML`), stickers (`cookie banners`), and rotten spots (`404 pages`) while keeping the real nutrition!

> **Subtle Interview Tip — Don't Over-Normalize!**
> Unlike classic NLP (where people blindly lowercased everything and stripped punctuation/stopwords), **modern LLMs MUST keep capitalization, punctuation, and formatting!** Why? Because `"Apple"` (company) ≠ `"apple"` (fruit), and Python code literally breaks if you strip indentation or colons!

---

## 2. Deduplication (Removing Copies & Near-Copies)

The internet is **shockingly repetitive**:
* The same news article gets reposted on 50 websites.
* E-commerce sites repeat the exact same footer/privacy policy on 10,000 pages.
* GitHub forks copy the same repository hundreds of times!

### Why Duplicates Hurt LLMs Severely
1. **Memorization instead of learning:** If an LLM sees the exact same paragraph 100 times, it memorizes it word-for-word instead of learning general language!
2. **Wasted GPU money & compute:** Paying millions of dollars to train on copies of the same text!
3. **Privacy risk:** Memorized duplicates make it *far* more likely for the model to regurgitate someone's personal info verbatim!
4. **In fact:** Studies show deduplicating web data can make a **smaller model match a much larger model** in quality!

### The Two Levels of Deduplication

#### Level A: Exact Deduplication (Easy & Fast!)
* Normalize slightly (trim spaces), compute a cryptographic hash (like **SHA-256** or Python `set()`), and drop any document whose hash you've already seen.
* **Catches:** Identical copies (`"Buy now!"` == `"Buy now!"`).
* **Misses:** Almost-identical copies where **just 1 word or date changed**!
  * Doc 1: `"Updated Jan 1: Scientists discovered a new battery..."`
  * Doc 2: `"Updated Jan 2: Scientists discovered a new battery..."`
  * *(Different SHA-256 hashes — even though 99% of the text is identical!)*

#### Level B: Near-Duplicate (Fuzzy) Deduplication — **MinHash + LSH**
How do you catch near-duplicates across **1 billion web pages** without doing $10^{18}$ slow pairwise comparisons?

1. **Shingling (n-grams):** Break each document into overlapping chunks of words (e.g., 5-word shingles).
2. **Jaccard Similarity Intuition:**
   $$J(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{\text{shared chunks}}{\text{total unique chunks}}$$
   * If `J(A, B) > 0.8` (80% overlap!), treat Doc B as a **near-duplicate** and drop it!
3. **MinHash:** Compresses each giant document's set of shingles into a **tiny fixed-size signature** (e.g., 128 numbers) that approximates Jaccard similarity.
4. **LSH (Locality-Sensitive Hashing):** Puts similar MinHash signatures into the **same bucket** so you only compare documents inside the same bucket — **blazing fast at billion-page scale!**

* **Real-World Analogy:** Checking if two essays are plagiarized by comparing **overlapping 5-word fingerprints** stored in smart filing cabinets (`LSH buckets`) instead of reading every pair of essays side by side!

> **Bonus — Line-level / Paragraph-level dedup:** Even inside *unique* web pages, repeated boilerplate lines like `"All rights reserved."` or `"Click here to subscribe!"` are often stripped out!

---

## 3. Quality Filtering & Data Selection

Even after cleaning and deduplication, plenty of pages are unique **and still terrible** (SEO keyword spam, machine-translated gibberish, bot-generated ads).

There are **3 main layers of quality filtering**:

### Layer 1: Heuristic (Rule-Based) Filters — Fast & Cheap!
Simple sanity checks run at massive speed:
* **Length filter:** Drop documents that are way too short (e.g., `< 50` chars: `"Click OK"`) or abnormally giant.
* **Symbol / punctuation ratio:** Drop pages that are 60% `#`, `@`, `|`, or random emojis.
* **Repetition filter:** Drop text repeating the same line/word (`"cheap shoes cheap shoes cheap shoes..."`).
* **Alpha/digit ratio:** Drop garbage logs like `"0x4f 9912 001a 8832..."`.
* **Stopword check:** Real English prose naturally contains common words like `the`, `is`, `of`, `and` — keyword spam often doesn't!

### Layer 2: Perplexity Filtering
* Run a **small, fast reference language model** over each document and measure its **perplexity** (how "surprised" the model is by the text — covered deeply on Day 6 & 8!).
* **Very high perplexity** = random gibberish / corrupted text → **drop!**
* **Extremely low perplexity** = ultra-repetitive boilerplate (`"aaaaaa..."` or `"the the the..."`) → **drop!**
* Keep the **healthy middle band**!

### Layer 3: Classifier-Based Filtering (Model-Based Quality Scoring!)
The secret weapon behind modern high-quality datasets like **FineWeb-Edu** and **LLaMA-3**:
* Train a **fast classifier** (e.g., small BERT/RoBERTa or logistic regression) to score every web page from **`0` (low value)** to **`5` (educational, textbook-quality)**!
  * Example score `0`: *"Top 10 celebrity outfits you WON'T believe! Click slide 3!"* → **Drop!**
  * Example score `4–5`: *"Photosynthesis converts light energy into chemical energy inside chloroplasts..."* → **Keep!**
* **Real-world impact:** Filtering web data with an educational classifier dramatically boosts reasoning & knowledge benchmarks (like **MMLU** and **ARC**) with **the exact same training compute**!

---

## Summary Key Points

* **Cleaning** removes HTML, scripts, boilerplate, broken encodings, and empty rows — **without** blindly lowercasing or stripping punctuation/indentation!
* **Deduplication** stops memorization and wasted GPU compute:
  * **Exact:** SHA-256 hashing
  * **Fuzzy / Near-dup:** **MinHash + LSH** approximating Jaccard similarity
* **Quality filtering** stacks **Heuristic rules → Perplexity filtering → Classifier scoring** (e.g., FineWeb-Edu) to keep only the smartest text.
