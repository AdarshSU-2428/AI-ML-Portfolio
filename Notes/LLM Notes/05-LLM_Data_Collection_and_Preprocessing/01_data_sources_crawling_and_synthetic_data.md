# 01. Training Data Sources, Web Crawling & Synthetic Data

On **Days 1–4**, you mastered the **brain** of an LLM (Attention, Transformers, Tokenization, and Architectures like GPT, LLaMA, and MoE).

Starting today on **Day 5**, we look at the **food** that makes that brain smart: **Training Data**!

> **Core Truth of Modern LLM Engineering:**
> Architecture tweaks (like RMSNorm or SwiGLU) might boost a model by a few percent. **Better training data** is what separates a mediocre model from a world-class model (*"Garbage In, Garbage Out!"*).

For example:
* **GPT-3 (2020):** trained on ~**300 Billion** tokens.
* **LLaMA-2 (2023):** trained on **2 Trillion** tokens.
* **LLaMA-3 (2024):** trained on **15 Trillion+** carefully filtered tokens!

```
[1. Raw Sources 100%] ──► [2. Clean & Normalize] ──► [3. Deduplicate] ──► [4. Quality & Safety] ──► [5. Decontaminate] ──► [6. Pack & Tokenize (~5–15% kept!)]
```

---

## 1. Major LLM Training-Data Sources

Frontier LLMs don't read just *one* website — they blend many different types of text, because each source teaches the model a **different skill**:

| Source | Real-World Examples | What It Teaches the LLM | Pros & Cons |
| :--- | :--- | :--- | :--- |
| **1. General Web** | Common Crawl, news articles, blogs, forums (Reddit, StackExchange) | Everyday language, current concepts, diverse topics, Q&A style | **Pros:** Massive volume (trillions of words!).<br>**Cons:** Very noisy — full of ads, spam, typos, SEO junk, duplicate pages. |
| **2. Books** | Novels, textbooks, non-fiction, public-domain libraries (Project Gutenberg) | Long-range coherence, storytelling, deep explanations, rich vocabulary | **Pros:** High quality, long clean structure.<br>**Cons:** Harder to obtain legally (copyright concerns!). |
| **3. Scientific Papers** | arXiv, PubMed, Semantic Scholar | Technical precision, math notation, research reasoning, citations | **Pros:** Fact-dense, expert-level knowledge.<br>**Cons:** Complex LaTeX/PDF parsing (equations & tables break easily!). |
| **4. Source Code** | GitHub public repos (Python, C++, JS, SQL, etc.) | Programming **AND step-by-step logical reasoning**! | **Pros:** Strictly structured, boosts math & reasoning even on non-code tasks!<br>**Cons:** Needs license filtering, secret/API-key removal & deduplication. |
| **5. Encyclopedias / Reference** | Wikipedia, StackOverflow | Well-verified facts, clean neutral tone, clear definitions | **Pros:** Very clean & reliable.<br>**Cons:** Relatively small size compared to the full web. |
| **6. Licensed / Proprietary Data** | Publisher partnerships, private curated datasets, medical/legal corpora | Domain expertise & legally compliant commercial training | **Pros:** Clean, high-trust, lower legal risk.<br>**Cons:** Expensive to license & negotiate. |

### Why Does Adding *Code* Help Non-Coding Tasks?
This is a famous discovery in LLM research: models trained with a healthy share of **code** (often 10–20% of tokens) become **dramatically better at logical reasoning, planning, and math** — because code forces exact cause-and-effect thinking!

---

## 2. Web Crawling & Scraping (Conceptual Overview)

Since the public internet is the largest text source on Earth, teams either download **open archives** (like **Common Crawl** — a nonprofit that archives billions of web pages!) or build **web crawlers**.

### How a Web Crawler Pipeline Works
```
  Seed URLs (starting websites)
         │
         ▼
  1. Scheduler / Queue   ──► Picks next URL to visit (respects rate limits & robots.txt!)
         │
         ▼
  2. Fetcher (Downloader)──► Downloads raw HTML page (e.g., <html><nav>...</nav><p>Article</p></html>)
         │
         ▼
  3. Link Extractor      ──► Finds new links on the page & adds them back to the queue
         │
         ▼
  4. Text Extractor      ──► Strips HTML tags, CSS, JavaScript, ads & menus → keeps ONLY main text!
         │
         ▼
  Raw Text Archive (e.g., WARC / Parquet files)
```

### Real-World Example: Turning Messy HTML Into Clean Text
A raw news webpage might contain:
* `<div>Cookie Policy | Subscribe | Sign In | Menu | Home | Sports</div>`
* `<script>trackUserAnalytics(...)</script>`
* **`<article>Scientists discovered a new battery material...</article>`**
* `<footer>© 2026 NewsSite | Privacy Policy | Terms</footer>`

Tools like **Trafilatura** or **Resiliparse** strip away all the junk around the page and keep **only the real `<article>` text**!

### Important Rules & Ethics of Crawling
* **Respect `robots.txt`:** Websites publish rules stating which bots are allowed to crawl which pages.
* **Rate limiting:** Don't hammer a small server with 1,000 requests/second (treat it politely!).
* **Copyright & Terms of Service:** Always check whether data can legally be used for commercial model training.

---

## 3. Human-Generated vs Synthetic Data

As frontier LLMs run out of clean *new* human text on the internet, **synthetic data** has become a major ingredient in modern training pipelines (e.g., Phi, LLaMA-3, DeepSeek, Qwen).

### Human-Generated Data
* Written directly by real people: books, Wikipedia, arXiv, StackOverflow, real chats.
* **Strengths:** Natural diversity, grounded in real-world experience, authentic mistakes & nuances.
* **Weaknesses:** Expensive & slow to create, finite supply, often messy/noisy.

### Synthetic Data
* **Generated by another strong AI model** (a "Teacher" model creates textbooks, math problems with step-by-step solutions, code exercises, or cleaned rewrites for a smaller "Student" model!).
* **Real-World Example (Textbook-style data — Microsoft Phi!):**
  * Instead of feeding noisy Reddit comments, ask a strong LLM: *"Write a crystal-clear textbook chapter explaining recursion with 3 worked Python examples."*
  * Tiny models trained on curated synthetic textbooks rival models **10× larger** trained on raw web junk!
* **Strengths:**
  * Easy to scale to billions of tokens
  * Can target **weak spots** (e.g., generating 100K hard algebra proofs!)
  * Clean formatting, zero PII leaks (usually!)
* **Weaknesses:**
  * Can **inherit the Teacher model's biases & hallucinations**
  * Less diverse/creative than messy human text if overused

> **Interview-Critical Concept — Model Collapse:**
> * What happens if Generation 2 LLM trains mostly on Generation 1 LLM's outputs, and Generation 3 trains on Generation 2's outputs?
> * Over repeated generations, the model loses rare facts, diversity shrinks, errors compound, and output quality **degrades toward bland, repetitive garbage** — this is called **Model Collapse**!
> * **Fix:** Always anchor training with **real human data** and **verify synthetic data** (e.g., run unit tests on generated code, check math answers with a calculator/verifier!).

### Quick Comparison Table

| Dimension | Human-Generated Data | Synthetic Data |
| :--- | :--- | :--- |
| **Created by** | Real people | Strong AI ("Teacher") models |
| **Diversity & richness** | Very high | Lower unless carefully prompted |
| **Noise / PII risk** | Often high (needs heavy cleaning) | Much cleaner by design |
| **Targeted reasoning / math** | Hard & slow to collect | Easy to generate at scale (with verifiers!) |
| **Main risk** | Finite supply, copyright, noise | Hallucination inheritance & **Model Collapse** |

---

## Summary Key Points

* **Data quality beats minor architecture tweaks:** Modern LLMs blend web, books, scientific papers, code, encyclopedias, and licensed data.
* **Code boosts reasoning** even for non-coding tasks.
* **Web crawling pipeline:** Download HTML → respect `robots.txt` & rate limits → strip boilerplate/scripts → extract main article text.
* **Synthetic data** scales cleanly for math/code/textbooks (especially when **verified**), but recursively training on unverified AI output causes **Model Collapse**.
