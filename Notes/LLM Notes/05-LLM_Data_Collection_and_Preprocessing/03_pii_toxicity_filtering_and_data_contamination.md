# 03. PII, Toxicity Filtering & Data Contamination

Cleaning & quality filtering make your dataset *smarter*.
Now we make sure it is **safe, private, and scientifically honest**!

---

## 1. PII Filtering (Personally Identifiable Information)

**PII** is any information that can identify a real individual:
* Email addresses (`rahul.sharma@gmail.com`)
* Phone numbers (`+91-98765-43210`)
* Government IDs (Aadhaar, PAN, SSN, passport numbers)
* Home addresses, credit card numbers, **passwords & leaked API keys (`sk-...`)**

### Why Removing PII Is Critical
1. **Legal & privacy compliance:** Laws like **GDPR** (Europe) and **DPDP Act** (India) strictly protect personal data!
2. **Memorization risk:** LLMs can accidentally leak memorized emails, phone numbers, or API keys when prompted cleverly (*prompt extraction attacks*).

### How Teams Detect & Handle PII
* **Regex patterns:** Fast rules for structured data (emails, phone numbers, IPs, credit cards, AWS/OpenAI key prefixes).
* **NER (Named Entity Recognition) models:** Catch unstructured names & street addresses in normal sentences.
* **2 Handling Options:**
  * **Redaction / Masking (preferred!):** Replace sensitive info with placeholders while keeping the rest of the useful sentence:
    * Before: `"Contact Dr. Priya at priya@hospital.org for appointment details."`
    * After: `"Contact Dr. Priya at <EMAIL> for appointment details."`
  * **Drop the document:** If a document is packed with leaked credentials/dumps (e.g., a raw database leak on GitHub), throw the entire record away!

---

## 2. Toxicity, Hate Speech & Sensitive-Content Filtering

Raw internet forums contain **hate speech, harassment, violent threats, CSAM, self-harm encouragement, and explicit spam**.

### Common Filtering Tools
1. **Keyword / blocklist filters:** Ultra-fast check for blatantly explicit or harmful terms.
2. **Toxicity classifiers:** Small pretrained models (e.g., Perspective API-style classifiers, RoBERTa toxicity detectors) scoring text from `0.0` (safe) to `1.0` (highly toxic).
3. **NSFW / safety URL & domain filters:** Block known malicious or spam domains before even downloading them.

> **Interview-Critical Trade-Off — Over-Filtering & Dialect Bias!**
> * Naive keyword or toxicity filters can cause **unintended harm**:
>   * Dropping **valid medical, historical, or educational pages** just because they mention sensitive words (e.g., *"breast cancer"*, *"assassination of..."*).
>   * Accidentally scoring **minority dialects or slang** (like AAVE) as "toxic" at much higher rates → hurting model fairness!
> * **Best practice:** Use careful thresholds, combine context-aware classifiers instead of blind wordlists, and audit *what* gets dropped! *(Plus handle fine-grained refusal/safety behavior later during **Day 7 post-training**!)*

---

## 3. Data Contamination (The Hidden Benchmark Killer!)

**Data contamination** happens when **test/benchmark questions accidentally sneak into your training dataset**!

### Real-World Analogy: Leaked Exam Paper 📝
Imagine a student scores **99% on a final exam** — everyone thinks they're a genius.
Then you discover they **saw the exact exam questions & answer key while studying the night before!**
* Did they actually learn the subject? **NO — they just memorized the answers!**
* That's **Data Contamination**!

### How Does Contamination Happen Accidentally?
* Benchmark datasets (like **MMLU, GSM8K, HumanEval, ARC**) are publicly hosted on **GitHub, Hugging Face, blogs, and Reddit**!
* When you scrape Common Crawl & GitHub for pretraining, those exact benchmark questions **get scraped right into your training mix** without you even realizing it!

### Two Types of Contamination
1. **Exact contamination:** The exact test question appears verbatim in training.
2. **Near / Paraphrased contamination:** The test question was slightly reworded or translated, yet expresses the exact same problem.

### How Engineers Detect & Prevent It (**Decontamination**)
* **N-gram overlap check** *(industry standard — used by GPT-3, LLaMA, FineWeb!)*:
  * Split every benchmark test question into overlapping **13-word chunks (13-grams)** (or 8–13 grams).
  * If **any** training document contains the same 13-gram as a benchmark test question → **remove that training document!**
* **Embedding similarity check:** Catches paraphrased duplicates that n-gram checks miss.
* **Canary strings & private held-out benchmarks:** Modern evaluation teams keep **secret test sets** offline (or embed unique canary strings inside benchmarks so scrapers auto-exclude them!).

> **Interview-Critical Point:**
> Data contamination doesn't just make benchmark scores look fake — it **hides real regressions** and makes engineers pick the *wrong* model for production! Always decontaminate training sets against evaluation benchmarks **AND** note when you're comparing two models whose decontamination practices differ.

---

## Summary Key Points

* **PII filtering** protects privacy & prevents memorized leaks of emails, phones, IDs, and API keys using **Regex + NER** (redact with `<EMAIL>`/`<PHONE>` or drop leaked dumps).
* **Toxicity filtering** removes harmful/abusive web content — watch out for **over-filtering bias** on medical, historical, or dialectal text!
* **Data contamination** = benchmark test questions leaking into training data (inflating scores falsely). Prevent it via **13-gram overlap decontamination**, embedding similarity, and private held-out tests.
