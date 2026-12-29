# 05. Complete Day 5 Summary & Data Pipeline Cheat Sheet

Everything from **Day 5 — LLM Data Collection & Preprocessing** on **one single page**!

---

## 1. The Complete LLM Data Funnel (End-to-End View)

```
  100%  Raw Sources: Web (Common Crawl) + Books + Papers + Code + Licensed Data
   │
   ▼  2. Cleaning & Normalization (strip HTML/JS/ads, fix Unicode, lang filter)
  ~50%  Clean Readable Text
   │
   ▼  3. Deduplication (Exact SHA-256 + Fuzzy MinHash/LSH)
  ~25%  Unique Documents (no wasted compute / less memorization!)
   │
   ▼  4. Quality Filtering (Heuristics → Perplexity → Classifier like FineWeb-Edu)
  ~10%  High-Value Educational Text
   │
   ▼  5. Safety & Decontamination (PII redaction, toxicity filter, 13-gram check)
  ~8%   Safe, Private, Uncontaminated Text
   │
   ▼  6. Data Mixing + Document-Level Split + Pre-Tokenize + Pack (<EOS>)
  Ready!  Clean Memory-Mapped Token Chunks  ──►  Day 6: Pretraining!
```

*(Exact percentages vary by source & strictness — the big takeaway is that **throwing away low-quality data makes LLMs dramatically smarter!**)*

---

## 2. Quick Analogies & Interview Concepts Recap

| Concept | Simple Analogy / Core Interview Takeaway |
| :--- | :--- |
| **Garbage In, Garbage Out** | Data quality beats minor architecture tweaks |
| **Code in Pretraining** | Boosts logical reasoning & math even on non-code tasks |
| **Synthetic Data & Model Collapse** | Teacher→Student scales cleanly **only with human anchoring & verifiers**; recursive AI-on-AI training degrades into **Model Collapse** |
| **Over-Normalization Trap** | Don't blindly lowercase or strip punctuation/indentation (breaks code & proper nouns!) |
| **Exact vs Near Deduplication** | SHA-256 catches exact copies; **MinHash + LSH** catches near-duplicates via Jaccard similarity |
| **Quality Filtering Stack** | Heuristic rules → Perplexity band → Classifier scoring (e.g., FineWeb-Edu) |
| **PII & Toxicity Trade-off** | Redact PII (`<EMAIL>`); avoid **over-filtering** medical/historical/dialectal text |
| **Data Contamination** | Benchmark test questions leaking into training (fake high scores!); fix with **13-gram decontamination** |
| **Dataset Packing** | Removes wasted `<PAD>` tokens (~100% GPU utilization); use **document-level masking** to stop cross-doc leakage |
| **Splits** | Always split at **document level** (after dedup) to prevent train/val leakage |
| **Temperature Sampling** | $q_i \propto p_i^\alpha$ upsamples smaller high-value domains (papers, code) vs giant web dumps |

---

## 3. Day 5 Theory Checklist Coverage

Every single item from Day 5 of `10_Day_LLM_Daily_Progress_Journal.md` is covered:

- [x] Training-data sources: web, books, papers, code and licensed datasets → *Note 01*
- [x] Web crawling and scraping (conceptual overview) → *Note 01*
- [x] Human-generated vs synthetic data → *Note 01*
- [x] Data cleaning and normalization → *Note 02*
- [x] Deduplication → *Note 02*
- [x] Quality filtering and data selection → *Note 02*
- [x] PII, toxicity and sensitive-content filtering → *Note 03*
- [x] Data contamination → *Note 03*
- [x] Formatting, tokenization and dataset packing → *Note 04*
- [x] Training, validation and test splits → *Note 04*
- [x] Data mixing and domain balancing → *Note 04*
