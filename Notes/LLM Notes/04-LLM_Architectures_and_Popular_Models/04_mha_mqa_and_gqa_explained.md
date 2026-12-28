# 04. Attention Upgrades: MHA vs MQA vs GQA

On **Day 1**, you learned and coded **Multi-Head Attention (MHA)** from scratch → see [Day 1 — 04_multi_head_attention.md](../01-Attention_Mechanism_and_Mathematics/04_multi_head_attention.md).

In modern LLMs (**LLaMA-3, Mistral, Gemma, Qwen**), engineers discovered a simple trick to make generation **much faster and use way less GPU memory** — without hurting quality!

---

## 1. Why Was Standard MHA Too Heavy?

During text generation, the GPU stores every past token's **`K` and `V` vectors** in memory (this is called the **KV Cache**, covered deeply on Day 9).

In standard **MHA** with **32 heads** and **128K tokens**:
* Storing **32 separate `K` heads** AND **32 separate `V` heads** for *every token* across *every layer* eats **tens of gigabytes of VRAM**!

> **Brilliant question:** *"Do all 32 Query heads REALLY need their own private K and V heads? What if some Query heads **share** the same K and V?"*

![MHA vs MQA vs GQA Attention](./assets/mha_mqa_gqa_comparison.jpg)

---

## 2. The 3 Attention Variants (With `8 Query Heads` Example)

### 1. MHA — Multi-Head Attention (2017 Original)
* **8 `Q` heads** → **8 `K` heads** & **8 `V` heads** *(1-to-1 pairing!)*
* **Analogy:** 8 students, each carrying their **own private copy** of the textbook (`K, V`).
* **Pros:** Maximum flexibility & expressive power.
* **Cons:** **Biggest KV cache memory** & slowest token generation.
* **Used in:** Original 2017 Transformer, BERT, GPT-2, GPT-3.

### 2. MQA — Multi-Query Attention (2019 Speedup)
* **8 `Q` heads** → **ONLY 1 shared `K` head** & **1 shared `V` head**!
* **Analogy:** 8 students all looking at **1 single shared textbook** on the table.
* **Pros:** **8× smaller KV cache!** Super fast inference!
* **Cons:** Slight drop in quality/accuracy on very complex tasks (1 textbook can feel too cramped!).
* **Used in:** PaLM, Falcon, StarCoder.

### 3. GQA — Grouped Query Attention (2023 Sweet Spot! 🏆)
* Split the **8 `Q` heads** into **groups** (e.g., **2 groups of 4** or **4 groups of 2**).
* Each **group shares 1 `K, V` head**!
* **Analogy:** 8 students working in **pairs or small tables** — each table shares 1 textbook!
* **Pros:** **Almost the speed/memory savings of MQA** + **almost the exact quality of MHA!**
* **Used in:** **LLaMA-2 70B, ALL LLaMA-3 models, Mistral, Qwen-2/2.5, Gemma!**

```
MHA (8 Q : 8 KV)      MQA (8 Q : 1 KV)         GQA (8 Q : 2 KV)
Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8   Q1 Q2 Q3 Q4 Q5 Q6 Q7 Q8    [Q1 Q2 Q3 Q4]  [Q5 Q6 Q7 Q8]
│  │  │  │  │  │  │  │     \  \  \  |  /  /  /  /          │              │
K1 K2 K3 K4 K5 K6 K7 K8              K1                    K1             K2
V1 V2 V3 V4 V5 V6 V7 V8              V1                    V1             V2
```

---

## 3. Side-by-Side Comparison

| Metric (`h_Q = 32` example) | MHA | MQA | GQA (`8` groups) |
| :--- | :---: | :---: | :---: |
| **Query heads (`Q`)** | 32 | 32 | 32 |
| **Key/Value heads (`K, V`)** | **32** | **1** | **8** |
| **KV Cache Memory** | `100%` *(huge)* | **`3.1%`** *(tiny!)* | **`25%`** *(4× smaller!)* |
| **Model Quality** | Best | Slight drop | **Nearly identical to MHA!** |
| **Real Example** | GPT-2 / GPT-3 | PaLM / Falcon | **LLaMA-3 8B** (`32 Q, 8 KV`) |

> **Interview-Critical Insight — Why Shrinking KV Heads Speeds Up Tokens/Sec:**
> * During autoregressive token generation (**decode phase**), GPUs are usually **memory-bandwidth bound** (limited by how fast they can read the KV cache from VRAM), **NOT** compute-bound!
> * Cutting KV heads from `32 → 8` (GQA) shrinks the KV cache **4×**, meaning **4× less data read per generated token** AND **4× more concurrent users** can fit on the same GPU!

---

## Summary Key Points

* **MHA:** Every `Q` head has its own `K, V` head (best quality, heaviest memory).
* **MQA:** All `Q` heads share **1** `K, V` head (tiny memory, slight quality drop).
* **GQA:** Small groups of `Q` heads share `K, V` heads (**4× smaller KV cache with MHA-level quality!**) — the modern standard!
