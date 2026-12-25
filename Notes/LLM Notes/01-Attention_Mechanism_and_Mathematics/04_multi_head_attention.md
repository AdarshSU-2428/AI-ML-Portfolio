# 04. Multi-Head Attention

You now know how **Single-Head Scaled Dot-Product Attention** works!
Now imagine you're reading this sentence:

> *"The **quick** brown fox **jumped** over the lazy dog because **it** was excited."*

Think about ALL the different relationships happening at the same time:
1. **Pronoun link:** `"it"` → `"fox"`
2. **Action/Subject link:** `"jumped"` → `"fox"`
3. **Adjective link:** `"quick"`, `"brown"` → `"fox"` and `"lazy"` → `"dog"`
4. **Cause/Emotion link:** `"excited"` → `"jumped"`

**Can ONE single attention head focus on all 4 types of relationships at once?**
Not cleanly! If one head tries to average everything together, grammar, pronouns, adjectives, and emotions get blurred into one messy score.

That's why Transformers use **Multi-Head Attention**!

---

## 1. Real-World Analogy: Reading With Different Colored Highlighters 🖍️

Imagine **4 detectives** (or 4 friends) reading the exact same police report:
* **Detective 1 (Yellow highlighter):** Only highlights **WHO did what** (subjects & verbs).
* **Detective 2 (Blue highlighter):** Only highlights **pronouns** (*he, she, it, they*) and who they point to.
* **Detective 3 (Green highlighter):** Only highlights **time & order** (*before, after, yesterday*).
* **Detective 4 (Pink highlighter):** Only highlights **emotions & tone** (*angry, excited, scared*).

At the end, all 4 detectives put their notes together on one table and a **team leader** combines their findings into one complete, crystal-clear report!

In an LLM:
* Each detective = **1 Attention Head**
* Putting their notes side-by-side = **Concatenation (`Concat`)**
* The team leader combining insights = **Final Linear Layer (`W_O`)**

![Multi-Head Attention Diagram](./assets/multi_head_attention.jpg)

---

## 2. How Multi-Head Attention Works Mathematically

Instead of running one giant attention of size $d_{\text{model}} = 512$, we split the dimension into **$h$ smaller parallel heads** (for example, **$h = 8$ heads**):

$$d_k = d_v = \frac{d_{\text{model}}}{h} = \frac{512}{8} = 64$$

> **Cool fact:** Using 8 heads of size `64` costs roughly the **same total compute** as 1 big head of size `512` — but gives the model **8 different perspectives** on the sentence!

### The 4 Steps of Multi-Head Attention:

1. **Create separate $Q_i, K_i, V_i$ for each head $i = 1, \dots, h$:**
   Each head has its own learnable projections:
   $$Q_i = X W_i^Q, \qquad K_i = X W_i^K, \qquad V_i = X W_i^V$$
   *(Each has shape $(n, d_k)$.)*

2. **Run Scaled Dot-Product Attention in parallel on every head:**
   $$\text{head}_i = \text{Attention}(Q_i, K_i, V_i)$$
   *(Each $\text{head}_i$ has shape $(n, d_v)$.)*

3. **Concatenate (glue side-by-side) all head outputs:**
   $$\text{Concat}(\text{head}_1, \text{head}_2, \dots, \text{head}_h)$$
   *(Shape returns to $(n, h \times d_v) = (n, d_{\text{model}})$!)*

4. **Multiply by one final learnable output matrix $W^O$:**
   $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) \, W^O$$
   *(Shape stays $(n, d_{\text{model}})$ — ready for the next layer!)*

```
                        Input X: (n, 512)
           ┌────────────────────┼────────────────────┐
           ▼                    ▼                    ▼
     Head 1 (64-dim)      Head 2 (64-dim)  ...  Head 8 (64-dim)
     (e.g., Grammar)      (e.g., Pronouns)      (e.g., Meaning)
      Attention()          Attention()           Attention()
           │                    │                    │
     head₁ (n, 64)        head₂ (n, 64)         head₈ (n, 64)
           └────────────────────┼────────────────────┘
                                ▼
                   Concatenate → (n, 512)
                                │
                                ▼
                 Linear Layer (× W_O: 512×512)
                                │
                                ▼
                     Final Output: (n, 512)
```

---

## 3. Single-Head vs Multi-Head Attention

| Feature | Single-Head Attention | Multi-Head Attention |
| :--- | :--- | :--- |
| **Number of viewpoints** | 1 viewpoint only | $h$ viewpoints in parallel (e.g., 8, 12, 32, 96!) |
| **What it learns** | Blends all word links into one score | Each head can specialize (grammar, pronouns, nearby words, facts, tone) |
| **Dimension per head** | $d_{\text{model}}$ (e.g., 512) | $d_k = d_{\text{model}} / h$ (e.g., 64) |
| **Final step** | Output directly | Concatenate all heads + project with $W^O$ |
| **Total compute** | Similar | Similar (because each head is smaller!) |

### Real LLM Examples (Just for Fun!)
* **Original Transformer (2017):** `d_model = 512`, `h = 8` heads (`d_k = 64`)
* **GPT-2 (Small):** `d_model = 768`, `h = 12` heads (`d_k = 64`)
* **GPT-3 (175B):** `d_model = 12,288`, `h = 96` heads (`d_k = 128`)

---

## Summary Key Points

* **Why Multi-Head?** Language has many overlapping relationships (grammar, pronouns, meaning, tone) that one single head blurs together.
* **How It Works:** Split $d_{\text{model}}$ into $h$ smaller heads → run attention in parallel → **Concatenate** → multiply by **$W^O$**.
* **Same Output Shape:** Input is $(n, d_{\text{model}})$ and output is **still $(n, d_{\text{model}})$**, which makes stacking Transformer layers effortless!
