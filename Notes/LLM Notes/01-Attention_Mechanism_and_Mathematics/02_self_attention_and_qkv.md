# 02. Self-Attention & Query, Key, Value (Q, K, V)

In **Encoder–Decoder Attention** (Note 01), the *decoder* looked at the *encoder* to translate between two sentences.

In **Self-Attention**, something even cooler happens:
> **Every word in a sentence looks at every other word in the *same* sentence** to better understand its own true meaning in context!

---

## 1. Why Do Words Need to Look at Each Other?

In human language, **a word's meaning changes completely depending on the words around it.**

### Real-World Example 1: The Ambiguous Word "Bank"
* Sentence A: *"I walked along the **river bank**."* → `bank` = land beside water
* Sentence B: *"I deposited money in the **bank**."* → `bank` = financial institution

If a model only looks at the word `"bank"` in isolation, it gives `"bank"` the **same static vector** in both sentences. With **Self-Attention**, `"bank"` looks around:
* In Sentence A, it pays strong attention to **`river`** → learns it means *river bank*.
* In Sentence B, it pays strong attention to **`deposited`** and **`money`** → learns it means *financial bank*.

### Real-World Example 2: Resolving Pronouns ("it")
Look at these two nearly identical sentences:
* *"The animal didn't cross the street because **it** was too **tired**."* → `"it"` refers to **`animal`**!
* *"The animal didn't cross the street because **it** was too **wide**."* → `"it"` refers to **`street`**!

Notice how changing **just one word** (`tired` vs `wide`) changes what `"it"` means! Self-attention lets `"it"` directly ask the rest of the sentence: *"Who are you talking about?"*

```
"The  animal  didn't  cross  the  street  because  it  was  too  tired."
        ▲                                           │
        └───────── Strong Attention (0.75) ─────────┘   (because of "tired"!)

"The  animal  didn't  cross  the  street  because  it  was  too  wide."
                                    ▲               │
                                    └─ Strong (0.75)┘   (because of "wide"!)
```

---

## 2. What Are Query (Q), Key (K), and Value (V)?

To let every word look at every other word mathematically, Attention gives **every single word three roles** (three vectors):
1. **Query ($Q$):** *"What am I looking for?"*
2. **Key ($K$):** *"What label/tag do I advertise so others can match me?"*
3. **Value ($V$):** *"What actual information/meaning do I carry if someone picks me?"*

### Real-World Analogy 1: Searching on YouTube 🎬
Imagine you open YouTube to learn Python:

| Concept | YouTube Analogy | In Self-Attention |
| :--- | :--- | :--- |
| **Query ($Q$)** | What you type in the search bar: *"Python beginner tutorial"* | The question the current word is asking |
| **Key ($K$)** | The video **titles / tags** on YouTube | The label describing what each word offers |
| **Value ($V$)** | The actual **video content** you watch | The actual information passed forward |

How YouTube works:
1. Compare your **Query** against every video's **Key** (title/tags).
2. Videos with matching titles get **high match scores** (e.g., 90% relevant); unrelated cooking videos get **low scores** (0.1%).
3. You watch (blend together) the **Values** (content) of the best-matching videos!

### Real-World Analogy 2: A Library Shelf 📚
* **Query:** The topic on your notebook (*"I need a book about gravity"*).
* **Key:** The title printed on each book's **spine**.
* **Value:** The actual **knowledge written inside** the book once you pull it off the shelf.

![Query Key Value Analogy](./assets/qkv_analogy_diagram.jpg)

---

## 3. How Are Q, K, and V Matrices Generated?

You might wonder: *"Where do the Q, K, and V numbers come from? Do humans write them by hand?"*

**NO!** The neural network **learns** them automatically during training using three simple **linear layers (weight matrices)** — just like the `y = XW` layers you already know from Deep Learning!

Suppose our input sentence has **$n$ words (tokens)**, and each word is represented as an embedding vector of size **$d_{\text{model}}$**.
So we stack all word vectors into one input matrix **$X$** of shape **$(n, d_{\text{model}})$**.

We multiply $X$ by three **learnable weight matrices**:
* $W_Q$ — shape $(d_{\text{model}}, d_k)$
* $W_K$ — shape $(d_{\text{model}}, d_k)$
* $W_V$ — shape $(d_{\text{model}}, d_v)$

This produces:

$$Q = X W_Q \qquad K = X W_K \qquad V = X W_V$$

```
                         ┌──►  × W_Q (learnable)  ──►  Q  (n × d_k)  "What I'm looking for"
                         │
Input Matrix X           ├──►  × W_K (learnable)  ──►  K  (n × d_k)  "What I advertise"
 (n × d_model)           │
                         └──►  × W_V (learnable)  ──►  V  (n × d_v)  "What info I carry"
```

> **In PyTorch terms (just to connect to DL!):**
> `W_Q`, `W_K`, and `W_V` are literally three `nn.Linear(d_model, d_k, bias=False)` layers!

### Why Do We Use 3 Separate Matrices Instead of Just Using $X$ Directly?
Because a word plays **3 different jobs at the same time**:
* What a word **looks for** (`Q`) is different from what it **advertises** (`K`), which is different from the **raw meaning** it contributes (`V`).
* For example, the pronoun `"it"` looks for a **noun** (`Q`), advertises itself as a **pronoun** (`K`), and passes on a placeholder signal (`V`).

Having 3 separate learnable matrices lets the model specialize each role during backpropagation!

---

## 4. Tiny Worked Example: Generating Q, K, and V

Let's use a super simple 3-word sentence: **`["Cats", "chase", "mice"]`**
* Number of words: **$n = 3$**
* Embedding size: **$d_{\text{model}} = 4$**
* Projected size: **$d_k = d_v = 2$**

Suppose our input embedding matrix $X$ (shape `3 × 4`) is:

```
         Dim1  Dim2  Dim3  Dim4
Cats   [  1,    0,    1,    0  ]
chase  [  0,    2,    0,    2  ]
mice   [  1,    1,    0,    1  ]
```

And suppose the model has learned these weight matrices (each shape `4 × 2`):

```
W_Q (4 × 2)          W_K (4 × 2)          W_V (4 × 2)
[ 1,  0 ]            [ 1,  1 ]            [ 1,  0 ]
[ 0,  1 ]            [ 0,  1 ]            [ 0,  1 ]
[ 1,  1 ]            [ 0,  1 ]            [ 0,  1 ]
[ 0,  1 ]            [ 1,  0 ]            [ 1,  0 ]
```

Now multiply $X$ by each matrix (`(3 × 4) @ (4 × 2) = (3 × 2)`):

* **Row 1 ("Cats") in $Q = X W_Q$:**
  * Col 1: $(1\times 1)+(0\times 0)+(1\times 1)+(0\times 0) = 2$
  * Col 2: $(1\times 0)+(0\times 1)+(1\times 1)+(0\times 1) = 1$
  * → `Cats` Query = `[2, 1]`

Doing this for all 3 rows gives:

```
Q = X W_Q (3 × 2)      K = X W_K (3 × 2)      V = X W_V (3 × 2)
Cats   [ 2,  1 ]       Cats   [ 1,  2 ]       Cats   [ 1,  1 ]
chase  [ 0,  4 ]       chase  [ 2,  2 ]       chase  [ 2,  2 ]
mice   [ 1,  2 ]       mice   [ 2,  2 ]       mice   [ 2,  1 ]
```

Notice the magic: **Every single word now has its own Q, K, and V vector — computed in ONE single parallel matrix multiplication!** No loops needed!

---

## Summary Key Points

* **Self-Attention:** Every word in a sentence attends to every other word in the **same** sentence to capture context (e.g., *river bank* vs *money bank*, pronoun `"it"`).
* **Q, K, V Roles:**
  * **Query ($Q$):** What I'm looking for (YouTube search text).
  * **Key ($K$):** What label I advertise (video title/tags).
  * **Value ($V$):** What actual info I carry (video content).
* **How They're Generated:** Multiply input matrix $X$ by three learnable weight matrices: $Q = XW_Q$, $K = XW_K$, $V = XW_V$.
* **Massive Advantage:** All tokens are processed together in parallel using fast GPU matrix multiplications!
