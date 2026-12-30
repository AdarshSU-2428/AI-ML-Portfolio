# 04. Scaling Laws, Chinchilla Principle & Compute-Optimal Training

Suppose your company gives you **$1 Million in GPU budget** to train an LLM from scratch.
You face a classic million-dollar question:
> **Should you train a GIANT model on a small dataset, or a SMALLER model on a massive dataset?**

That exact trade-off is answered by **Scaling Laws** and the **Chinchilla Principle**!

---

## 1. The 3 Knobs of LLM Scaling

Every pretraining run is governed by **3 numbers**:
* **`N`** = Number of model parameters (e.g., `8B`, `70B`, `175B`)
* **`D`** = Number of training tokens (e.g., `300B`, `1.4T`, `15T`)
* **`C`** = Total training compute in **FLOPs** (floating-point operations)

### The Famous Compute Rule of Thumb:
$$C \approx 6 \times N \times D$$

**Where does the `6` come from?** *(Classic AI Engineer interview question!)*
* For every parameter and every token:
  * **Forward pass:** **`2`** FLOPs (1 multiply + 1 add)
  * **Backward pass:** **`4`** FLOPs (~2× forward pass: gradients w.r.t. activations + weights)
  * **Total:** `2 + 4 =` **`6 × N × D` FLOPs**!

**(Example: Training a `70B` model on `1.4T` tokens takes $6 \times (7\times 10^{10}) \times (1.4\times 10^{12}) \approx \mathbf{5.9 \times 10^{23}}$ FLOPs!)**()

---

## 2. Scaling Laws (Kaplan et al., 2020)

OpenAI researchers discovered something astonishing:
> **Test loss drops predictably as a smooth *power law* whenever you scale `N`, `D`, and `C` together!**

* On a log–log graph, loss vs compute forms a **clean straight downward line**!
* **Why that matters:** You don't have to burn $50M blindly guessing — you can train tiny models (`10M`, `100M`, `1B`), plot the line, and **accurately predict** the loss of a `70B` model before launching it!
* **The Bottleneck Rule:** If you scale **ONLY** model size `N` while starving it of data `D` (or vice versa), the curve **flattens out**! You must scale both together.

---

## 3. The Chinchilla Principle (Hoffmann et al., 2022)

In 2020, **GPT-3** trained a giant **175B** model on only **300B** tokens (`~1.7` tokens/param). People assumed *"bigger model = always better!"*

In 2022, Google DeepMind tested **400+ training runs** and shocked the AI world with **Chinchilla**:
> **Earlier LLMs were massively *undertrained*! For *compute-optimal training*, you should scale `N` and `D` equally — roughly `20 tokens per parameter`!**

$$D_{\text{optimal}} \approx 20 \times N$$

![Chinchilla Scaling Laws](./assets/chinchilla_scaling_laws.jpg)

### Real-World Proof: GPT-3 vs Chinchilla vs LLaMA-3!

| Model | Params (`N`) | Tokens (`D`) | Ratio (`D / N`) | Strategy / Result |
| :--- | :---: | :---: | :---: | :--- |
| **GPT-3** (2020) | `175B` | `300B` | **`1.7`** | **Undertrained!** Too big for its data |
| **Chinchilla** (2022) | **`70B`** | **`1.4T`** | **`20`** | **Compute-optimal!** Beat GPT-3 at the *exact same compute*! |
| **LLaMA-3 8B** (2024) | **`8B`** | **`15T`** | **`1,875`!!** | **Inference-optimal (Overtrained)!** Way smaller & super cheap to serve! |

---

## 4. Compute-Optimal vs Inference-Optimal (Critical Modern Shift!)

If Chinchilla says `8B` models only need **`8B × 20 = 160B` tokens**, why did Meta train **LLaMA-3 8B** on **15 Trillion tokens (~94× more data!)**?

**Because Chinchilla only optimizes the *one-time training bill* — NOT the *serving bill*!**

### Real-World Analogy: Building a Car vs Buying Petrol Forever 🚗
* **Training cost** = buying the car **once**.
* **Inference cost** = paying for petrol every day for **millions of users chatting for years**!
* Spending extra compute once to **overtrain a tiny `8B` model** on `15T` tokens makes it:
  * **Fit on a single cheap GPU (or even a laptop/phone!)**
  * **Much faster tokens/sec**
  * **Way cheaper to serve to 100 million users!**

That's why modern open models (**LLaMA-3, Mistral, Qwen-2.5, Gemma**) **intentionally "overtrain" smaller models** far past the Chinchilla ratio!

---

## Summary Key Points

* **Compute rule:** $C \approx 6ND$ FLOPs (`2` forward + `4` backward per param per token).
* **Scaling laws:** Loss drops smoothly as a power law — letting teams predict huge-model performance from small runs.
* **Chinchilla (Compute-Optimal):** **`D ≈ 20 × N`** tokens per parameter (beat GPT-3 with a 2.5× smaller model!).
* **Modern Inference-Optimal shift:** Intentionally **overtrain smaller models** (e.g., LLaMA-3 8B on `15T` tokens) so serving millions of users is fast and cheap!
