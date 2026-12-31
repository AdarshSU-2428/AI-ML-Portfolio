# 03. Training Loop, Optimizers, LR Schedules & Checkpoints

Now let's connect the **data** (Day 5), the **model** (Days 1–4), and the **loss** (Note 02) inside the actual **LLM Pretraining Loop**!

---

## 1. The 6-Step Pretraining Loop

Every single LLM in the world (from a 1M toy model to LLaMA-3 405B!) repeats this exact loop:

```python
for step in range(max_steps):
    x, y = get_batch("train")                  # 1. Fetch packed (B, T) inputs & shifted targets
    logits = model(x)                          # 2. Forward pass -> (B, T, V)
    loss = F.cross_entropy(logits.view(-1, V), y.view(-1))  # 3. Compute loss
    optimizer.zero_grad()                      # 4. Clear old gradients
    loss.backward()                            # 5. Backpropagation (compute new gradients)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # 5b. Gradient Clipping!
    optimizer.step()                           # 6. Update weights (+ LR scheduler step!)
```

### Why Gradient Clipping (`max_norm = 1.0`)?
* During massive LLM training, an occasional weird/noisy batch can cause a sudden **gradient spike** that ruins thousands of hours of training!
* **Gradient clipping** says: *"If the total length of the gradient vector exceeds `1.0`, shrink it back down to `1.0` (keeping its direction)!"* — like a **shock absorber** on a car!

### Gradient Accumulation (Simulating Huge Batch Sizes!)
Real LLMs train with **huge effective batch sizes** (e.g., **0.5M to 4M tokens per optimizer step!**) for smooth gradients.

**Real-World Analogy — Carrying 32 Bricks Upstairs 🧱:**
* Can only hold **8 bricks** at once? Don't drop everything (`CUDA OOM`) — make **4 trips of 8 bricks**, pile them into one basket (`p.grad`), and only build the wall (**`optimizer.step()`**) once all 32 bricks are there!

In PyTorch, `loss.backward()` **ADDS (`+=`)** new gradients to `.grad` instead of overwriting them!
```python
accum_steps = 4
optimizer.zero_grad()

for i in range(accum_steps):          # 4 tiny trips of micro_batch = 8
    x, y = get_batch(batch_size=8)
    logits = model(x)
    loss = F.cross_entropy(logits.view(-1, V), y.view(-1))
    (loss / accum_steps).backward()   # divide by 4, then ADD grads to .grad!

optimizer.step()                      # update weights ONCE using all 32!
```
* **Why divide by `accum_steps` (`loss / 4`)?** Each micro-batch averages its own 8 gradients. Without dividing by `4`, adding 4 averages gives a **4× too large** update! With `loss / 4`, $\frac{\bar{g}_1+\bar{g}_2+\bar{g}_3+\bar{g}_4}{4} = \frac{\text{sum of all 32}}{32}$ — **mathematically identical** to a real batch of 32, with peak activation VRAM for only **`8`**!

---

## 2. Optimizers: Why Modern LLMs Use **AdamW**

* **SGD:** Updates every weight with the same LR (`w = w - lr * grad`). Simple and tiny memory, **but too slow & unstable** for Transformers because Attention, Embeddings, and Norms have wildly different gradient scales.
* **Adam:** Tracks **2 personal running memories** for *every single parameter*:
  1. **`m` (first moment / momentum):** moving average of gradients (`beta1 = 0.9` → smooths the direction over roughly the last ~10 steps!).
  2. **`v` (second moment / variance):** moving average of squared gradients (`beta2 = 0.95` → adapts step size so big noisy gradients take smaller, safer steps!).
* **AdamW (The LLM Standard — Decoupled Weight Decay!):**
  * **Old Adam (subtle bug):** Added `weight_decay * w` *inside* the gradient `g`, so it got divided by $\sqrt{v}$ — weights with huge gradients barely got shrunk, while quiet weights got over-shrunk!
  * **AdamW ("W" = decoupled Weight decay):** Separates them cleanly for stronger, fairer regularization:
    ```python
    w = w - lr * weight_decay * w                  # 1. Clean direct weight shrinkage
    w = w - lr * m_hat / (sqrt(v_hat) + eps)       # 2. Normal Adam adaptive update
    ```
  * **Common LLM Hyperparameters:**
    * **`beta1 = 0.9`:** Momentum averages ~10 recent steps.
    * **`beta2 = 0.95`:** Variance averages ~20 recent steps *(lowered from default `0.999` so `v` reacts faster to gradient spikes!)*.
    * **`weight_decay = 0.1`:** Gentle shrinkage each step *(typically set to `0` for `LayerNorm/RMSNorm` & biases!)*.
    * **`eps = 1e-8`:** Tiny safety term preventing division by zero.

> **Interview-Critical Memory Fact — Why AdamW Is Heavy (`8 bytes / param`):**
> * Every `FP32` float = **`4 bytes`**. For **every trainable parameter**, AdamW stores **both `m` (`4 B`) and `v` (`4 B`)** = **`8 extra bytes / param`**!
> * For a **`7B`** model: `7B × 8 bytes =` **`56 GB` VRAM** *just for optimizer states* — on top of weights and gradients! *(Full breakdown in Note 05!)*

---

## 3. Learning-Rate Scheduling (Warmup + Cosine Decay)

Using one fixed learning rate wastes training quality:
* Too **high** early → explodes!
* Too **high** late → bounces around the minimum and never settles!

![LLM Learning Rate Schedule](./assets/lr_warmup_cosine_decay.jpg)

So **almost every LLM uses Linear Warmup + Cosine Decay** (recall Stage 2 Annealing from [Day 5 — Note 04](../05-LLM_Data_Collection_and_Preprocessing/04_formatting_packing_splits_and_data_mixing.md)):

1. **Linear Warmup (first ~1–2% of steps):** Start at `LR = 0` and ramp straight up to **Peak LR** (e.g., `3e-4` for small models). Prevents wild updates while weights & Adam's `m, v` stats are still cold!
2. **Cosine Decay (remaining ~98%):** Smoothly lower LR along a cosine curve down to **`min_lr` (~10% of Peak LR)** so the model settles gently into a sharp, low-loss valley!
3. *(Modern twist — **WSD: Warmup-Stable-Decay**)*: Hold peak LR flat while broad pretraining runs, then decay sharply right when switching to ultra-clean **annealing** data!

---

## 4. Checkpointing (Saving Your Life From Crashes!)

Training a real LLM across thousands of GPUs for weeks means **hardware WILL fail** (GPU errors, power drops, OOMs)!

A **proper training checkpoint** saves **ALL** of these (not just model weights!):
1. **`model.state_dict()`** — current weights
2. **`optimizer.state_dict()`** — AdamW's `m` & `v` momentum buffers! *(If you forget this, loss spikes hard upon resuming!)*
3. **`scheduler.state_dict()`** — exact learning-rate curve position
4. **`step` / `epoch` & dataloader offset** — exact batch to resume from
5. **Random number generator (RNG) state** — reproducibility

> **Bonus win:** Keeping periodic checkpoints also lets you compare **early vs mid vs late** checkpoints on validation loss & pick the best one before overfitting!

---

## Summary Key Points

* **Training loop:** forward → shifted cross-entropy loss → backward → **gradient clipping (`1.0`)** → **AdamW** step → LR schedule step.
* **Gradient accumulation** simulates huge batch sizes on limited GPU memory.
* **Linear Warmup + Cosine Decay** keeps early steps safe and polishes final convergence (pairs naturally with Day 5 Stage 2 Annealing!).
* **Checkpoints** must save **weights + optimizer state + LR scheduler + step count + RNG state** to resume cleanly after crashes.
