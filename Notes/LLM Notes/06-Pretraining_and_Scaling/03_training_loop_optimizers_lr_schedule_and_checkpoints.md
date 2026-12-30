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
* Real LLMs train with **huge effective batch sizes** (e.g., **0.5M to 4M tokens per optimizer step!**) for smooth gradients.
* If your GPU can only fit `micro_batch = 8` sequences, run **forward + backward 4 times** (`loss / 4`), letting gradients **add up**, and only call `optimizer.step()` once every 4 micro-batches!
* Effective batch size = **`8 × 4 = 32`**, with **zero extra activation memory!**

---

## 2. Optimizers: Why Modern LLMs Use **AdamW**

You already learned SGD and Adam in Deep Learning:
* **SGD:** Simple, tiny memory, but too slow & sensitive to learning rates for Transformers.
* **Adam:** Tracks **adaptive momentum (`m`)** + **variance (`v`)** for *every single parameter* → converges way faster on Transformers!
* **AdamW (The LLM Standard!):** Fixes a subtle bug in Adam by **decoupling weight decay** from the adaptive gradient update — applying L2 shrinkage cleanly straight to weights!
  * Common LLM settings: **`betas = (0.9, 0.95)`**, **`weight_decay = 0.1`**, **`eps = 1e-8`**.

> **Interview-Critical Memory Fact — Why AdamW Is Heavy:**
> For **every trainable parameter**, AdamW stores **2 extra optimizer states** (`m` and `v` in FP32):
> * **`m` (first moment / momentum):** 4 bytes per param
> * **`v` (second moment / variance):** 4 bytes per param
> * That's **8 extra bytes per parameter** just for the optimizer! *(We'll calculate full 7B VRAM in Note 05!)*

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
