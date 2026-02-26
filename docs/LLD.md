# Low-level design

## 1. Records
`MESSAGE_DTYPE` (36 bytes, identical to the C++ `Message`):
`ts:i64, order_id:u64, new_order_id:u64, price:i32, qty:i32, etype:u8, side:u8, pad:u8[2]`.
Prices are 1/10000 currency units; time is nanoseconds after midnight.

`SHARD_DTYPE` adds post-event book context (mid, spread, best and top-5 sizes)
and the tokens.

## 2. Book
`orders: id -> (side, price, qty)` plus aggregated levels per side. Python uses a
dict with a sorted price list; C++ uses `std::map`. `apply` returns the event
with side and price resolved and the best quotes *before* the event.

## 3. Tokeniser
| field | vocab | rule |
|---|---|---|
| etype | 6 | add, cancel, delete, execute, replace, trade |
| side | 2 | bid, ask |
| price | 33 | ticks from same-side best; exact to ±8, then octaves |
| size | 32 | `bit_length(q*q)`, i.e. half octaves |
| dt | 48 | `bit_length(ns)`, i.e. octaves |

## 4. Teacher
`x = Σ_f Embed_f(token_f)`, then 10 × `x + Mamba(RMSNorm(x))` with d=384,
state 16, conv 4, expand 2. Heads: next event (121 logits) and return (MLP).
The reference scan solves `h_t = a_t h_{t-1} + b_t` with a recursive parallel
prefix in O(log L) depth. With `mamba-ssm` on CUDA the fused kernels are used.

## 5. Objectives
- Pretrain: weighted sum of per-field cross-entropy for message t+1.
- Fine-tune: Huber on `return / train_rms` + 0.1 × (1 − Pearson), burn-in masked,
  head-only for the first epoch, then layer-wise LR decay 0.8.
- Distil: `0.7·MSE(student, teacher) + 0.3·Huber(student, label) + 0.05·next-event`.

## 6. Student
Embedding 64 → GRU 128 → Linear 128 → ReLU → Linear 1.
```
r = σ(W_ir x + b_ir + W_hr h + b_hr)
z = σ(W_iz x + b_iz + W_hz h + b_hz)
n = tanh(W_in x + b_in + r ⊙ (W_hn h + b_hn))
h = (1 − z) ⊙ n + z ⊙ h
```

## 7. C++ inference
- Buffers are 32-byte aligned and padded to 8 floats; no scalar tails.
- `affine` processes four rows per pass with FMA.
- sigmoid/tanh use a vectorised range-reduced `exp`.
- `step` performs no allocation.
- Non-x86 builds compile a scalar fallback.

## 8. Weight format
`"OFMS" | u32 format | u32 tokenizer | u32 n` then per tensor
`u32 len | name | u32 ndim | u32 dims[] | f32 data`.

## 9. Evaluation
IC is pooled Pearson. Intervals bootstrap whole symbol-days because overlapping
labels make per-event errors meaningless. Break-even cost is gross bps divided
by units traded, with non-overlapping 10 s positions marked at mid.

## 10. Known limits
- The student trains on windows starting from zero state but serves with state
  carried all session; long windows and burn-in narrow that gap, not remove it.
- The C++ engine scores pre-open messages too; training shards start at the open
  (the first `dt` differs).
- The baseline's OFI feature assumes a 0.01 tick.
- No queue position, latency or market impact in the cost model.
