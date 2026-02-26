# High-level design

## Goal
Predict the mid-price return 10 seconds ahead from raw level-3 order messages,
and serve that prediction per event from a small C++ model.

## Data flow

```
 ITCH capture ──► parser ──► order book ──► tokenizer ──► shards (.npy per symbol-day)
                                                              │
                        ┌─────────────────────────────────────┤
                        ▼                                     ▼
              next-event pretraining                  feature builder
              (Mamba, ~10M params)                            │
                        ▼                                     ▼
              walk-forward fine-tune  ◄── same folds ──►  LightGBM baseline
                        ▼
              distillation ──► GRU (~100K) ──► student.ofms ──► C++ engine
                        │
                        ▼
                 evaluation report (IC, confidence interval, break-even cost)
```

## Components

| Component | Responsibility | Location |
|---|---|---|
| Ingestion | Decode ITCH, rebuild the book, tokenise, write shards | `data/` |
| Teacher | Causal sequence model over message tokens | `models/backbone.py` |
| Training | Pretrain, fine-tune, distil | `training/` |
| Validation | Purged walk-forward folds, unseen-stock holdout | `cv/` |
| Benchmark | Hand-built features + LightGBM | `baselines/` |
| Evaluation | IC, bootstrap intervals, break-even cost | `eval/` |
| Serving | Book, tokeniser, SIMD GRU | `cpp/` |

## Key decisions

1. **Factorised tokens.** Five small vocabularies (121 entries in total) instead
   of one joint vocabulary.
2. **State-space backbone.** Mamba is linear in sequence length, which matters
   with thousands of messages per context.
3. **GRU student.** Constant state and cost per event, and only matrix-vector
   products plus elementwise ops. It is simpler to implement correctly in SIMD
   than a state-space block with a convolution.
4. **One tokeniser, two implementations.** Integer-only bucketing, versioned in
   both the shard manifest and the weight file.
5. **Leakage control as structure.** Folds and the symbol holdout come from one
   function (`pipeline.plan`) used by every stage.

## Leakage rules
- The backbone is pretrained only on the first fold's training days, seen symbols.
- Label scale is fitted on training days only.
- Training rows within `horizon + embargo` of the session end are dropped from the loss.
- Early stopping and student selection use validation days, never test days.
- Held-out symbols appear only in the `unseen` test universe.
