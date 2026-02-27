# Order-Flow Foundation Model for Return Prediction

A research codebase that learns from raw, order-by-order exchange messages to
predict short-horizon price moves. A Mamba sequence model is pretrained on the
message stream, fine-tuned to predict returns, and distilled into a compact
recurrent model that runs event by event in C++.

**Built with** PyTorch, Mamba, LightGBM, C++20 and AVX2.

## How it works

```
exchange messages ─► order book ─► tokens ─► Mamba pretraining ─► return fine-tuning
                                                                        │
                        C++ streaming engine ◄─ weight export ◄─ distillation
```

**Data layer.** A NASDAQ ITCH 5.0 parser feeds a level-3 order book. Each event
is encoded as five small tokens: type, side, price offset from the best quote,
size and time since the previous event. Tokens are stored as memory-mapped
shards, one per symbol and day. A synthetic order-flow generator stands in when
licensed data is not available.

**Sequence model.** A causal Mamba stack is first trained to predict the next
message, then fine-tuned to predict the forward mid-price return. It uses the
`mamba-ssm` CUDA kernels when installed and a pure-PyTorch scan otherwise.

**Validation.** Walk-forward folds with purging and an embargo keep future
information out of training, and a set of symbols is held out entirely to check
generalisation to unseen stocks. A LightGBM model on hand-built order-flow
features serves as the benchmark on the same folds.

**Serving.** The Mamba model teaches a much smaller GRU, whose weights are
exported to a simple binary format. The C++ engine maintains its own book and
tokenizer, runs the GRU with SIMD kernels and can be checked against the PyTorch
outputs.

## Getting started

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
scripts/run_smoke.sh          # walk through the pipeline on synthetic data
```

For real data, place ITCH files in `data/raw/`, then:

```bash
python -m orderflow.cli ingest --config configs/default.yaml --workers 0
scripts/run_pipeline.sh configs/default.yaml
```

The C++ engine builds with `make cpp`.

## Repository layout

```
configs/          experiment settings
docs/             high-level design, low-level design, data notes
scripts/          pipeline, multi-GPU pretraining, C++ parity check
src/orderflow/
  data/           ITCH parser, order book, tokenizer, shards, datasets
  models/         Mamba backbone and GRU student
  training/       pretraining, fine-tuning, distillation
  cv/             purged walk-forward and unseen-stock splits
  baselines/      order-flow features and LightGBM
  eval/           signal-quality, cost and decay analysis
  export/         weights for the C++ engine
cpp/              order book, tokenizer, SIMD kernels, engine, ITCH decoder
```

## Documentation

- [High-level design](docs/HLD.md): components, data flow and design decisions
- [Low-level design](docs/LLD.md): record layouts, model equations and formats
- [Data notes](docs/DATA.md): input files and shard layout
