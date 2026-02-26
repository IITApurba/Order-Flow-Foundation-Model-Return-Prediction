# Data

## Real data
Place NASDAQ TotalView-ITCH 5.0 files in `data/raw/`, named
`YYYYMMDD<anything>.itch` or `.itch.gz`, then run `ingest`. Set `data.symbols` to
restrict the universe. ITCH data is licensed; none is included here.

Parsing and shard building are pure Python. `ingest --workers 0` processes days
in parallel and skips days already in the manifest; each worker holds a full
day in memory, so lower the count if RAM is short. At billions of messages the
next step would be moving the replay loop to C++.

## Synthetic data
`synth` produces deterministic fake order flow with a weak planted signal, so
the pipeline can be walked through without a licence. It is not evidence of
anything about markets.

## Layout
```
data/shards/manifest.json
data/shards/20260101/SYN00.npy
```
