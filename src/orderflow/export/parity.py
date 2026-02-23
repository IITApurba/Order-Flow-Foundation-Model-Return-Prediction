"""Dump messages and reference predictions so the C++ engine can be checked.

``messages.ofmsg`` holds raw MESSAGE_DTYPE records; ``expected.f32`` holds the
PyTorch student's streaming predictions, one per message the engine scores.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..config import StudentConfig
from ..data.book import OrderBook
from ..data.shards import infer_tick
from ..data.tokenizer import Tokenizer
from ..models.student import StudentModel
from ..training.common import load_checkpoint


def tokenize_stream(messages: np.ndarray) -> np.ndarray:
    """Tokenise like the live engine: every resolvable message, no session filter."""
    tick = infer_tick(messages)
    book, tokenizer = OrderBook(tick), Tokenizer(tick)
    out = []
    for m in messages:
        event = book.apply(int(m["etype"]), int(m["order_id"]), int(m["side"]),
                           int(m["price"]), int(m["qty"]), int(m["new_order_id"]))
        if event is None:
            continue
        tokens = tokenizer.encode(int(m["ts"]), event.etype, event.side,
                                  event.price, event.qty, event.best_before,
                                  event.other_before)
        out.append(tokens.as_tuple())
    return np.asarray(out, dtype=np.int64).reshape(-1, 5)


@torch.no_grad()
def write_parity_vectors(checkpoint: str | Path, cfg: StudentConfig,
                         messages: np.ndarray, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = StudentModel(cfg)
    payload = load_checkpoint(checkpoint, model)
    model.eval()
    tokens = torch.from_numpy(tokenize_stream(messages)).unsqueeze(0)
    preds, _, _ = model(tokens)
    scaled = preds[0].numpy() * float(payload["label_scale"])
    messages.tofile(out_dir / "messages.ofmsg")
    scaled.astype("<f4").tofile(out_dir / "expected.f32")
    return out_dir
