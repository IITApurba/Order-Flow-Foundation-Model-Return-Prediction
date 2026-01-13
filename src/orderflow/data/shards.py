"""Shard construction and storage.

Layout: ``<shard_dir>/<day>/<SYMBOL>.npy``, one structured array per
symbol-day, memory-mapped at training time. ``manifest.json`` records counts
and data-quality figures.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .book import OrderBook
from .schema import NS_PER_SECOND, PRICE_SCALE, SHARD_DTYPE, validate_messages
from .tokenizer import TOKENIZER_VERSION, Tokenizer


@dataclass
class ShardInfo:
    day: str
    symbol: str
    events: int
    unknown_refs: int
    crossed: int

    @property
    def relpath(self) -> str:
        return f"{self.day}/{self.symbol}.npy"


def infer_tick(messages: np.ndarray) -> int:
    """0.01 for names above 1.00, otherwise 0.0001 (US equity tick regime)."""
    priced = messages["price"][messages["price"] > 0]
    if priced.size and np.median(priced) < PRICE_SCALE:
        return 1
    return PRICE_SCALE // 100


def build_shard(messages: np.ndarray, session_start: float,
                session_end: float) -> tuple[np.ndarray, int, int]:
    """Replay messages and emit one shard row per in-session event.

    Pre-open messages still update the book so that the first in-session
    events see correct state. Returns ``(rows, unknown_refs, crossed_events)``.
    """
    validate_messages(messages)
    tick = infer_tick(messages)
    book = OrderBook(tick=tick)
    tokenizer = Tokenizer(tick)
    rows = np.zeros(len(messages), dtype=SHARD_DTYPE)
    start_ns = int(session_start * NS_PER_SECOND)
    end_ns = int(session_end * NS_PER_SECOND)
    n = 0
    crossed = 0

    columns = [messages[name].tolist() for name in
               ("ts", "etype", "order_id", "side", "price", "qty", "new_order_id")]
    for ts, etype, order_id, side, price, qty, new_id in zip(*columns):
        if ts >= end_ns:
            break
        event = book.apply(etype, order_id, side, price, qty, new_id)
        if event is None or ts < start_ns:
            continue
        tokens = tokenizer.encode(ts, event.etype, event.side, event.price,
                                  event.qty, event.best_before,
                                  event.other_before)
        mid = book.mid()
        if mid is None:
            continue
        if book.is_crossed():
            crossed += 1
            continue
        row = rows[n]
        row["ts"] = ts
        row["mid"] = mid
        row["spread"] = book.spread_ticks()
        row["bid_qty"] = book.bids.best_qty()
        row["ask_qty"] = book.asks.best_qty()
        row["bid_depth"] = book.bids.depth_qty(5)
        row["ask_depth"] = book.asks.depth_qty(5)
        row["price"] = event.price
        row["qty"] = event.qty
        row["etype"] = tokens.etype
        row["side"] = tokens.side
        row["price_tok"] = tokens.price
        row["size_tok"] = tokens.size
        row["dt_tok"] = tokens.dt
        n += 1
    return rows[:n].copy(), book.unknown_refs, crossed


class ShardStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.manifest_path = self.root / "manifest.json"
        self.shards: list[ShardInfo] = []
        if self.manifest_path.exists():
            self._load_manifest()

    def _load_manifest(self) -> None:
        payload = json.loads(self.manifest_path.read_text())
        version = payload.get("tokenizer_version")
        if version != TOKENIZER_VERSION:
            raise RuntimeError(
                f"shards built with tokenizer v{version}, code is "
                f"v{TOKENIZER_VERSION}; re-ingest"
            )
        self.shards = [ShardInfo(**item) for item in payload["shards"]]

    def save_manifest(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        ordered = sorted(self.shards, key=lambda s: (s.day, s.symbol))
        payload = {
            "tokenizer_version": TOKENIZER_VERSION,
            "shards": [asdict(s) for s in ordered],
        }
        self.manifest_path.write_text(json.dumps(payload, indent=1))

    def write(self, day: str, symbol: str, messages: np.ndarray,
              session_start: float, session_end: float) -> ShardInfo:
        rows, unknown, crossed = build_shard(messages, session_start, session_end)
        info = ShardInfo(day, symbol, len(rows), unknown, crossed)
        path = self.root / info.relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, rows)
        self.shards = [s for s in self.shards
                       if not (s.day == day and s.symbol == symbol)]
        self.shards.append(info)
        return info

    def load(self, info: ShardInfo) -> np.ndarray:
        return np.load(self.root / info.relpath, mmap_mode="r")

    def days(self) -> list[str]:
        return sorted({s.day for s in self.shards})

    def symbols(self) -> list[str]:
        return sorted({s.symbol for s in self.shards})

    def select(self, days: Iterable[str] | None = None,
               symbols: Iterable[str] | None = None,
               min_events: int = 1) -> list[ShardInfo]:
        day_set = None if days is None else set(days)
        symbol_set = None if symbols is None else set(symbols)
        chosen = [
            s for s in self.shards
            if (day_set is None or s.day in day_set)
            and (symbol_set is None or s.symbol in symbol_set)
            and s.events >= min_events
        ]
        return sorted(chosen, key=lambda s: (s.day, s.symbol))

    def total_events(self) -> int:
        return sum(s.events for s in self.shards)
