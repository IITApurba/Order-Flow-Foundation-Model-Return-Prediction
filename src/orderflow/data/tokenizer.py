"""Factorised tokenisation of order messages.

Each message becomes five small categorical tokens: event type, side, price
offset, size and inter-arrival time. A factorised code keeps the vocabulary at
121 entries instead of the ~600k of a joint code.

All bucketing uses integer arithmetic so that ``cpp/include/ofm/tokenizer.hpp``
produces bit-identical tokens. Change both together and bump
``TOKENIZER_VERSION``.
"""
from __future__ import annotations

from dataclasses import dataclass

from .schema import EventType, Side

TOKENIZER_VERSION = 1

PRICE_EXACT = 8      # offsets within +-8 ticks get their own bucket
PRICE_OCTAVES = 8    # farther offsets are bucketed by powers of two
PRICE_HALF = PRICE_EXACT + PRICE_OCTAVES

VOCAB_SIZES = {
    "etype": len(EventType),
    "side": len(Side),
    "price": 2 * PRICE_HALF + 1,  # 33
    "size": 32,
    "dt": 48,
}


def price_bucket(offset_ticks: int) -> int:
    """Signed offset from the same-side best. Positive = deeper in the book."""
    magnitude = abs(offset_ticks)
    if magnitude <= PRICE_EXACT:
        bucket = magnitude
    else:
        octave = ((magnitude - 1) // PRICE_EXACT).bit_length()
        bucket = PRICE_EXACT + min(PRICE_OCTAVES, octave)
    sign = -1 if offset_ticks < 0 else 1
    return PRICE_HALF + sign * bucket


def size_bucket(qty: int) -> int:
    """Half-octave buckets: floor(2*log2(q)) + 1, computed as bit_length(q*q)."""
    if qty <= 0:
        return 0
    return min(VOCAB_SIZES["size"] - 1, (qty * qty).bit_length())


def dt_bucket(delta_ns: int) -> int:
    """Octave buckets over nanoseconds. 2^47 ns is about 39 hours."""
    if delta_ns <= 0:
        return 0
    return min(VOCAB_SIZES["dt"] - 1, delta_ns.bit_length())


def price_offset_ticks(side: int, price: int, same_best: int | None,
                       other_best: int | None, tick: int) -> int:
    """Depth of ``price`` relative to the best quote before the event.

    When the own side is empty the opposite best is the reference, and with an
    empty book the offset is zero.
    """
    reference = same_best if same_best is not None else other_best
    if reference is None:
        return 0
    diff = reference - price if side == Side.BID else price - reference
    # Floor division toward -inf would break symmetry; truncate toward zero.
    quotient = abs(diff) // tick
    return quotient if diff >= 0 else -quotient


@dataclass
class Tokens:
    etype: int
    side: int
    price: int
    size: int
    dt: int

    def as_tuple(self) -> tuple[int, int, int, int, int]:
        return (self.etype, self.side, self.price, self.size, self.dt)


class Tokenizer:
    """Stateful per symbol-day tokeniser (remembers the previous timestamp)."""

    def __init__(self, tick: int) -> None:
        self.tick = tick
        self.last_ts: int | None = None

    def reset(self) -> None:
        self.last_ts = None

    def encode(self, ts: int, etype: int, side: int, price: int, qty: int,
               same_best: int | None, other_best: int | None) -> Tokens:
        delta = 0 if self.last_ts is None else ts - self.last_ts
        self.last_ts = ts
        offset = price_offset_ticks(side, price, same_best, other_best, self.tick)
        return Tokens(
            etype=int(etype),
            side=int(side),
            price=price_bucket(offset),
            size=size_bucket(int(qty)),
            dt=dt_bucket(int(delta)),
        )
