"""Canonical message and shard layouts shared by every stage.

Prices are integers in units of 1/10000 of a currency unit (the ITCH
convention), timestamps are integer nanoseconds since local midnight. Integers
keep book arithmetic exact and identical between Python and C++.
"""
from __future__ import annotations

from enum import IntEnum

import numpy as np

PRICE_SCALE = 10_000
NS_PER_SECOND = 1_000_000_000


class EventType(IntEnum):
    ADD = 0
    CANCEL = 1    # partial size reduction
    DELETE = 2    # full removal
    EXECUTE = 3   # fill against a resting order
    REPLACE = 4   # cancel + add with a new id
    TRADE = 5     # print against hidden liquidity, book unchanged


class Side(IntEnum):
    BID = 0
    ASK = 1

    @property
    def opposite(self) -> "Side":
        return Side.ASK if self is Side.BID else Side.BID


# Normalised raw messages: one record per exchange event for one symbol-day.
MESSAGE_DTYPE = np.dtype(
    [
        ("ts", "<i8"),
        ("order_id", "<u8"),
        ("new_order_id", "<u8"),  # REPLACE only
        ("price", "<i4"),
        ("qty", "<i4"),
        ("etype", "u1"),
        ("side", "u1"),
        ("_pad", "u1", (2,)),
    ]
)

# Training shards: tokens plus the context needed for labels and features.
SHARD_DTYPE = np.dtype(
    [
        ("ts", "<i8"),
        ("mid", "<f8"),          # mid AFTER the event, currency units
        ("spread", "<f4"),       # ticks
        ("bid_qty", "<i4"),      # size at best bid after the event
        ("ask_qty", "<i4"),
        ("bid_depth", "<i4"),    # size over the top five levels
        ("ask_depth", "<i4"),
        ("price", "<i4"),
        ("qty", "<i4"),
        ("etype", "u1"),
        ("side", "u1"),
        ("price_tok", "u1"),
        ("size_tok", "u1"),
        ("dt_tok", "u1"),
        ("_pad", "u1", (3,)),
    ]
)

TOKEN_FIELDS = ("etype", "side", "price", "size", "dt")
SHARD_TOKEN_COLUMNS = ("etype", "side", "price_tok", "size_tok", "dt_tok")


def empty_messages(n: int) -> np.ndarray:
    return np.zeros(n, dtype=MESSAGE_DTYPE)


def validate_messages(messages: np.ndarray) -> None:
    """Cheap structural checks applied before book reconstruction."""
    if messages.dtype != MESSAGE_DTYPE:
        raise TypeError(f"unexpected dtype {messages.dtype}")
    if len(messages) == 0:
        return
    if np.any(np.diff(messages["ts"]) < 0):
        raise ValueError("timestamps must be non-decreasing")
    if messages["etype"].max() > max(EventType):
        raise ValueError("unknown event type")
    if messages["side"].max() > max(Side):
        raise ValueError("unknown side")
    if messages["qty"].min() < 0:
        raise ValueError("negative quantity")
