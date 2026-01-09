"""Synthetic order-flow generator for exercising the pipeline without licensed data.

A latent "pressure" variable follows a mean-reverting process and tilts which
side receives aggressive flow, so there is a weak learnable signal. Results on
this data say nothing about real markets.
"""
from __future__ import annotations

import math
import random
import zlib
from dataclasses import dataclass

import numpy as np

from .book import OrderBook
from .schema import EventType, MESSAGE_DTYPE, NS_PER_SECOND, Side


@dataclass
class SyntheticParams:
    start_price: int = 1_000_000  # 100.00
    tick: int = 100
    events_per_second: float = 40.0
    pressure_half_life: float = 20.0  # seconds
    pressure_vol: float = 0.35
    signal_strength: float = 0.35
    target_orders: int = 600
    mean_lot: float = 1.6


class SyntheticMarket:
    def __init__(self, params: SyntheticParams, seed: int) -> None:
        self.p = params
        self.rng = random.Random(seed)
        self.book = OrderBook(tick=params.tick)
        self.live: list[int] = []
        self.position: dict[int, int] = {}
        self.next_id = 1
        self.pressure = 0.0
        self.rows: list[tuple] = []

    def _new_id(self) -> int:
        self.next_id += 1
        return self.next_id

    def _track(self, order_id: int) -> None:
        self.position[order_id] = len(self.live)
        self.live.append(order_id)

    def _untrack(self, order_id: int) -> None:
        index = self.position.pop(order_id, None)
        if index is None:
            return
        last = self.live.pop()
        if last != order_id:
            self.live[index] = last
            self.position[last] = index

    def _emit(self, ts: int, etype: int, order_id: int, side: int,
              price: int, qty: int, new_id: int = 0) -> None:
        self.book.apply(etype, order_id, side, price, qty, new_id)
        self.rows.append((ts, order_id, new_id, price, qty, etype, side, (0, 0)))
        if etype in (EventType.ADD, EventType.REPLACE):
            if etype == EventType.REPLACE:
                self._untrack(order_id)
                self._track(new_id)
            else:
                self._track(order_id)
        elif order_id not in self.book.orders:
            self._untrack(order_id)

    def _lot(self) -> int:
        lots = 1 + int(self.rng.expovariate(1.0 / self.p.mean_lot))
        return 100 * lots

    def _passive_price(self, side: int) -> int:
        own = self.book.side_book(side).best()
        other = self.book.side_book(1 - side).best()
        direction = 1 if side == Side.BID else -1
        if own is None:
            anchor = other if other is not None else self.p.start_price
            return anchor - direction * self.p.tick
        depth = int(self.rng.expovariate(0.6))
        price = own - direction * depth * self.p.tick
        improves = other is not None and abs(other - own) > self.p.tick
        if improves and self.rng.random() < 0.25:
            price = own + direction * self.p.tick
        return price

    def seed_book(self, ts: int, levels: int = 10) -> None:
        for level in range(1, levels + 1):
            for side in (Side.BID, Side.ASK):
                direction = -1 if side == Side.BID else 1
                price = self.p.start_price + direction * level * self.p.tick
                self._emit(ts, EventType.ADD, self._new_id(), side, price,
                           self._lot())

    def _add(self, ts: int) -> None:
        tilt = 0.5 + self.p.signal_strength * math.tanh(self.pressure) * 0.5
        side = Side.BID if self.rng.random() < tilt else Side.ASK
        self._emit(ts, EventType.ADD, self._new_id(), side,
                   self._passive_price(side), self._lot())

    def _execute(self, ts: int) -> None:
        # Positive pressure means buyers lift the ask.
        tilt = 0.5 + self.p.signal_strength * math.tanh(self.pressure)
        side = Side.ASK if self.rng.random() < tilt else Side.BID
        best = self.book.side_book(side).best()
        if best is None:
            return
        for order_id in self.live:
            order = self.book.orders[order_id]
            if order.side == side and order.price == best:
                qty = min(order.qty, self._lot())
                self._emit(ts, EventType.EXECUTE, order_id, side, best, qty)
                return

    def _modify(self, ts: int) -> None:
        if not self.live:
            return
        order_id = self.rng.choice(self.live)
        order = self.book.orders[order_id]
        roll = self.rng.random()
        if roll < 0.15 and order.qty > 100:
            qty = 100 * self.rng.randint(1, order.qty // 100)
            self._emit(ts, EventType.CANCEL, order_id, order.side,
                       order.price, min(qty, order.qty - 1))
        elif roll < 0.30:
            self._emit(ts, EventType.REPLACE, order_id, order.side,
                       self._passive_price(order.side), self._lot(),
                       self._new_id())
        else:
            self._emit(ts, EventType.DELETE, order_id, order.side,
                       order.price, order.qty)

    def step(self, ts: int, dt_seconds: float) -> None:
        decay = 0.5 ** (dt_seconds / self.p.pressure_half_life)
        noise = self.rng.gauss(0.0, self.p.pressure_vol)
        self.pressure = self.pressure * decay + noise * math.sqrt(1.0 - decay**2) * 3
        crowding = len(self.live) / max(1, self.p.target_orders)
        add_prob = 0.60 if crowding < 1.0 else 0.38
        roll = self.rng.random()
        if roll < add_prob:
            self._add(ts)
        elif roll < add_prob + 0.10:
            self._execute(ts)
        else:
            self._modify(ts)

    def run(self, start_s: float, end_s: float) -> np.ndarray:
        ts = int(start_s * NS_PER_SECOND)
        end = int(end_s * NS_PER_SECOND)
        self.seed_book(ts)
        while True:
            gap = self.rng.expovariate(self.p.events_per_second)
            ts += max(1, int(gap * NS_PER_SECOND))
            if ts >= end:
                break
            self.step(ts, gap)
        return np.array(self.rows, dtype=MESSAGE_DTYPE)


def generate_day(symbol: str, day: int, start_s: float, end_s: float,
                 params: SyntheticParams | None = None) -> np.ndarray:
    """Deterministic for a given ``(symbol, day)``."""
    seed = zlib.crc32(f"{symbol}:{day}".encode())
    return SyntheticMarket(params or SyntheticParams(), seed).run(start_s, end_s)
