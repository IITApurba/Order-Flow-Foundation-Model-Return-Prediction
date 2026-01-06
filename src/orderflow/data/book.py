"""Level-3 limit order book reconstruction.

The book is keyed by order id. Executions, cancels and deletes in most feeds
carry only an id and a size, so side and price are recovered from the resting
order. Price levels are kept as a dict plus a sorted price list, which is fast
enough for offline preprocessing; the live path is the C++ implementation.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass

from .schema import EventType, PRICE_SCALE, Side


@dataclass
class Order:
    side: int
    price: int
    qty: int


@dataclass
class Resolved:
    """An event with side and price filled in from the book."""

    etype: int
    side: int
    price: int
    qty: int
    best_before: int | None   # same-side best before the event
    other_before: int | None  # opposite-side best before the event


class SideBook:
    """Aggregated price levels for one side."""

    def __init__(self, side: Side) -> None:
        self.side = side
        self.levels: dict[int, int] = {}
        self.prices: list[int] = []  # ascending

    def add(self, price: int, qty: int) -> None:
        if price in self.levels:
            self.levels[price] += qty
        else:
            self.levels[price] = qty
            bisect.insort(self.prices, price)

    def reduce(self, price: int, qty: int) -> None:
        remaining = self.levels.get(price, 0) - qty
        if remaining > 0:
            self.levels[price] = remaining
            return
        if price in self.levels:
            del self.levels[price]
            index = bisect.bisect_left(self.prices, price)
            del self.prices[index]

    def best(self) -> int | None:
        if not self.prices:
            return None
        return self.prices[-1] if self.side is Side.BID else self.prices[0]

    def best_qty(self) -> int:
        best = self.best()
        return 0 if best is None else self.levels[best]

    def top(self, depth: int) -> list[tuple[int, int]]:
        if self.side is Side.BID:
            chosen = self.prices[-depth:][::-1]
        else:
            chosen = self.prices[:depth]
        return [(p, self.levels[p]) for p in chosen]

    def depth_qty(self, depth: int) -> int:
        return sum(q for _, q in self.top(depth))


class OrderBook:
    """Single-symbol book. ``apply`` mutates state and returns the resolved event."""

    def __init__(self, tick: int = PRICE_SCALE // 100) -> None:
        self.tick = tick
        self.orders: dict[int, Order] = {}
        self.bids = SideBook(Side.BID)
        self.asks = SideBook(Side.ASK)
        self.unknown_refs = 0

    def side_book(self, side: int) -> SideBook:
        return self.bids if side == Side.BID else self.asks

    def best_bid(self) -> int | None:
        return self.bids.best()

    def best_ask(self) -> int | None:
        return self.asks.best()

    def mid(self) -> float | None:
        bid, ask = self.best_bid(), self.best_ask()
        if bid is None or ask is None:
            return None
        return (bid + ask) / (2.0 * PRICE_SCALE)

    def spread_ticks(self) -> float:
        bid, ask = self.best_bid(), self.best_ask()
        if bid is None or ask is None:
            return 0.0
        return (ask - bid) / self.tick

    def is_crossed(self) -> bool:
        bid, ask = self.best_bid(), self.best_ask()
        return bid is not None and ask is not None and bid >= ask

    def _bests(self, side: int) -> tuple[int | None, int | None]:
        same = self.side_book(side).best()
        other = self.side_book(1 - side).best()
        return same, other

    def _insert(self, order_id: int, side: int, price: int, qty: int) -> None:
        self.orders[order_id] = Order(side, price, qty)
        self.side_book(side).add(price, qty)

    def _shrink(self, order_id: int, order: Order, qty: int) -> None:
        qty = min(qty, order.qty)
        order.qty -= qty
        self.side_book(order.side).reduce(order.price, qty)
        if order.qty == 0:
            del self.orders[order_id]

    def apply(
        self,
        etype: int,
        order_id: int,
        side: int,
        price: int,
        qty: int,
        new_order_id: int = 0,
    ) -> Resolved | None:
        """Apply one message. Returns ``None`` if it references an unknown order.

        Unknown references happen when a capture starts mid-session; they are
        counted so data-quality reports can flag damaged days.
        """
        if etype == EventType.ADD:
            same, other = self._bests(side)
            self._insert(order_id, side, price, qty)
            return Resolved(etype, side, price, qty, same, other)

        if etype == EventType.TRADE:
            same, other = self._bests(side)
            return Resolved(etype, side, price, qty, same, other)

        order = self.orders.get(order_id)
        if order is None:
            self.unknown_refs += 1
            return None
        side = order.side
        same, other = self._bests(side)

        if etype in (EventType.CANCEL, EventType.EXECUTE):
            filled = min(qty, order.qty)
            resolved_price = order.price
            self._shrink(order_id, order, filled)
            return Resolved(etype, side, resolved_price, filled, same, other)
        if etype == EventType.DELETE:
            filled, resolved_price = order.qty, order.price
            self._shrink(order_id, order, filled)
            return Resolved(etype, side, resolved_price, filled, same, other)
        if etype == EventType.REPLACE:
            self._shrink(order_id, order, order.qty)
            self._insert(new_order_id, side, price, qty)
            return Resolved(etype, side, price, qty, same, other)
        raise ValueError(f"unknown event type {etype}")

    def clear(self) -> None:
        self.orders.clear()
        self.bids = SideBook(Side.BID)
        self.asks = SideBook(Side.ASK)
        self.unknown_refs = 0
