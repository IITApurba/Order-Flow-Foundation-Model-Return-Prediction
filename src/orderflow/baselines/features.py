"""Hand-built order-flow features for the LightGBM benchmark.

Every feature at row ``i`` uses rows ``<= i`` only. The baseline is meant to be
strong: a weak benchmark would make the deep model look good for free.
"""
from __future__ import annotations

import numpy as np

from ..data.schema import EventType, NS_PER_SECOND, Side

EVENT_WINDOWS = (10, 50, 200, 1000)
TIME_WINDOWS = (1.0, 5.0, 30.0)


def rolling_sum(values: np.ndarray, window: int) -> np.ndarray:
    """Sum of the last ``window`` rows, shorter at the start."""
    cumulative = np.concatenate([[0.0], np.cumsum(values, dtype=np.float64)])
    end = np.arange(1, len(values) + 1)
    start = np.maximum(0, end - window)
    return cumulative[end] - cumulative[start]


def time_window_start(ts: np.ndarray, seconds: float) -> np.ndarray:
    return np.searchsorted(ts, ts - int(seconds * NS_PER_SECOND), side="left")


def time_sum(values: np.ndarray, start: np.ndarray) -> np.ndarray:
    cumulative = np.concatenate([[0.0], np.cumsum(values, dtype=np.float64)])
    return cumulative[np.arange(1, len(values) + 1)] - cumulative[start]


def safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=np.float64),
                     where=denominator != 0)


def order_flow_imbalance(rows: np.ndarray) -> np.ndarray:
    """Cont, Kukanov and Stoikov best-level OFI, reconstructed from quotes."""
    mid = rows["mid"].astype(np.float64)
    spread = rows["spread"].astype(np.float64)
    bid_qty = rows["bid_qty"].astype(np.float64)
    ask_qty = rows["ask_qty"].astype(np.float64)
    # Quotes relative to each other are enough to detect up, down or unchanged.
    tick = 0.01
    bid = mid - spread * tick / 2
    ask = mid + spread * tick / 2
    ofi = np.zeros(len(rows))
    if len(rows) < 2:
        return ofi
    bid_move = np.sign(np.round((bid[1:] - bid[:-1]) / tick * 2))
    ask_move = np.sign(np.round((ask[1:] - ask[:-1]) / tick * 2))
    bid_term = np.where(bid_move > 0, bid_qty[1:],
                        np.where(bid_move < 0, -bid_qty[:-1],
                                 bid_qty[1:] - bid_qty[:-1]))
    ask_term = np.where(ask_move < 0, ask_qty[1:],
                        np.where(ask_move > 0, -ask_qty[:-1],
                                 ask_qty[1:] - ask_qty[:-1]))
    ofi[1:] = bid_term - ask_term
    return ofi


def signed_trade_flow(rows: np.ndarray) -> np.ndarray:
    """Positive when buyers are aggressive (an ask-side order was hit)."""
    is_trade = np.isin(rows["etype"], (EventType.EXECUTE, EventType.TRADE))
    sign = np.where(rows["side"] == Side.ASK, 1.0, -1.0)
    return np.where(is_trade, sign * rows["qty"], 0.0)


def signed_submission_flow(rows: np.ndarray) -> np.ndarray:
    """Net liquidity added on the bid minus the ask."""
    direction = np.zeros(len(rows))
    direction[np.isin(rows["etype"], (EventType.ADD, EventType.REPLACE))] = 1.0
    direction[np.isin(rows["etype"], (EventType.CANCEL, EventType.DELETE))] = -1.0
    side = np.where(rows["side"] == Side.BID, 1.0, -1.0)
    return direction * side * rows["qty"]


def build_features(rows: np.ndarray) -> tuple[np.ndarray, list[str]]:
    n = len(rows)
    columns: list[np.ndarray] = []
    names: list[str] = []

    def add(name: str, values: np.ndarray) -> None:
        names.append(name)
        columns.append(np.asarray(values, dtype=np.float32))

    ts = rows["ts"].astype(np.int64)
    mid = rows["mid"].astype(np.float64)
    bid_qty = rows["bid_qty"].astype(np.float64)
    ask_qty = rows["ask_qty"].astype(np.float64)
    bid_depth = rows["bid_depth"].astype(np.float64)
    ask_depth = rows["ask_depth"].astype(np.float64)

    add("spread", rows["spread"])
    add("queue_imbalance", safe_ratio(bid_qty - ask_qty, bid_qty + ask_qty))
    add("depth_imbalance", safe_ratio(bid_depth - ask_depth, bid_depth + ask_depth))
    add("log_bid_qty", np.log1p(bid_qty))
    add("log_ask_qty", np.log1p(ask_qty))
    add("log_depth", np.log1p(bid_depth + ask_depth))
    add("etype", rows["etype"])
    add("side", rows["side"])
    add("price_tok", rows["price_tok"])
    add("size_tok", rows["size_tok"])
    add("dt_tok", rows["dt_tok"])
    add("time_of_day", ts / NS_PER_SECOND)

    ofi = order_flow_imbalance(rows)
    trades = signed_trade_flow(rows)
    submits = signed_submission_flow(rows)
    qty = rows["qty"].astype(np.float64)
    step_ret = np.zeros(n)
    if n > 1:
        step_ret[1:] = (mid[1:] / mid[:-1] - 1.0) * 1e4

    for window in EVENT_WINDOWS:
        volume = rolling_sum(qty, window)
        add(f"ofi_{window}", safe_ratio(rolling_sum(ofi, window), volume))
        add(f"trade_flow_{window}", safe_ratio(rolling_sum(trades, window), volume))
        add(f"submit_flow_{window}", safe_ratio(rolling_sum(submits, window), volume))
        add(f"ret_{window}", rolling_sum(step_ret, window))
        add(f"vol_{window}", np.sqrt(rolling_sum(step_ret**2, window)))

    for seconds in TIME_WINDOWS:
        start = time_window_start(ts, seconds)
        count = np.arange(1, n + 1) - start
        label = f"{seconds:g}s"
        add(f"event_rate_{label}", np.log1p(count / seconds))
        add(f"ofi_{label}", time_sum(ofi, start) / (1.0 + bid_depth + ask_depth))
        add(f"trade_flow_{label}",
            time_sum(trades, start) / (1.0 + bid_depth + ask_depth))
        add(f"ret_{label}", time_sum(step_ret, start))

    matrix = np.column_stack(columns) if n else np.empty((0, len(names)))
    return matrix.astype(np.float32), names
