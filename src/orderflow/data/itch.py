"""Streaming parser for NASDAQ TotalView-ITCH 5.0 capture files.

The file is a sequence of ``[u16 length][payload]`` frames, all big-endian.
Only messages that change a book (plus hidden-liquidity trades) are kept.
Orders are tracked by reference number so that messages which omit the symbol
can still be routed; ``stock_locate`` gives the symbol for each message.
"""
from __future__ import annotations

import gzip
import struct
from collections import defaultdict
from pathlib import Path
from typing import BinaryIO, Iterator

import numpy as np

from .schema import EventType, MESSAGE_DTYPE, Side

_HEADER = struct.Struct(">HH6s")  # locate, tracking number, timestamp
_DIRECTORY = struct.Struct(">8s")
_ADD = struct.Struct(">QcI8sI")
_EXECUTE = struct.Struct(">QIQ")
_EXECUTE_PRICE = struct.Struct(">QIQcI")
_CANCEL = struct.Struct(">QI")
_DELETE = struct.Struct(">Q")
_REPLACE = struct.Struct(">QQII")
_TRADE = struct.Struct(">QcI8sIQ")


def open_maybe_gzip(path: str | Path) -> BinaryIO:
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rb")  # type: ignore[return-value]
    return path.open("rb", buffering=1 << 20)


def iter_frames(stream: BinaryIO) -> Iterator[bytes]:
    while True:
        prefix = stream.read(2)
        if len(prefix) < 2:
            return
        length = int.from_bytes(prefix, "big")
        payload = stream.read(length)
        if len(payload) < length:
            raise EOFError("truncated ITCH frame")
        yield payload


class _SymbolBuffer:
    """Append-only buffer that converts to a structured array in chunks."""

    CHUNK = 1 << 16

    def __init__(self) -> None:
        self.rows: list[tuple] = []
        self.chunks: list[np.ndarray] = []

    def append(self, row: tuple) -> None:
        self.rows.append(row)
        if len(self.rows) >= self.CHUNK:
            self._flush()

    def _flush(self) -> None:
        if self.rows:
            self.chunks.append(np.array(self.rows, dtype=MESSAGE_DTYPE))
            self.rows = []

    def to_array(self) -> np.ndarray:
        self._flush()
        if not self.chunks:
            return np.zeros(0, dtype=MESSAGE_DTYPE)
        return np.concatenate(self.chunks)


def _row(ts: int, order_id: int, new_id: int, price: int, qty: int,
         etype: int, side: int) -> tuple:
    return (ts, order_id, new_id, price, qty, etype, side, (0, 0))


class ItchParser:
    def __init__(self, symbols: set[str] | None = None) -> None:
        self.symbols = symbols
        self.locate_to_symbol: dict[int, str] = {}
        self.order_side: dict[int, int] = {}
        self.buffers: dict[str, _SymbolBuffer] = defaultdict(_SymbolBuffer)

    def _wanted(self, symbol: str) -> bool:
        return self.symbols is None or symbol in self.symbols

    def feed(self, payload: bytes) -> None:
        kind = payload[0:1]
        locate, _, raw_ts = _HEADER.unpack_from(payload, 1)
        ts = int.from_bytes(raw_ts, "big")
        body = 1 + _HEADER.size

        if kind == b"R":
            symbol = _DIRECTORY.unpack_from(payload, body)[0].decode().strip()
            if self._wanted(symbol):
                self.locate_to_symbol[locate] = symbol
            return

        symbol = self.locate_to_symbol.get(locate)
        if symbol is None:
            return
        out = self.buffers[symbol]

        if kind in (b"A", b"F"):
            ref, side_char, shares, _, price = _ADD.unpack_from(payload, body)
            side = Side.BID if side_char == b"B" else Side.ASK
            self.order_side[ref] = int(side)
            out.append(_row(ts, ref, 0, price, shares, EventType.ADD, side))
        elif kind == b"E":
            ref, shares, _ = _EXECUTE.unpack_from(payload, body)
            self._reference(out, ts, ref, shares, EventType.EXECUTE)
        elif kind == b"C":
            ref, shares, _, _, _ = _EXECUTE_PRICE.unpack_from(payload, body)
            self._reference(out, ts, ref, shares, EventType.EXECUTE)
        elif kind == b"X":
            ref, shares = _CANCEL.unpack_from(payload, body)
            self._reference(out, ts, ref, shares, EventType.CANCEL)
        elif kind == b"D":
            (ref,) = _DELETE.unpack_from(payload, body)
            self._reference(out, ts, ref, 0, EventType.DELETE)
        elif kind == b"U":
            old, new, shares, price = _REPLACE.unpack_from(payload, body)
            side = self.order_side.pop(old, None)
            if side is None:
                return
            self.order_side[new] = side
            out.append(_row(ts, old, new, price, shares, EventType.REPLACE, side))
        elif kind == b"P":
            ref, side_char, shares, _, price, _ = _TRADE.unpack_from(payload, body)
            side = Side.BID if side_char == b"B" else Side.ASK
            out.append(_row(ts, ref, 0, price, shares, EventType.TRADE, side))

    def _reference(self, out: _SymbolBuffer, ts: int, ref: int, shares: int,
                   etype: EventType) -> None:
        side = self.order_side.get(ref)
        if side is None:
            return
        if etype is EventType.DELETE:
            del self.order_side[ref]
        out.append(_row(ts, ref, 0, 0, shares, etype, side))

    def parse(self, path: str | Path) -> dict[str, np.ndarray]:
        with open_maybe_gzip(path) as stream:
            for payload in iter_frames(stream):
                self.feed(payload)
        return {s: b.to_array() for s, b in self.buffers.items()}


def parse_itch_file(path: str | Path,
                    symbols: set[str] | None = None) -> dict[str, np.ndarray]:
    """Parse one trading day into ``{symbol: message array}``."""
    return ItchParser(symbols).parse(path)
