"""Multi-process ingestion, one worker per trading day.

Workers write shard files and return their :class:`ShardInfo`; only the parent
writes the manifest, so there is no file contention. The manifest is saved
after every completed day, which makes an interrupted run resumable.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .itch import parse_itch_file
from .shards import ShardInfo, ShardStore


@dataclass(frozen=True)
class DayJob:
    path: str
    day: str
    shard_dir: str
    symbols: tuple[str, ...]  # empty = all
    session_start: float
    session_end: float


def discover_days(raw_dir: str | Path) -> list[tuple[str, Path]]:
    """``(YYYYMMDD, path)`` for every ITCH file, in date order."""
    found: dict[str, Path] = {}
    for path in sorted(Path(raw_dir).glob("*")):
        if ".itch" not in path.name.lower():
            continue
        day = path.name[:8]
        if not day.isdigit():
            raise ValueError(f"file name must start with YYYYMMDD: {path.name}")
        if day in found:
            raise ValueError(f"two files for {day}: {found[day].name}, {path.name}")
        found[day] = path
    return sorted(found.items())


def process_day(job: DayJob) -> list[ShardInfo]:
    """Parse one file and write its shards. Runs in a worker process."""
    store = ShardStore(job.shard_dir)
    wanted = set(job.symbols) or None
    messages = parse_itch_file(job.path, wanted)
    infos = []
    for symbol in sorted(messages):
        infos.append(store.write(job.day, symbol, messages.pop(symbol),
                                 job.session_start, job.session_end))
    return infos


def merge_infos(store: ShardStore, infos: Iterable[ShardInfo]) -> None:
    """Add or replace manifest entries, keyed by (day, symbol)."""
    merged = {(s.day, s.symbol): s for s in store.shards}
    merged.update({(s.day, s.symbol): s for s in infos})
    store.shards = list(merged.values())


def ingest_parallel(raw_dir: str | Path, shard_dir: str | Path,
                    symbols: Iterable[str], session_start: float,
                    session_end: float, workers: int = 0,
                    skip_existing: bool = True) -> ShardStore:
    """Ingest all days. Memory use scales with ``workers`` x one day's messages."""
    store = ShardStore(shard_dir)
    done = set(store.days()) if skip_existing else set()
    jobs = [
        DayJob(str(path), day, str(shard_dir), tuple(sorted(symbols)),
               session_start, session_end)
        for day, path in discover_days(raw_dir) if day not in done
    ]
    if not jobs:
        return store

    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 2) // 2))
    failures: list[str] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_day, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                infos = future.result()
            except Exception as error:  # keep the other days
                failures.append(f"{job.day}: {error!r}")
                continue
            merge_infos(store, infos)
            store.save_manifest()
            events = sum(i.events for i in infos)
            print(f"{job.day}: {len(infos)} symbols, {events:,} events")
    if failures:
        raise RuntimeError("some days failed:\n  " + "\n  ".join(failures))
    return store
