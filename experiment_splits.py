"""Stable, non-overlapping scenario splits used by data generation and evaluation."""

from __future__ import annotations


# Seed ranges, rather than saved scenario files, keep experiments reproducible
# without bloating Git. The gap before test seeds makes accidental overlap clear.
SPLIT_RANGES = {
    "train": range(0, 1000),
    "validation": range(1000, 1200),
    "test": range(2000, 2200),
}


def seeds_for_split(split: str, limit: int | None = None) -> list[int]:
    """Return the deterministic seed list, optionally shortened for quick runs."""

    if split not in SPLIT_RANGES:
        raise ValueError(f"Unknown split {split!r}; choose from {', '.join(SPLIT_RANGES)}")
    seeds = list(SPLIT_RANGES[split])
    return seeds if limit is None else seeds[:limit]
