"""Result versions: a later classifier never overwrites an earlier version's results.

Version ``v1`` (the tier S model, scored 2026-12-25/26) keeps the original folders. Any later
version writes next to them with a suffix, e.g. ``results/test_eval_v2``, and has its own
overlap file, since a larger training set can match more NOAA photos.
"""

from __future__ import annotations

from pathlib import Path

FIRST = "v1"


def version_of(rcfg) -> str:
    """The version named in configs/results*.yaml (``v1`` when absent)."""
    return str(rcfg.get("version", FIRST) or FIRST)


def versioned(path: str | Path, version: str) -> Path:
    p = Path(path)
    return p if version == FIRST else p.with_name(f"{p.name}_{version}")


def overlap_name(version: str) -> str:
    return "overlap.csv" if version == FIRST else f"overlap_{version}.csv"
