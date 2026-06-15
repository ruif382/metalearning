"""Concatenate per-wave matrix.csv files into a single consolidated matrix.

Reads results/metalearning_wave{A,B,C}/matrix.csv (skipped if missing) and
writes results/matrix-metalearning.csv with rows sorted by (model, dimension).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
WAVES = [
    "metalearning_waveA",
    "metalearning_waveB",
    "metalearning_waveC",
    "metalearning_waveD",
    "metalearning_waveE",
]
OUT = RESULTS / "matrix-metalearning.csv"


def main() -> int:
    frames = []
    for wave in WAVES:
        p = RESULTS / wave / "matrix.csv"
        if not p.exists():
            print(f"  [skip] {p} not found", file=sys.stderr)
            continue
        frames.append(pd.read_csv(p))
        print(f"  [read] {p} ({len(frames[-1])} rows)")

    if not frames:
        print("No wave matrices found.", file=sys.stderr)
        return 1

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["model", "dataset", "dimension"], keep="last")
    df = df.sort_values(["model", "dimension", "dataset"]).reset_index(drop=True)
    df.to_csv(OUT, index=False)
    print(f"\nWrote {OUT} ({len(df)} rows, {df['model'].nunique()} models)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
