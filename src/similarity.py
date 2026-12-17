"""Profile-based similarity search over standardised per-90 stats.

This is the feature the scout is for: describe the player you want, get the
closest matches in the Big 5 for the season.

Standardisation happens inside the position group, so a centre-back is compared
with centre-backs, not with strikers. Distances are weighted Euclidean over
z-scores; any metric you leave out of the profile gets zero weight.

Minutes: 300+ is allowed here so you can see young or rotation players, but
anything under 900 minutes comes back flagged low_minutes, because a per-90 rate
off 400 minutes is mostly noise.

Usage
    python src/similarity.py --position FW --age 21-25 --top 15 \
        --weight goals90=2 --weight shots90=1 --weight take_ons90=1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MIN_MINUTES_MODEL, MIN_MINUTES_SIMILARITY, PROCESSED  # noqa: E402

METRICS = [
    "goals90",
    "assists90",
    "shots90",
    "sot90",
    "sot_pct",
    "goals_per_shot",
    "goals_per_sot",
    "starts_share",
]


def parse_weights(items: list[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--weight expects name=value, got {item!r}")
        k, v = item.split("=", 1)
        if k not in METRICS:
            raise SystemExit(f"unknown metric {k!r}; choose from {', '.join(METRICS)}")
        out[k] = float(v)
    return out


def find_similar(
    df: pd.DataFrame,
    position: str,
    age_min: int,
    age_max: int,
    weights: dict[str, float],
    top: int = 15,
    min_minutes: int = MIN_MINUTES_SIMILARITY,
) -> pd.DataFrame:
    group = df[(df["position_group"] == position) & (df["minutes"] >= min_minutes)].copy()
    group = group.dropna(subset=[m for m in METRICS if m in group.columns])
    if group.empty:
        raise SystemExit(f"no {position} rows with {min_minutes}+ minutes")

    # z-scores within the position group
    z = pd.DataFrame(index=group.index)
    for m in METRICS:
        if m not in group.columns:
            continue
        col = group[m].astype(float)
        sd = col.std(ddof=0)
        z[m] = 0.0 if sd == 0 or np.isnan(sd) else (col - col.mean()) / sd

    # The profile is the league mean (0) plus the metrics you care about.
    # A weight of w means "being w standard deviations above average is the ideal".
    w = pd.Series(0.0, index=METRICS)
    for k, v in weights.items():
        w[k] = v
    if w.abs().sum() == 0:
        raise SystemExit("give at least one --weight so the profile has a shape")

    diff = z[METRICS].sub(w, axis=1).fillna(0.0)
    dist = np.sqrt((diff.pow(2) * (w.abs() + 1e-9)).sum(axis=1) / (w.abs() + 1e-9).sum())
    group["distance"] = dist
    group["low_minutes"] = group["minutes"] < MIN_MINUTES_MODEL

    res = group[(group["age"] >= age_min) & (group["age"] <= age_max)]
    cols = ["player", "team", "league", "position", "age", "minutes", "mv",
            "distance", "low_minutes"]
    cols += [m for m in weights if m in group.columns]
    return res.sort_values("distance")[cols].head(top)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", default=str(PROCESSED / "players.csv"))
    ap.add_argument("--position", required=True, choices=["Midfielder", "Forward"])
    ap.add_argument("--age", required=True, help="e.g. 21-25")
    ap.add_argument("--weight", action="append", help="metric=weight, repeatable")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--min-minutes", type=int, default=MIN_MINUTES_SIMILARITY)
    ap.add_argument("--csv", help="also write the shortlist here")
    args = ap.parse_args()

    lo, hi = (int(x) for x in args.age.split("-"))
    df = pd.read_csv(args.players)
    res = find_similar(df, args.position, lo, hi, parse_weights(args.weight),
                       args.top, args.min_minutes)

    show = res.copy()
    show["mv_m"] = (show["mv"] / 1e6).round(1)
    show = show.drop(columns=["mv"])
    for m in [c for c in show.columns if c.endswith("90") or c == "pass_pct"]:
        show[m] = show[m].round(2)
    show["distance"] = show["distance"].round(2)
    print(show.to_string(index=False))
    if args.csv:
        res.to_csv(args.csv, index=False)
        print(f"\nwritten to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
