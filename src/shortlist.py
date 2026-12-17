"""Build the value-for-money shortlist and the figures.

Reads data/processed/predictions.csv from value_model.py and writes:
  outputs/shortlist_by_position.csv   the shortlist, ranked within position group
  outputs/figures/value_scatter.png   actual vs predicted market value
  outputs/figures/undervalued.png     biggest gaps, 900+ minutes only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGURES, MIN_MINUTES_MODEL, PROCESSED, ROOT  # noqa: E402

COLS = ["player", "team", "league", "position", "age", "minutes", "mv",
        "pred_mv", "value_ratio", "residual_log"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=str(PROCESSED / "predictions.csv"))
    ap.add_argument("--per-group", type=int, default=10)
    args = ap.parse_args()

    df = pd.read_csv(args.pred)
    eligible = df[(df["minutes"] >= MIN_MINUTES_MODEL) & (~df["low_minutes"])].copy()
    if eligible.empty:
        print("nothing passed the minutes filter", file=sys.stderr)
        return 1

    frames = []
    for grp in ["Midfielder", "Forward"]:
        g = eligible[eligible["position_group"] == grp].sort_values("residual_log")
        g = g.head(args.per_group).copy()
        g["rank_in_group"] = range(1, len(g) + 1)
        frames.append(g)
    shortlist = pd.concat(frames, ignore_index=True)
    shortlist["mv_m"] = (shortlist["mv"] / 1e6).round(1)
    shortlist["pred_mv_m"] = (shortlist["pred_mv"] / 1e6).round(1)
    shortlist["value_ratio"] = shortlist["value_ratio"].round(2)
    shortlist["residual_log"] = shortlist["residual_log"].round(2)

    out = ROOT / "outputs" / "shortlist_by_position.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    shortlist[["position_group", "rank_in_group"] + COLS + ["mv_m", "pred_mv_m"]].to_csv(
        out, index=False
    )
    print(f"shortlist -> {out} ({len(shortlist)} rows)")

    FIGURES.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(eligible["mv"] / 1e6, eligible["pred_mv"] / 1e6, s=14, alpha=0.5)
    lim = [eligible["mv"].max() / 1e6 * 1.2, 0]
    lim[0] = max(eligible["mv"].max(), eligible["pred_mv"].max()) / 1e6 * 1.2
    ax.plot([0.01, lim[0]], [0.01, lim[0]], color="black", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.05, lim[0])
    ax.set_ylim(0.05, lim[0])
    ax.set_xlabel("Actual market value (EUR m, log)")
    ax.set_ylabel("Predicted market value (EUR m, log)")
    ax.set_title(f"Value model, Big 5 2025-26, {MIN_MINUTES_MODEL}+ minutes (n={len(eligible)})")
    fig.tight_layout()
    fig.savefig(FIGURES / "value_scatter.png", dpi=140)
    plt.close(fig)

    top = eligible.sort_values("residual_log").head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    labels = [f"{r.player} ({r.team[:16]})" for r in top.itertuples()]
    ax.barh(labels, top["value_ratio"])
    ax.axvline(1.0, color="black", lw=1, ls="--")
    ax.set_xlabel("Predicted value / actual value")
    ax.set_title("Biggest undervalued gaps (900+ minutes)")
    fig.tight_layout()
    fig.savefig(FIGURES / "undervalued.png", dpi=140)
    plt.close(fig)
    print(f"figures -> {FIGURES}")

    for grp in ["Midfielder", "Forward"]:
        g = shortlist[shortlist["position_group"] == grp].head(3)
        print(f"\n{grp}: " + ", ".join(
            f"{r.player} ({r.team}, EUR {r.mv_m}m -> {r.pred_mv_m}m)" for r in g.itertuples()
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
