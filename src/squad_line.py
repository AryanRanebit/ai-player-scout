"""Squad-level sums built from a CURRENT squad list, not from the value dump.

The market values in data/ are a snapshot (6 July 2026 for the Transfermarkt
dump), so the club column in the dataset is a historical fact, not current squad
membership. Summing value by club straight from the dump includes players who
have since been sold.

A player database's "current club" field is not a substitute either: it lags real
transfers. Take the squad from the league's official squad page and the club's own
page and check that the two agree.

This script takes a squad list you read from a current source today and reports:

  - the players in the dataset who are in that list (with value and prediction),
  - the sum of their market value against the sum the model predicts,
  - the dataset's players at that club who are NOT in the list, i.e. the ones who
    have left since the snapshot.

Usage
    python src/squad_line.py --team Chelsea --squad-file chelsea-2026-27.txt \
        --source "FBref Chelsea 2026-27 squad page, read 17 Dec 2026"

The squad file is one player name per line, exactly as the source spells it.
"""
from __future__ import annotations

import argparse
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MIN_MINUTES_MODEL, PROCESSED  # noqa: E402


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower().replace("-", " ").replace("'", "")
    return " ".join(s.split())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", required=True, help="club name as the dataset spells it")
    ap.add_argument("--squad-file", required=True, help="one current player name per line")
    ap.add_argument("--source", default="", help="where the squad list came from and when")
    ap.add_argument("--pred", default=str(PROCESSED / "predictions.csv"))
    ap.add_argument("--min-minutes", type=int, default=MIN_MINUTES_MODEL)
    args = ap.parse_args()

    squad = {norm(line) for line in Path(args.squad_file).read_text(encoding="utf-8").splitlines() if line.strip()}
    if not squad:
        print("squad file is empty", file=sys.stderr)
        return 1

    df = pd.read_csv(args.pred)
    df["k"] = df["player"].map(norm)

    # Everyone the dataset has at this club, whether or not they are still there.
    at_club = df[df["team"] == args.team]
    staying = at_club[at_club["k"].isin(squad)]
    left = at_club[~at_club["k"].isin(squad)]

    eligible = staying[(staying["minutes"] >= args.min_minutes)
                       & (staying["position_group"].isin(["Midfielder", "Forward"]))]

    print(f"squad source: {args.source or 'not stated'}")
    print(f"current squad list: {len(squad)} names")
    print(f"\nstill at {args.team} and in the dataset ({len(staying)}):")
    if len(staying):
        print(staying[["player", "position_group", "minutes", "mv", "pred_mv"]]
              .round(0).to_string(index=False))

    print(f"\nleft since the value snapshot, still in the dataset ({len(left)}):")
    if len(left):
        print(left[["player", "position_group", "minutes", "mv", "pred_mv"]]
              .round(0).to_string(index=False))

    print(f"\n{args.min_minutes}+ minute midfielders and forwards still at the club: {len(eligible)}")
    if len(eligible):
        mv = eligible["mv"].sum() / 1e6
        pred = eligible["pred_mv"].sum() / 1e6
        print(f"  market value  EUR {mv:,.1f}m")
        print(f"  model value   EUR {pred:,.1f}m")
        print(f"  gap           EUR {mv - pred:+,.1f}m")
        print("  (values are the snapshot date, not today)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
