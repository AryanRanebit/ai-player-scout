"""Build a defender dataset from StatsBomb open event data.

StatsBomb open data is the only free source of real defensive events, and its
coverage is uneven: of the Big 5 leagues only the Premier League 2015/16 and
Serie A 2015/16 are complete seasons (380 matches each). Every more recent
Big 5 league season in the open data is a 30-40 match sample, which is not enough
minutes for a season-level defender model. So this dataset is 2015/16.

Attribution: event data (c) StatsBomb, used under the StatsBomb open-data terms
(https://github.com/hudl/open-data). StatsBomb is the source of every event
number here; the repo does not redistribute the data.

What it computes per player-season:
  defensive actions (tackles, tackles won, interceptions, blocks, clearances,
  dribbled past, aerials won and lost, ball recoveries, pressures), ball-playing
  (completed passes, progressive passes, passes into the final third, progressive
  carries), minutes on the pitch, and the opponent touches he was exposed to -
  the denominator for per-1000-opponent-touch rates.

Usage
    python src/build_defender_dataset.py --events /tmp/sb/events \
        --matches /tmp/sb/matches --out data/processed/defenders.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

COUNTED = {
    "Interception": "interceptions",
    "Block": "blocks",
    "Clearance": "clearances",
    "Dribbled Past": "dribbled_past",
    "Ball Recovery": "recoveries",
    "Pressure": "pressures",
}

TACKLE_WON = {"Won", "Success", "Success In Play", "Success Out"}


def minutes_by_player(events: list[dict]) -> dict[int, tuple[str, float, str]]:
    """player_id -> (name, minutes, starting position)."""
    players: dict[int, dict] = {}
    for e in events:
        if e["type"]["name"] == "Starting XI":
            for p in e["tactics"]["lineup"]:
                pid = p["player"]["id"]
                players[pid] = {
                    "name": p["player"]["name"],
                    "on": 0.0,
                    "off": 90.0,
                    "pos": p["position"]["name"],
                    "team": e["team"]["name"],
                }
    last_minute = max((e.get("minute", 0) for e in events), default=90)
    for e in events:
        if e["type"]["name"] == "Substitution":
            off = e["player"]["id"]
            on = e["substitution"]["replacement"]["id"]
            minute = float(e.get("minute", 0))
            if off in players:
                players[off]["off"] = minute
            if on not in players:
                players[on] = {
                    "name": e["substitution"]["replacement"]["name"],
                    "on": minute,
                    "off": float(max(last_minute, 90)),
                    "pos": e.get("position", {}).get("name", "Unknown"),
                    "team": e["team"]["name"],
                }
    return {pid: (v["name"], max(0.0, v["off"] - v["on"]), v["pos"], v["team"])
            for pid, v in players.items()}


def parse_match(args: tuple[str, str]) -> list[dict]:
    path, league = args
    events = json.loads(Path(path).read_text(encoding="utf-8"))
    players = minutes_by_player(events)

    # Opponent touches, by team: ball receipts by the other team.
    receipts: dict[str, int] = defaultdict(int)
    for e in events:
        if e["type"]["name"] == "Ball Receipt*":
            receipts[e["team"]["name"]] += 1

    rows: dict[int, dict] = {}
    for pid, (name, minutes, pos, team) in players.items():
        rows[pid] = {
            "player_id": pid, "player": name, "team": team, "position": pos,
            "league": league,
            "minutes": minutes, "matches": 1,
            "opp_touches": sum(v for t, v in receipts.items() if t != team) * minutes / 90.0,
            "tackles": 0, "tackles_won": 0, "aerials_won": 0, "aerials_lost": 0,
            "headed_clearances": 0,
            "interceptions": 0, "blocks": 0, "clearances": 0, "dribbled_past": 0,
            "recoveries": 0, "pressures": 0, "passes_completed": 0,
            "progressive_passes": 0, "final_third_passes": 0, "progressive_carries": 0,
        }

    for e in events:
        pid = (e.get("player") or {}).get("id")
        if pid not in rows:
            continue
        r = rows[pid]
        t = e["type"]["name"]
        if t == "Duel":
            dt = e["duel"]["type"]["name"]
            if dt == "Tackle":
                r["tackles"] += 1
                if (e["duel"].get("outcome") or {}).get("name") in TACKLE_WON:
                    r["tackles_won"] += 1
            elif dt == "Aerial Won":
                r["aerials_won"] += 1
            elif dt == "Aerial Lost":
                # In this data set only the losing side of an aerial duel is
                # recorded as a duel event; won aerials show up as headed
                # clearances and passes by the winner.
                r["aerials_lost"] += 1
        elif t in COUNTED:
            r[COUNTED[t]] += 1
            if t == "Clearance" and ((e.get("clearance") or {}).get("body_part") or {}).get("name") == "Head":
                r["headed_clearances"] += 1
        elif t == "Pass":
            p = e["pass"]
            if "outcome" not in p:  # completed
                r["passes_completed"] += 1
                sx, ex = e["location"][0], p["end_location"][0]
                if ex - sx >= 30 or ex >= 102:
                    r["progressive_passes"] += 1
                if sx < 80 <= ex:
                    r["final_third_passes"] += 1
        elif t == "Carry":
            if e["carry"]["end_location"][0] - e["location"][0] >= 10:
                r["progressive_carries"] += 1
    return list(rows.values())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True, help="folder of StatsBomb event JSON files")
    ap.add_argument("--matches", help="folder of StatsBomb match lists, used to label each match's league")
    ap.add_argument("--out", default="data/processed/defenders_raw.csv")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    files = sorted(Path(args.events).glob("*.json"))
    # League label per match, from the competition's match list.
    league_of: dict[str, str] = {}
    if args.matches:
        for comp, season, label in (("2", "27", "Premier League"), ("12", "27", "Serie A")):
            path = Path(args.matches) / f"{comp}-{season}.json"
            if path.exists():
                for m in json.loads(path.read_text(encoding="utf-8")):
                    league_of[str(m["match_id"])] = label
    jobs = [(str(f), league_of.get(f.stem, "Unknown")) for f in files]
    if not files:
        print("no event files found", file=sys.stderr)
        return 1
    print(f"parsing {len(files)} matches with {args.workers} workers")

    per_match: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, rows in enumerate(pool.map(parse_match, jobs, chunksize=8), 1):
            per_match.extend(rows)
            if i % 100 == 0:
                print(f"  {i}/{len(files)}")

    df = pd.DataFrame(per_match)
    agg = df.groupby(["player_id", "player"], as_index=False).agg(
        {c: "sum" for c in df.columns if c not in ("player_id", "player", "team", "position", "league")}
    )
    # Position and team: the most common starting position across matches.
    pos = (df.groupby(["player_id", "position"]).size().reset_index(name="n")
             .sort_values("n").drop_duplicates("player_id", keep="last")
             .set_index("player_id")["position"])
    team = (df.groupby(["player_id", "team"]).size().reset_index(name="n")
              .sort_values("n").drop_duplicates("player_id", keep="last")
              .set_index("player_id")["team"])
    agg["position"] = agg["player_id"].map(pos)
    agg["team"] = agg["player_id"].map(team)
    lg = (df.groupby(["player_id", "league"]).size().reset_index(name="n")
            .sort_values("n").drop_duplicates("player_id", keep="last")
            .set_index("player_id")["league"])
    agg["league"] = agg["player_id"].map(lg)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out, index=False)
    print(f"{len(agg)} players -> {out}")
    print(agg[["minutes", "tackles", "interceptions", "clearances", "opp_touches"]].describe().round(1).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
