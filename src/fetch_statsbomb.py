"""Download StatsBomb open event data for the two complete Big 5 seasons.

StatsBomb publishes an open dataset of event-level data at
https://github.com/hudl/open-data. Attribution: the event data is (c) StatsBomb
and is used under their open-data terms; StatsBomb is the source of every event
number in the defender model. This repo does not redistribute the data - run this
script instead.

Coverage matters here. In the open data, the only complete Big 5 league seasons
are the Premier League 2015/16 and Serie A 2015/16, 380 matches each. Every more
recent Big 5 league season is a 30-40 match sample (Bundesliga 2023/24 is 34
matches, Ligue 1 2022/23 is 32, La Liga 2020/21 is 35), which is far too little
for season-level defender rates.

Usage
    python src/fetch_statsbomb.py --out data/raw/statsbomb --workers 12
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = "https://raw.githubusercontent.com/hudl/open-data/master/data"
SEASONS = [("2", "27", "Premier League 2015/16"), ("12", "27", "Serie A 2015/16")]


def get(url: str) -> bytes:
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return r.content


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/statsbomb")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "matches").mkdir(parents=True, exist_ok=True)
    (out / "events").mkdir(parents=True, exist_ok=True)

    match_ids: list[str] = []
    for comp, season, label in SEASONS:
        raw = get(f"{BASE}/matches/{comp}/{season}.json")
        (out / "matches" / f"{comp}-{season}.json").write_bytes(raw)
        ids = [str(m["match_id"]) for m in json.loads(raw)]
        match_ids.extend(ids)
        print(f"{label}: {len(ids)} matches")

    def fetch(mid: str) -> str:
        dest = out / "events" / f"{mid}.json"
        if dest.exists() and dest.stat().st_size > 1000:
            return "skip"
        for attempt in range(3):
            try:
                dest.write_bytes(get(f"{BASE}/events/{mid}.json"))
                json.loads(dest.read_text(encoding="utf-8"))
                return "ok"
            except Exception:  # noqa: BLE001
                continue
        return f"failed {mid}"

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(fetch, match_ids))

    ok = sum(1 for r in results if r in ("ok", "skip"))
    bad = [r for r in results if r.startswith("failed")]
    print(f"{ok}/{len(match_ids)} event files present")
    for b in bad:
        print(b, file=sys.stderr)
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
