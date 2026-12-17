"""Download market values from the public transfermarkt-datasets dump.

Transfermarkt's own terms do not allow scraping their site, so this repo does
not scrape it. Instead it reads the open dump published by the
`dcaribou/transfermarkt-datasets` project, which ships the Transfermarkt tables
as CSV in a zip on a public bucket:

    https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.zip

That dump is current to 6 July 2026, which covers the 2025-26 season we model.
Only two tables are kept: player profiles (market value, position, date of
birth) and the valuation history.

Usage
    python src/fetch_market_values.py --out data/raw
"""
from __future__ import annotations

import argparse
import gzip
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

DUMP_URL = (
    "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.zip"
)
KEEP = {
    "players.csv.gz": [
        "player_id", "name", "date_of_birth", "position", "sub_position",
        "current_club_name", "current_club_domestic_competition_id",
        "last_season", "market_value_in_eur", "highest_market_value_in_eur",
    ],
    "player_valuations.csv.gz": ["player_id", "date", "market_value_in_eur"],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--url", default=DUMP_URL)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"downloading {args.url} (about 240 MB)")
    resp = requests.get(args.url, timeout=600)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = set(zf.namelist())
        for member, cols in KEEP.items():
            if member not in names:
                print(f"missing {member} in dump", file=sys.stderr)
                return 1
            with zf.open(member) as fh:
                df = pd.read_csv(fh, usecols=cols, low_memory=False)
            dest = out / member.replace(".csv.gz", ".csv")
            df.to_csv(dest, index=False)
            print(f"{member}: {len(df)} rows -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
