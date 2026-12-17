"""Pull FBref player stat tables for the Big 5 leagues.

Two things make FBref awkward to scrape and both are handled here:

1. The player tables are not in the live DOM. The page ships the squad tables as
   normal HTML and puts the player table inside an HTML comment, which the site's
   JavaScript swaps in on load. So the parser looks for the commented block that
   holds the table it wants, and falls back to the live DOM.
2. The site sits behind Cloudflare and challenges plain HTTP clients. If you get
   a 403 or a "Just a moment" page, open the page in your own browser and either
   pass its cookie or save the HTML and point --html-dir at the folder. The
   browser route is also how the numbers in this repo were collected.

Usage
    python src/fetch_fbref.py --out data/raw
    python src/fetch_fbref.py --out data/raw --html-dir ~/Downloads/fbref-pages
    python src/fetch_fbref.py --out data/raw --cookie "cf_clearance=...; ..."

Politeness: FBref asks for at most ~20 requests a minute, so this sleeps
between requests and identifies itself.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LEAGUES, SEASON, TABLES  # noqa: E402

UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)


def table_url(comp_id: str, slug: str, table: str, season: str) -> str:
    if table == "standard":
        return f"https://fbref.com/en/comps/{comp_id}/{season}/stats/{season}-{slug}"
    return f"https://fbref.com/en/comps/{comp_id}/{season}/{table}/{season}-{slug}"


def html_path(html_dir: Path, league: str, table: str) -> Path:
    return html_dir / f"{SEASON}_{league}_{table}.html"


def extract_table(html: str, table: str) -> pd.DataFrame:
    """Return the player table as a DataFrame keyed by FBref's data-stat names."""
    marker = f'id="stats_{table}"'
    block = None
    if marker in html:
        for m in re.finditer(r"<!--(.*?)-->", html, re.S):
            if marker in m.group(1):
                block = m.group(1)
                break
    soup = BeautifulSoup(block if block else html, "lxml")
    node = soup.select_one(f"table#stats_{table}")
    if node is None:
        raise ValueError(f"table stats_{table} not found")

    rows = []
    for tr in node.select("tbody tr"):
        cells = tr.select("th[data-stat], td[data-stat]")
        if not cells:
            continue
        rec = {c.get("data-stat"): c.get_text(strip=True) for c in cells}
        # FBref's player cell carries the player id and the profile link.
        cell = tr.select_one('[data-stat="player"]')
        rec["__pid"] = (cell.get("data-append-csv") or "") if cell else ""
        link = cell.select_one("a") if cell else None
        rec["__href"] = (link.get("href", "") if link else "")
        rows.append(rec)
    return pd.DataFrame(rows)


def fetch(session: requests.Session, url: str, cookie: str | None) -> str:
    headers = {"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"}
    if cookie:
        headers["Cookie"] = cookie
    r = session.get(url, headers=headers, timeout=30)
    r.raise_for_status()
    if "Just a moment" in r.text[:2000]:
        raise RuntimeError("Cloudflare challenge - use --cookie or --html-dir")
    return r.text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--html-dir", help="folder of pages saved from a browser")
    ap.add_argument("--cookie", help="Cookie header from a browser session")
    ap.add_argument("--sleep", type=float, default=3.0)
    ap.add_argument("--leagues", nargs="*", default=list(LEAGUES))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    html_dir = Path(args.html_dir) if args.html_dir else None
    session = requests.Session()
    failures = []

    for league in args.leagues:
        comp_id, slug, _ = LEAGUES[league]
        for table in TABLES:
            dest = out / f"fbref_{SEASON}_{league}_{table}.tsv"
            if dest.exists():
                print(f"skip {dest.name}")
                continue
            try:
                if html_dir:
                    path = html_path(html_dir, league, table)
                    html = path.read_text(encoding="utf-8", errors="ignore")
                    source = str(path)
                else:
                    url = table_url(comp_id, slug, table, SEASON)
                    html = fetch(session, url, args.cookie)
                    source = url
                df = extract_table(html, table)
                df.to_csv(dest, sep="\t", index=False)
                print(f"{league:10s} {table:10s} rows={len(df):5d}  <- {source}")
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{league}/{table}: {exc}")
                print(f"{league:10s} {table:10s} FAILED: {exc}", file=sys.stderr)
            time.sleep(args.sleep)

    if failures:
        print("\nfailed pages:", file=sys.stderr)
        for f in failures:
            print("  " + f, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
