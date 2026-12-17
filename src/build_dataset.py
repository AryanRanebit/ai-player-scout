"""Merge the FBref tables into one player table and join market values.

FBref and Transfermarkt share no id, so the join is by normalised name plus year
of birth. That is the honest weak point of the dataset and the match rate is
printed so you can see it rather than guess.

Output: data/processed/players.csv - one row per player-season with per-90 rates
already computed, minutes, age, position group, league and market value.
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    LEAGUES, PROCESSED, RAW, REPORTS, SEASON, TABLES, fbref_id, position_group,
)

# Per-90 rate features. Each entry: (feature name, table, FBref data-stat column).
# A feature is skipped (and reported) when its column is missing from the page.
FEATURES = [
    ("goals90", "standard", "goals"),
    ("assists90", "standard", "assists"),
    ("shots90", "shooting", "shots"),
    ("sot90", "shooting", "shots_on_target"),
    ("sot_pct", "shooting", "shots_on_target_pct"),
    ("goals_per_shot", "shooting", "goals_per_shot"),
    ("goals_per_sot", "shooting", "goals_per_shot_on_target"),
]

# Rate columns that are already percentages and must not be divided by 90s.
RATE_PCT = {"sot_pct", "goals_per_shot", "goals_per_sot"}


def norm_name(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKD", name)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower().replace("-", " ").replace("'", "").replace(".", " ")
    s = re.sub(r"[^a-z ]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def num(series: pd.Series) -> pd.Series:
    # FBref writes thousands separators ("2,449") and blanks.
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False), errors="coerce"
    )


def load_league(league: str, raw: Path) -> tuple[pd.DataFrame, list[str]]:
    frames: dict[str, pd.DataFrame] = {}
    missing_cols: list[str] = []
    for table in TABLES:
        path = raw / f"fbref_{SEASON}_{league}_{table}.tsv"
        if not path.exists():
            missing_cols.append(f"{league}/{table}: page missing")
            continue
        df = pd.read_csv(path, sep="\t", dtype=str)
        if "__pid" in df.columns:
            df["player_id"] = df["__pid"].fillna("")
        else:
            df["player_id"] = df["__href"].map(fbref_id)
        # Rows without an FBref id still join by name + club inside the league.
        blank = df["player_id"] == ""
        df.loc[blank, "player_id"] = (
            df.loc[blank, "player"].map(norm_name) + "@" + df.loc[blank, "team"].map(norm_name)
        )
        df = df.drop_duplicates("player_id")
        frames[table] = df

    if "standard" not in frames:
        return pd.DataFrame(), missing_cols

    base = frames["standard"].copy()
    base["minutes"] = num(base.get("minutes"))
    base["age"] = num(base.get("age"))
    base["birth_year"] = num(base.get("birth_year"))
    base["league"] = league
    base["team"] = base.get("team")
    base["position"] = base.get("position")
    base["player"] = base.get("player")
    out = base[["player_id", "player", "position", "team", "league", "age",
                "birth_year", "minutes"]].copy()
    out["position_group"] = out["position"].map(position_group)

    for feature, table, col in FEATURES:
        df = frames.get(table)
        if df is None or col not in df.columns:
            missing_cols.append(f"{league}/{table}/{col}")
            continue
        vals = num(df.set_index("player_id")[col])
        vals = vals.reindex(out["player_id"]).to_numpy()
        if feature in RATE_PCT:
            out[feature] = vals
        else:
            per90 = np.where(out["minutes"].to_numpy() > 0,
                             vals / (out["minutes"].to_numpy() / 90.0), np.nan)
            out[feature] = per90

    # 90s played, used as a weighting and as a filter input.
    out["nineties"] = out["minutes"] / 90.0
    games = num(base.get("games"))
    starts = num(base.get("games_starts"))
    out["starts_share"] = (starts / games).where(games > 0)
    return out, missing_cols


def load_market_values(raw: Path) -> pd.DataFrame:
    path = raw / "players.csv"
    if not path.exists():
        raise SystemExit("run fetch_market_values.py first (data/raw/players.csv missing)")
    df = pd.read_csv(path, low_memory=False)
    df["mv"] = pd.to_numeric(df["market_value_in_eur"], errors="coerce")
    df["birth_year"] = pd.to_datetime(df["date_of_birth"], errors="coerce").dt.year
    df["name_key"] = df["name"].map(norm_name)
    df = df[df["mv"] > 0]
    return df


def _club_tokens(name: str) -> set[str]:
    words = {"fc", "cf", "sc", "ac", "as", "ss", "ssc", "us", "sv", "vfb", "vfl",
             "club", "de", "calcio", "the", "afc", "cd", "ud", "rc", "sd", "1"}
    return {w for w in norm_name(name).split() if w not in words and len(w) > 2}


def _club_score(fbref_team: str, tm_club: str) -> int:
    a, b = _club_tokens(fbref_team), _club_tokens(tm_club)
    if not a or not b:
        return 0
    return len(a & b)


def join_market_values(players: pd.DataFrame, tm: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Match on name + year of birth, then break ties with the club name.

    Names collide (there is a Vitinha at Genoa and a Vitinha at PSG, both born in
    2000). When the name and birth year both match more than one Transfermarkt
    row, the club name decides; if it still does not decide, the player is left
    without a value rather than given the wrong one.
    """
    players["name_key"] = players["player"].map(norm_name)
    players["birth_year"] = players["birth_year"].astype("Int64")

    cand: dict[tuple[str, object], list[tuple[str, float]]] = {}
    for row in tm.itertuples(index=False):
        if pd.isna(row.birth_year):
            continue
        key = (row.name_key, int(row.birth_year))
        cand.setdefault(key, []).append((row.current_club_name or "", float(row.mv)))

    by_name: dict[str, list[tuple[str, float]]] = {}
    for row in tm.itertuples(index=False):
        by_name.setdefault(row.name_key, []).append((row.current_club_name or "", float(row.mv)))

    values, source = [], []
    for row in players.itertuples(index=False):
        year = int(row.birth_year) if pd.notna(row.birth_year) else None
        options = cand.get((row.name_key, year), []) if year else []
        picked, how = np.nan, "unmatched"
        if len(options) == 1:
            picked, how = options[0][1], "name_and_birth_year"
        elif len(options) > 1:
            scored = sorted(((_club_score(row.team, c), mv) for c, mv in options), reverse=True)
            if scored[0][0] > 0 and (len(scored) == 1 or scored[0][0] > scored[1][0]):
                picked, how = scored[0][1], "name_birth_year_and_club"
        if pd.isna(picked):
            options = by_name.get(row.name_key, [])
            scored = sorted(((_club_score(row.team, c), mv) for c, mv in options), reverse=True)
            if scored and scored[0][0] > 0 and (len(scored) == 1 or scored[0][0] > scored[1][0]):
                picked, how = scored[0][1], "name_and_club"
        values.append(picked)
        source.append(how)

    players["mv"] = values
    players["mv_match"] = source
    stats = {
        "players": int(len(players)),
        "matched": int(pd.notna(players["mv"]).sum()),
        "by_rule": players["mv_match"].value_counts().to_dict(),
    }
    return players, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out", default=str(PROCESSED / "players.csv"))
    args = ap.parse_args()
    raw = Path(args.raw)

    frames, gaps = [], []
    for league in LEAGUES:
        df, missing = load_league(league, raw)
        gaps.extend(missing)
        if not df.empty:
            frames.append(df)
    if not frames:
        print("no FBref data found in " + str(raw), file=sys.stderr)
        return 1

    players = pd.concat(frames, ignore_index=True)
    players = players[players["minutes"].fillna(0) > 0]

    tm = load_market_values(raw)
    players, match_stats = join_market_values(players, tm)

    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    players.to_csv(dest, index=False)

    REPORTS.mkdir(parents=True, exist_ok=True)
    report = {"rows": int(len(players)), "join": match_stats, "missing_columns": gaps}
    (REPORTS / "build_report.json").write_text(
        pd.Series(report).to_json(indent=2), encoding="utf-8"
    )

    print(f"{len(players)} player-seasons -> {dest}")
    print("market value join:", match_stats)
    if gaps:
        print("missing columns/pages:", gaps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
