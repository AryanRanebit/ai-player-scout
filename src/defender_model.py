"""Defender ranking: separate centre-back and full-back value models.

Why a separate module: the attacking model in value_model.py has no defensive
features, so it cannot rank defenders at all. This one is built on StatsBomb open
event data, which has the real defensive events.

Three design choices that matter:

1. **Centre-backs and full-backs are modelled separately.** Their jobs differ:
   a CB's output is aerial duels, blocks and clearances in his own box; a FB's is
   tackles wide, recovery runs and progression up the line. One model for both
   would average those into noise.

2. **Rates are per 1000 opponent touches, not per 90.** A CB at a possession-heavy
   club faces far fewer defensive actions than one at a side that defends all
   game. Per-90 punishes him for his team's style; per-1000-opponent-touches
   measures what he did with the defending he actually had to do. The denominator
   is the opposing team's ball receipts while the player was on the pitch.

3. **Role-aware features.** Aerial duels, blocks, interceptions, clearances,
   dribbled past, recoveries and pressures, plus ball-playing (progressive
   passes, passes into the final third, progressive carries, aerial win rate),
   because a modern centre-back is judged on progression too.

Coverage: this is 2015/16, not 2025/26. See the README - StatsBomb's open data
has complete Big 5 seasons only for the Premier League and Serie A in 2015/16.

Usage
    python src/defender_model.py
"""
from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGURES, PROCESSED, RAW, REPORTS, ROOT  # noqa: E402

CB_POSITIONS = {"Center Back", "Left Center Back", "Right Center Back"}
FB_POSITIONS = {"Left Back", "Right Back", "Left Wing Back", "Right Wing Back"}
VALUE_DATE = "2016-06-30"
MIN_MINUTES = 900

# This data set records only the losing side of an aerial duel, so there is no
# aerial win rate; headed clearances are the honest proxy for aerial defensive
# work and the loss count is kept separately.
RATE_FEATURES = [
    "tackles", "tackles_won", "interceptions", "blocks", "clearances",
    "headed_clearances", "dribbled_past", "aerials_lost", "recoveries", "pressures",
    "progressive_passes", "final_third_passes", "progressive_carries",
]
PARAMS = dict(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.9,
              colsample_bytree=0.9, reg_lambda=2.0, min_child_weight=4,
              random_state=42, n_jobs=4)


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower().replace("-", " ").replace("'", "")
    return " ".join(s.split())


def load_values() -> pd.DataFrame:
    """Each player's market value closest to the end of the 2015/16 season."""
    vals = pd.read_csv(RAW / "player_valuations.csv", usecols=["player_id", "date", "market_value_in_eur"])
    vals["date"] = pd.to_datetime(vals["date"], errors="coerce")
    target = pd.Timestamp(VALUE_DATE)
    vals["gap"] = (vals["date"] - target).abs()
    nearest = (vals.sort_values("gap").drop_duplicates("player_id")
                   .set_index("player_id")["market_value_in_eur"])
    players = pd.read_csv(RAW / "players.csv", low_memory=False)
    players["name_key"] = players["name"].map(norm)
    players["dob"] = pd.to_datetime(players["date_of_birth"], errors="coerce")
    players["age_2016"] = 2016 - players["dob"].dt.year
    players["mv"] = players["player_id"].map(nearest)
    return players[["player_id", "name", "name_key", "age_2016", "mv",
                    "current_club_name", "sub_position"]]


def join_values(df: pd.DataFrame, tm: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    tm = tm[tm["mv"].notna() & (tm["mv"] > 0)]
    counts = tm.groupby("name_key").size()
    unique = tm[tm["name_key"].isin(counts[counts == 1].index)]
    mapping = unique.set_index("name_key")["mv"]
    ages = unique.set_index("name_key")["age_2016"]
    df["name_key"] = df["player"].map(norm)
    df["mv"] = df["name_key"].map(mapping)
    df["age_2016"] = df["name_key"].map(ages)
    stats = {"players": int(len(df)), "matched": int(df["mv"].notna().sum())}
    return df, stats


def per1000(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for f in RATE_FEATURES:
        df[f"{f}_p1000"] = df[f] / df["opp_touches"] * 1000
    return df


def design(df: pd.DataFrame) -> pd.DataFrame:
    cols = [f"{f}_p1000" for f in RATE_FEATURES]
    X = df[cols].copy()
    X["age"] = df["age_2016"]
    X["log_minutes"] = np.log1p(df["minutes"])
    X["serie_a"] = (df["league"] == "Serie A").astype(int)
    return X


def fit_group(df: pd.DataFrame, label: str) -> tuple[pd.DataFrame, dict, xgb.XGBRegressor, list[str]]:
    d = df[(df["minutes"] >= MIN_MINUTES) & (df["mv"] > 0)].copy()
    X = design(d)
    keep = X.notna().all(axis=1)
    d, X = d[keep], X[keep]
    y = np.log1p(d["mv"].to_numpy())

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(d))
    for tr, te in kf.split(X):
        m = xgb.XGBRegressor(**PARAMS)
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict(X.iloc[te])

    baseline = np.full(len(y), np.median(y))
    metrics = {
        "group": label,
        "rows": int(len(d)),
        "r2_log_cv": round(float(r2_score(y, oof)), 4),
        "mae_log_cv": round(float(mean_absolute_error(y, oof)), 4),
        "median_abs_eur": int(np.median(np.abs(np.expm1(oof) - np.expm1(y)))),
        "median_abs_pct": round(float(np.median(np.abs(np.expm1(oof) - np.expm1(y)) / np.expm1(y)) * 100), 1),
        "baseline_r2": round(float(r2_score(y, baseline)), 4),
    }

    # The shortlist must use out-of-fold predictions. An in-sample prediction
    # sits almost on top of the actual value, which makes every player look
    # fairly priced and hides the real spread.
    full = d.copy()
    full["pred_mv"] = np.expm1(oof)
    full["residual_log"] = np.log1p(full["mv"]) - np.log1p(full["pred_mv"])

    model = xgb.XGBRegressor(**PARAMS)
    model.fit(X, y)
    full["value_ratio"] = full["pred_mv"] / full["mv"]
    full["group"] = label
    return full, metrics, model, list(X.columns)


def main() -> int:
    raw = pd.read_csv(PROCESSED / "defenders_raw.csv")
    tm = load_values()
    df, join_stats = join_values(raw, tm)

    # League label comes from the team list: the two seasons are disjoint sets.
    serie_a_teams = {
        "Atalanta", "Bologna", "Carpi", "Chievo Verona", "Empoli", "Fiorentina",
        "Frosinone", "Genoa", "Hellas Verona", "Inter", "Juventus", "Lazio",
        "Milan", "Napoli", "Palermo", "Roma", "Sampdoria", "Sassuolo", "Torino",
        "Udinese",
    }
    df["league"] = np.where(df["team"].isin(serie_a_teams), "Serie A", "Premier League")
    df = per1000(df)

    cb = df[df["position"].isin(CB_POSITIONS)]
    fb = df[df["position"].isin(FB_POSITIONS)]

    results, metrics_all = {}, {}
    for label, part in (("Centre-back", cb), ("Full-back", fb)):
        full, metrics, model, cols = fit_group(part, label)
        results[label] = full
        metrics_all[label] = metrics
        metrics_all[label]["top_features"] = {
            k: round(float(v), 3)
            for k, v in sorted(zip(cols, model.feature_importances_), key=lambda x: -x[1])[:6]
        }

    all_def = pd.concat(results.values(), ignore_index=True)
    all_def.to_csv(PROCESSED / "defender_predictions.csv", index=False)

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "defender_metrics.json").write_text(
        json.dumps({"join": join_stats, "models": metrics_all}, indent=2), encoding="utf-8"
    )

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (label, d) in zip(axes, results.items()):
        ax.scatter(d["mv"] / 1e6, d["pred_mv"] / 1e6, s=18, alpha=0.6)
        hi = max(d["mv"].max(), d["pred_mv"].max()) / 1e6 * 1.2
        ax.plot([0.05, hi], [0.05, hi], "k--", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(0.05, hi); ax.set_ylim(0.05, hi)
        ax.set_xlabel("Actual value, EUR m (log)")
        ax.set_title(f"{label} (n={len(d)})")
    axes[0].set_ylabel("Predicted value, EUR m (log)")
    fig.suptitle("Defender value model, PL + Serie A 2015/16, 900+ minutes")
    fig.tight_layout()
    fig.savefig(FIGURES / "defender_value_scatter.png", dpi=140)
    plt.close(fig)

    # Rank by value ratio among players worth at least EUR 5m: below that the
    # absolute gaps are rounding noise and the list fills with free transfers.
    ranked = all_def[all_def["mv"] >= 5e6].sort_values("value_ratio", ascending=False)
    top = ranked.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([f"{r.player} ({r.team[:14]})" for r in top.itertuples()], top["value_ratio"])
    ax.axvline(1.0, color="black", lw=1, ls="--")
    ax.set_xlabel("Predicted value / actual value")
    ax.set_title("Most undervalued defenders (900+ minutes)")
    fig.tight_layout()
    fig.savefig(FIGURES / "defender_undervalued.png", dpi=140)
    plt.close(fig)

    out = ROOT / "outputs" / "defender_shortlist.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["group", "player", "team", "league", "position", "age_2016", "minutes",
            "mv", "pred_mv", "value_ratio", "residual_log"]
    all_def["rank_in_group"] = (all_def[all_def["mv"] >= 5e6]
                                .groupby("group")["value_ratio"]
                                .rank(ascending=False, method="first"))
    all_def.sort_values(["group", "value_ratio"], ascending=[True, False])[cols].to_csv(out, index=False)

    print(json.dumps(metrics_all, indent=2))
    print(f"\njoin: {join_stats}")
    for label in results:
        g = results[label][results[label]["mv"] >= 5e6].sort_values("value_ratio", ascending=False).head(3)
        print(f"\n{label} bargains (EUR 5m+): " + ", ".join(
            f"{r.player} ({r.team}, EUR {r.mv/1e6:.1f}m -> {r.pred_mv/1e6:.1f}m)" for r in g.itertuples()))
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
