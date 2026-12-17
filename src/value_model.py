"""Train the market-value model and flag undervalued players.

Target: log(market value in EUR). Features: per-90 performance rates, age,
minutes and position group. Model: XGBoost regressor.

The minutes filter is the point of this script. A player with 200 minutes can
post a silly per-90 rate off one good game, and a model trained on those rows
learns noise. Everything here uses 900+ minutes (ten full matches); the
similarity search allows 300+ but flags them.

Metrics printed and saved are from a 5-fold cross-validation on the same
filtered set, plus a median baseline so the numbers mean something.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MIN_MINUTES_MODEL, PROCESSED, REPORTS  # noqa: E402

FEATURES = [
    "goals90",
    "assists90",
    "shots90",
    "sot90",
    "sot_pct",
    "goals_per_shot",
    "goals_per_sot",
    "starts_share",
]
TARGET = "mv"

PARAMS = dict(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    min_child_weight=3,
    random_state=42,
    n_jobs=4,
)


def design_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    X = df[[c for c in FEATURES if c in df.columns]].copy()
    X["age"] = df["age"]
    X["log_nineties"] = np.log1p(df["nineties"])
    for grp in ("Midfielder", "Forward"):
        X[f"pos_{grp}"] = (df["position_group"] == grp).astype(int)
    for lg in ("LaLiga", "SerieA", "Bundesliga", "Ligue1"):
        X[f"league_{lg}"] = (df["league"] == lg).astype(int)
    return X, list(X.columns)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", default=str(PROCESSED / "players.csv"))
    ap.add_argument("--min-minutes", type=int, default=MIN_MINUTES_MODEL)
    args = ap.parse_args()

    df = pd.read_csv(args.players)
    outfield = df[df["position_group"].isin(["Midfielder", "Forward"])].copy()
    train = outfield[(outfield["minutes"] >= args.min_minutes) & (outfield[TARGET] > 0)].copy()
    train = train.dropna(subset=[c for c in FEATURES if c in train.columns])
    if len(train) < 60:
        print(f"only {len(train)} usable rows - not enough to train", file=sys.stderr)
        return 1

    X, cols = design_matrix(train)
    y = np.log1p(train[TARGET].to_numpy())

    # 5-fold CV on the filtered set.
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(train))
    fold_r2, fold_mae = [], []
    for tr_idx, te_idx in kf.split(X):
        model = xgb.XGBRegressor(**PARAMS)
        model.fit(X.iloc[tr_idx], y[tr_idx])
        pred = model.predict(X.iloc[te_idx])
        oof[te_idx] = pred
        fold_r2.append(r2_score(y[te_idx], pred))
        fold_mae.append(mean_absolute_error(y[te_idx], pred))

    # Baseline: predict the median log value for everyone.
    baseline_pred = np.full(len(y), np.median(y))
    metrics = {
        "rows_train": int(len(train)),
        "minutes_filter": args.min_minutes,
        "features": cols,
        "cv_folds": 5,
        "r2_log_cv": round(float(r2_score(y, oof)), 4),
        "r2_log_fold_mean": round(float(np.mean(fold_r2)), 4),
        "r2_log_fold_std": round(float(np.std(fold_r2)), 4),
        "mae_log_cv": round(float(mean_absolute_error(y, oof)), 4),
        "mae_eur_cv_median": int(np.median(np.abs(np.expm1(oof) - np.expm1(y)))),
        "median_abs_pct_error": round(
            float(np.median(np.abs(np.expm1(oof) - np.expm1(y)) / np.expm1(y)) * 100), 1
        ),
        "baseline_r2_log": round(float(r2_score(y, baseline_pred)), 4),
        "baseline_mae_log": round(float(mean_absolute_error(y, baseline_pred)), 4),
    }

    # Final model on all filtered rows, then score the whole outfield pool.
    model = xgb.XGBRegressor(**PARAMS)
    model.fit(X, y)

    pool = outfield[outfield[TARGET] > 0].copy()
    pool = pool.dropna(subset=[c for c in FEATURES if c in pool.columns])
    Xp, _ = design_matrix(pool)
    pool["pred_log_mv"] = model.predict(Xp)
    pool["pred_mv"] = np.expm1(pool["pred_log_mv"])
    pool["residual_log"] = np.log1p(pool[TARGET]) - pool["pred_log_mv"]
    pool["value_ratio"] = pool["pred_mv"] / pool[TARGET]
    pool["low_minutes"] = pool["minutes"] < args.min_minutes

    PROCESSED.mkdir(parents=True, exist_ok=True)
    pool.to_csv(PROCESSED / "predictions.csv", index=False)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    importance = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
    metrics["feature_importance"] = {k: round(float(v), 4) for k, v in importance.items()}
    (REPORTS / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("\ntop features:")
    print(importance.head(8).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
