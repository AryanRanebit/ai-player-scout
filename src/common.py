"""Shared config and small helpers for the scout pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = ROOT / "outputs" / "figures"

SEASON = "2025-2026"

# FBref competition ids and URL slugs for the Big 5 leagues.
LEAGUES = {
    "EPL": ("9", "Premier-League-Stats", "Premier League"),
    "LaLiga": ("12", "La-Liga-Stats", "La Liga"),
    "SerieA": ("11", "Serie-A-Stats", "Serie A"),
    "Bundesliga": ("20", "Bundesliga-Stats", "Bundesliga"),
    "Ligue1": ("13", "Ligue-1-Stats", "Ligue 1"),
}

# FBref player stat tables we pull.
#
# Only the first two carry numbers for anonymous readers in the current FBref
# snapshot. The passing, defense and possession tables load for player rows with
# every stat cell empty (the cells ship with class "iz" and no value), so the
# pipeline does not depend on them. See the README for what that costs.
TABLES = ["standard", "shooting"]

# Minutes filter. 900 minutes is ten full matches; below that the per-90 rates
# are too noisy to train a value model on.
MIN_MINUTES_MODEL = 900
MIN_MINUTES_SIMILARITY = 300

POSITION_GROUPS = {
    "GK": "Goalkeeper",
    "DF": "Defender",
    "MF": "Midfielder",
    "FW": "Forward",
}


def position_group(pos: str) -> str:
    """Collapse FBref position strings ('DF,MF', 'FW,MF') to one group."""
    if not isinstance(pos, str) or not pos.strip():
        return "Unknown"
    first = pos.split(",")[0].strip().upper()
    return POSITION_GROUPS.get(first, "Unknown")


def fbref_id(href: str) -> str:
    """'/en/players/8b7c9d1f/Brenden-Aaronson' -> '8b7c9d1f'."""
    if not isinstance(href, str):
        return ""
    parts = [p for p in href.split("/") if p]
    if len(parts) >= 3 and parts[0] == "en" and parts[1] == "players":
        return parts[2]
    return ""


def ensure_dirs():
    for d in (RAW, PROCESSED, REPORTS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
