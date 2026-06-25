"""
squad_analytics.py
Standalone module for squad composition analysis.
Reads data/squad_history_clean.csv and data/squad_features_by_season.csv
and exposes three things consumed by app.py:
  - get_age_identity(team)  -> (trait_id, info_dict)
  - get_squad_turnover(team) -> DataFrame (season, retained_pct, turnover_pct, ...)
  - AGE_TRAITS               -> dict of display text/emoji per trait_id
"""

import re, unicodedata
import pandas as pd
import numpy as np

# ──────────────────────────────────────────────────────────
# Load data
# ──────────────────────────────────────────────────────────
def _load(squad_path="data/squad_history_clean.csv",
          features_path="data/squad_features_by_season.csv"):
    try:
        squad = pd.read_csv(squad_path)
        features = pd.read_csv(features_path)
        return squad, features
    except FileNotFoundError:
        return None, None

_SQUAD, _FEATURES = _load()

def _normalize(s):
    s = str(s).replace("-", " ").lower()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z\s]", "", s)
    return " ".join(s.split())


# ──────────────────────────────────────────────────────────
# Age identity traits
# ──────────────────────────────────────────────────────────
AGE_TRAITS = {
    "youth_project": (
        "🌱", "Youth Project", "مشروع شباب",
        "Squad average age is well below the league norm",
        "متوسط عمر التشكيلة أقل بكثير من معدل الدوري",
    ),
    "aging_squad": (
        "⏳", "Aging Squad", "تشكيلة متقدمة في السن",
        "Experienced but ageing group — a rebuild may be near",
        "مجموعة ذات خبرة لكنها في تقدم بالسن — إعادة البناء قد تقترب",
    ),
    "rejuvenating": (
        "🔄", "Rebuilding Youth", "تجديد الشباب",
        "Squad average age has dropped significantly over the past 3 seasons",
        "انخفض متوسط عمر التشكيلة بشكل ملحوظ خلال المواسم الثلاثة الماضية",
    ),
    "ageing_trend": (
        "📈", "Rising Average Age", "ارتفاع متوسط العمر",
        "Squad average age is climbing — fresh blood needed soon",
        "متوسط عمر التشكيلة يرتفع — يحتاج لوجوه شابة قريباً",
    ),
    "prime_age": (
        "💪", "Prime-Age Core", "نواة في عمر الذروة",
        "Squad average age sits in the league's prime-performance window",
        "متوسط عمر التشكيلة في النافذة المثلى للأداء في الدوري",
    ),
    "balanced_age": (
        "⚖️", "Balanced Squad", "تشكيلة متوازنة",
        "Mix of youth and experience across the roster",
        "مزيج من الشباب والخبرة في قائمة الفريق",
    ),
}

_LEAGUE_AVG = None
_LEAGUE_STD = None

def _ensure_league_stats():
    global _LEAGUE_AVG, _LEAGUE_STD
    if _LEAGUE_AVG is None and _FEATURES is not None:
        _LEAGUE_AVG = _FEATURES["avg_age"].mean()
        _LEAGUE_STD = _FEATURES["avg_age"].std()
        if _LEAGUE_STD == 0:
            _LEAGUE_STD = 1.0


def get_age_identity(team):
    """
    Returns (trait_id, info_dict) for the team's current squad.
    info_dict contains: avg_age, z_score, age_trend_3y, season, squad_size.
    Falls back to ('balanced_age', {}) if data is unavailable.
    """
    if _FEATURES is None:
        return "balanced_age", {}
    _ensure_league_stats()

    team_rows = _FEATURES[_FEATURES["team"] == team].sort_values("season")
    if team_rows.empty:
        return "balanced_age", {}

    latest = team_rows.iloc[-1]
    avg_age = latest["avg_age"]
    z = (avg_age - _LEAGUE_AVG) / _LEAGUE_STD

    trend = 0.0
    if len(team_rows) >= 3:
        trend = float(team_rows["avg_age"].values[-1] - team_rows["avg_age"].values[-3])

    if z <= -1.2:
        trait = "youth_project"
    elif z >= 1.2:
        trait = "aging_squad"
    elif trend <= -0.8:
        trait = "rejuvenating"
    elif trend >= 0.8:
        trait = "ageing_trend"
    else:
        trait = "prime_age"

    return trait, {
        "avg_age": round(float(avg_age), 1),
        "z_score": round(float(z), 2),
        "age_trend_3y": round(float(trend), 2),
        "season": latest["season"],
        "squad_size": int(latest["squad_size"]),
        "pct_saudi": round(float(latest["pct_saudi"]), 1),
        "league_avg_age": round(float(_LEAGUE_AVG), 1),
    }


def get_age_trend_series(team):
    """Returns a DataFrame of avg_age by season for the given team (for charting)."""
    if _FEATURES is None:
        return pd.DataFrame()
    return _FEATURES[_FEATURES["team"] == team][["season", "avg_age", "squad_size", "pct_saudi"]].sort_values("season").reset_index(drop=True)


def get_all_teams_age_snapshot(season=None):
    """Returns the latest available squad age snapshot for every team, optionally filtered by season."""
    if _FEATURES is None:
        return pd.DataFrame()
    if season:
        rows = _FEATURES[_FEATURES["season"] == season]
    else:
        rows = _FEATURES.sort_values("season").groupby("team").tail(1)
    _ensure_league_stats()
    rows = rows.copy()
    rows["z_score"] = (rows["avg_age"] - _LEAGUE_AVG) / _LEAGUE_STD
    return rows.sort_values("avg_age").reset_index(drop=True)


# ──────────────────────────────────────────────────────────
# Squad turnover tracker
# ──────────────────────────────────────────────────────────
def get_squad_turnover(team):
    """
    Returns a DataFrame with season-on-season turnover for the given team.
    Columns: season, prev_season, squad_size_prev, squad_size_cur,
             retained, retained_pct, turnover_pct.

    Identity matching uses player_id where both seasons have a verified id,
    with a normalized-name fallback for unverified rows.
    """
    if _SQUAD is None:
        return pd.DataFrame()

    t = _SQUAD[(_SQUAD["team"] == team) & (_SQUAD["position"] != "Manager")].copy()
    t["name_norm"] = t["player_name"].apply(_normalize)
    seasons = sorted(t["season"].unique())

    rows = []
    for i in range(1, len(seasons)):
        prev_s, cur_s = seasons[i - 1], seasons[i]
        prev = t[t["season"] == prev_s]
        cur  = t[t["season"] == cur_s]

        prev_ids  = set(prev.loc[prev["id_verified"] == True,  "player_id"].dropna())
        cur_ids   = set(cur.loc[cur["id_verified"]  == True,  "player_id"].dropna())
        prev_unv  = set(prev.loc[prev["id_verified"] != True,  "name_norm"])
        cur_unv   = set(cur.loc[cur["id_verified"]  != True,  "name_norm"])

        retained = len(prev_ids & cur_ids) + len(prev_unv & cur_unv)
        n_prev = len(prev)
        ret_pct = round(retained / n_prev * 100, 1) if n_prev > 0 else None

        rows.append({
            "season":          cur_s,
            "prev_season":     prev_s,
            "squad_size_prev": n_prev,
            "squad_size_cur":  len(cur),
            "retained":        retained,
            "retained_pct":    ret_pct,
            "turnover_pct":    round(100 - ret_pct, 1) if ret_pct is not None else None,
        })

    return pd.DataFrame(rows)


def get_nationality_breakdown(team, season=None):
    """
    Returns a dict with saudi_pct, foreign_pct, top_foreign_nations
    for the given team (and optional specific season).
    """
    if _SQUAD is None:
        return {}

    t = _SQUAD[(_SQUAD["team"] == team) & (_SQUAD["position"] != "Manager")]
    if season:
        t = t[t["season"] == season]
    else:
        t = t[t["season"] == t["season"].max()]

    if t.empty:
        return {}

    total = len(t)
    saudi = (t["nationality"] == "SAU").sum()
    foreign_df = t[t["nationality"] != "SAU"]["nationality"].value_counts()

    return {
        "saudi_pct": round(saudi / total * 100, 1),
        "foreign_pct": round((total - saudi) / total * 100, 1),
        "top_foreign": foreign_df.head(5).to_dict(),
        "total_players": total,
        "season": t["season"].max(),
    }