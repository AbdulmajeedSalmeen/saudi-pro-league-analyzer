"""
Saudi Pro League - Match Outcome Predictor & Season Simulator
==============================================================
Single source of truth for feature engineering. Every place that
needs to build a feature row for the model (single predictions,
season simulation, the "Beat the Model" game in app.py) calls
build_feature_row() / predict_match_proba() below — no other file
should ever construct a feature DataFrame by hand.
"""

import pandas as pd
import numpy as np
import random as _random
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder


# ──────────────────────────────────────────────────────────
# 1. LOAD MATCH DATA
# ──────────────────────────────────────────────────────────
def load_data(path="data/spl_matches.csv"):
    df = pd.read_csv(path)
    results = df[df["section"] == "results"].copy()

    results["date"] = pd.to_datetime(
        results["date_label"].str.extract(r"(\d{1,2} \w{3} \d{4})")[0],
        format="%d %b %Y", errors="coerce"
    )
    results = results.sort_values(["season", "gameweek", "date"]).reset_index(drop=True)
    results["result_enc"] = results["result"].map({"H": 0, "D": 1, "A": 2})
    return results


# ──────────────────────────────────────────────────────────
# 2. HISTORICAL ROLLING FORM (no leakage — shifted by 1)
# ──────────────────────────────────────────────────────────
def build_team_history(results):
    records = []
    for idx, row in results.iterrows():
        h, a = row["home_team"], row["away_team"]
        hg, ag = row["home_goals"], row["away_goals"]
        if row["result"] == "H":
            h_pts, a_pts = 3, 0
        elif row["result"] == "A":
            h_pts, a_pts = 0, 3
        else:
            h_pts, a_pts = 1, 1
        records.append({"match_idx": idx, "team": h, "is_home": 1,
                         "points": h_pts, "scored": hg, "conceded": ag,
                         "win": 1 if row["result"] == "H" else 0})
        records.append({"match_idx": idx, "team": a, "is_home": 0,
                         "points": a_pts, "scored": ag, "conceded": hg,
                         "win": 1 if row["result"] == "A" else 0})
    return pd.DataFrame(records)


def add_rolling_features(team_log, window=5):
    team_log = team_log.sort_values(["team", "match_idx"]).reset_index(drop=True)
    for col, new_col in [("points", "form_points"), ("scored", "form_scored"),
                          ("conceded", "form_conceded"), ("win", "form_win_rate")]:
        shifted = team_log.groupby("team")[col].shift(1)
        team_log[new_col] = (
            shifted.groupby(team_log["team"])
            .rolling(window=window, min_periods=1).mean()
            .reset_index(level=0, drop=True)
        )
    form_cols = ["form_points", "form_scored", "form_conceded", "form_win_rate"]
    team_log[form_cols] = team_log[form_cols].fillna(team_log[form_cols].mean())
    return team_log


def attach_features(results, team_log):
    home_feats = team_log[team_log["is_home"] == 1][
        ["match_idx", "form_points", "form_scored", "form_conceded", "form_win_rate"]
    ].rename(columns={"form_points": "home_form_points", "form_scored": "home_form_scored",
                       "form_conceded": "home_form_conceded", "form_win_rate": "home_form_win_rate"})
    away_feats = team_log[team_log["is_home"] == 0][
        ["match_idx", "form_points", "form_scored", "form_conceded", "form_win_rate"]
    ].rename(columns={"form_points": "away_form_points", "form_scored": "away_form_scored",
                       "form_conceded": "away_form_conceded", "form_win_rate": "away_form_win_rate"})
    out = results.merge(home_feats, left_index=True, right_on="match_idx")
    out = out.merge(away_feats, on="match_idx")
    return out


def get_latest_form(team_log):
    """Each team's most recent rolling form, as a plain DataFrame with a 'team' column."""
    return (team_log.sort_values("match_idx")
            .groupby("team")[["form_points", "form_scored", "form_conceded", "form_win_rate"]]
            .last().reset_index())


# ──────────────────────────────────────────────────────────
# 3. TEAM FEATURES (squad value, AFC coeff, coach WR, real
#    SPL player stats scraped from spl.com.sa)
# ──────────────────────────────────────────────────────────
TEAM_FEATURE_RAW_COLS = [
    "squad_value_eur", "afc_coeff", "top_scorer_goals",
    "total_goals_season", "top_assister", "top_saves", "top_appearances",
]

def load_team_features(path="data/team_features.csv"):
    """Returns a DataFrame indexed by team name, with _norm columns added,
    or None if the file isn't found."""
    try:
        tf = pd.read_csv(path)
    except FileNotFoundError:
        return None

    for col in TEAM_FEATURE_RAW_COLS:
        if col in tf.columns:
            mx = tf[col].max()
            tf[f"{col}_norm"] = tf[col] / mx if mx > 0 else 0.0

    return tf.set_index("team")


SQUAD_FEATURE_COLS = ["squad_size", "avg_age"]

def load_squad_features(path="data/squad_features_by_season.csv"):
    """
    Season-aware squad composition (real roster size + average player age,
    scraped from spl.com.sa squad pages and corrected for the fact that the
    site shows each player's CURRENT age rather than their age that season).

    Returns two things:
      - by_season: full (team, season) -> squad_size/avg_age table, used to
        merge into HISTORICAL matches with leakage-free season alignment.
      - latest: one row per team (their most recent available season's
        squad), used for live single-match prediction / simulation where
        there's no specific historical season to key off.
    Returns (None, None) if the file isn't found.
    """
    try:
        sf = pd.read_csv(path)
    except FileNotFoundError:
        return None, None

    for col in SQUAD_FEATURE_COLS:
        mx = sf[col].max()
        sf[f"{col}_norm"] = sf[col] / mx if mx > 0 else 0.0

    by_season = sf.set_index(["team", "season"])

    latest_idx = sf.sort_values("season").groupby("team").tail(1)
    latest = latest_idx.set_index("team")

    return by_season, latest


# Columns pulled from team_features for a single side (home OR away).
# coach_winrate is already 0-1, so it has no _norm suffix.
TEAM_FEATURE_LOOKUP_COLS = [
    "squad_value_eur_norm", "afc_coeff_norm", "coach_winrate",
    "top_scorer_goals_norm", "top_assister_norm",
    "total_goals_season_norm", "top_saves_norm",
]

FEATURE_COLS_BASE = [
    "home_team_enc", "away_team_enc",
    "home_form_points", "away_form_points",
    "home_form_scored", "away_form_scored",
    "home_form_conceded", "away_form_conceded",
    "home_form_win_rate", "away_form_win_rate",
]

FEATURE_COLS_EXTRA = []
for col in TEAM_FEATURE_LOOKUP_COLS:
    FEATURE_COLS_EXTRA += [f"home_{col.replace('_norm','').replace('_eur','')}",
                           f"away_{col.replace('_norm','').replace('_eur','')}"]
# Resulting names: home_squad_value, away_squad_value, home_afc_coeff, away_afc_coeff,
# home_coach_winrate, away_coach_winrate, home_top_scorer_goals, away_top_scorer_goals,
# home_top_assister, away_top_assister, home_total_goals_season, away_total_goals_season,
# home_top_saves, away_top_saves

SQUAD_FEATURE_COLS_EXTRA = [
    "home_squad_size", "away_squad_size", "home_avg_age", "away_avg_age",
]

# Default fallback if no team_features.csv is found at all
FEATURE_COLS = FEATURE_COLS_BASE


# ──────────────────────────────────────────────────────────
# 4. PREPARE TRAINING FEATURES (vectorized, whole dataframe)
# ──────────────────────────────────────────────────────────
def prepare_features(df, team_features_path="data/team_features.csv",
                      squad_features_path="data/squad_features_by_season.csv"):
    """
    Encodes teams, merges team_features and squad_features (if available),
    and returns: df, le_home, le_away, feature_cols, team_features, squad_latest
    feature_cols grows from BASE -> +team_features EXTRA -> +squad EXTRA
    depending on what's available. squad_latest (one row per team, their
    most recent season) is returned separately for use in build_feature_row,
    since live predictions have no historical season to key off of.
    """
    le_home = LabelEncoder()
    le_away = LabelEncoder()
    all_teams = pd.concat([df["home_team"], df["away_team"]]).unique()
    le_home.fit(all_teams)
    le_away.fit(all_teams)
    df["home_team_enc"] = le_home.transform(df["home_team"])
    df["away_team_enc"] = le_away.transform(df["away_team"])

    team_features = load_team_features(team_features_path)
    feature_cols = list(FEATURE_COLS_BASE)

    if team_features is not None:
        for prefix, side_teams in [("home", df["home_team"]), ("away", df["away_team"])]:
            for col in TEAM_FEATURE_LOOKUP_COLS:
                out_name = f"{prefix}_{col.replace('_norm','').replace('_eur','')}"
                df[out_name] = side_teams.map(
                    lambda t: team_features.loc[t, col] if t in team_features.index else np.nan
                )
                df[out_name] = df[out_name].fillna(df[out_name].mean())
        feature_cols = list(FEATURE_COLS_BASE) + list(FEATURE_COLS_EXTRA)

    squad_by_season, squad_latest = load_squad_features(squad_features_path)

    if squad_by_season is not None:
        def squad_lookup(team, season, col):
            key = (team, season)
            if key in squad_by_season.index:
                return squad_by_season.loc[key, col]
            return np.nan

        for prefix, side_teams in [("home", df["home_team"]), ("away", df["away_team"])]:
            for raw_col, norm_col in [("squad_size", "squad_size_norm"), ("avg_age", "avg_age_norm")]:
                out_name = f"{prefix}_{raw_col}"
                df[out_name] = [
                    squad_lookup(t, s, norm_col) for t, s in zip(side_teams, df["season"])
                ]
                df[out_name] = df[out_name].fillna(df[out_name].mean())
        feature_cols = feature_cols + SQUAD_FEATURE_COLS_EXTRA

    return df, le_home, le_away, feature_cols, team_features, squad_latest


# ──────────────────────────────────────────────────────────
# 5. SHARED FEATURE-ROW BUILDER
#    *** THE ONLY place a single match's features get built ***
# ──────────────────────────────────────────────────────────
def build_feature_row(home, away, latest_form, le_home, le_away,
                       team_features, feature_cols, squad_latest=None):
    """
    Builds a single-row DataFrame ready for model.predict_proba(),
    using a team's current rolling form + team_features (if present) +
    squad_latest (each team's most recent scraped squad snapshot, if
    present). Returns None if either team has no form data or isn't a
    known team.
    """
    h_row = latest_form[latest_form["team"] == home]
    a_row = latest_form[latest_form["team"] == away]
    if h_row.empty or a_row.empty:
        return None
    h, a = h_row.iloc[0], a_row.iloc[0]

    try:
        h_enc = le_home.transform([home])[0]
        a_enc = le_away.transform([away])[0]
    except ValueError:
        return None

    row = {
        "home_team_enc": h_enc, "away_team_enc": a_enc,
        "home_form_points": h["form_points"], "away_form_points": a["form_points"],
        "home_form_scored": h["form_scored"], "away_form_scored": a["form_scored"],
        "home_form_conceded": h["form_conceded"], "away_form_conceded": a["form_conceded"],
        "home_form_win_rate": h["form_win_rate"], "away_form_win_rate": a["form_win_rate"],
    }

    if team_features is not None and any(c in feature_cols for c in FEATURE_COLS_EXTRA):
        def tf_val(team, col, default=0.5):
            if team in team_features.index:
                return float(team_features.loc[team, col])
            return default
        for col in TEAM_FEATURE_LOOKUP_COLS:
            out_name = col.replace("_norm", "").replace("_eur", "")
            row[f"home_{out_name}"] = tf_val(home, col)
            row[f"away_{out_name}"] = tf_val(away, col)

    if squad_latest is not None and any(c in feature_cols for c in SQUAD_FEATURE_COLS_EXTRA):
        def sq_val(team, col, default=0.5):
            if team in squad_latest.index:
                return float(squad_latest.loc[team, col])
            return default
        row["home_squad_size"] = sq_val(home, "squad_size_norm")
        row["away_squad_size"] = sq_val(away, "squad_size_norm")
        row["home_avg_age"] = sq_val(home, "avg_age_norm")
        row["away_avg_age"] = sq_val(away, "avg_age_norm")

    return pd.DataFrame([[row.get(c, 0.5) for c in feature_cols]], columns=feature_cols)


def predict_match_proba(model, home, away, latest_form, le_home, le_away,
                         team_features, feature_cols, squad_latest=None):
    """Convenience wrapper: returns [P(home win), P(draw), P(away win)] or None."""
    feat = build_feature_row(home, away, latest_form, le_home, le_away,
                              team_features, feature_cols, squad_latest=squad_latest)
    if feat is None:
        return None
    return model.predict_proba(feat)[0]


# ──────────────────────────────────────────────────────────
# 6. TRAIN MODEL
# ──────────────────────────────────────────────────────────
def train_model(df, feature_cols):
    X = df[feature_cols]
    y = df["result_enc"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )
    model = RandomForestClassifier(
        n_estimators=300, max_depth=10, random_state=42,
        class_weight="balanced_subsample"
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.2f}")
    print(classification_report(y_test, y_pred, target_names=["Home Win", "Draw", "Away Win"]))
    return model


# ──────────────────────────────────────────────────────────
# 7. FULL PIPELINE
# ──────────────────────────────────────────────────────────
def build_pipeline(path="data/spl_matches.csv", team_features_path="data/team_features.csv",
                    squad_features_path="data/squad_features_by_season.csv"):
    results = load_data(path)
    team_log = build_team_history(results)
    team_log = add_rolling_features(team_log, window=5)
    df = attach_features(results, team_log)
    df, le_home, le_away, feature_cols, team_features, squad_latest = prepare_features(
        df, team_features_path, squad_features_path)
    model = train_model(df, feature_cols)
    latest_form = get_latest_form(team_log)

    latest_season = results["season"].max()
    current_teams = sorted(pd.concat([
        results[results["season"] == latest_season]["home_team"],
        results[results["season"] == latest_season]["away_team"]
    ]).unique())

    feature_desc = ["form"]
    if team_features is not None:
        feature_desc.append("squad value/AFC coeff/coach win rate/player stats")
    if squad_latest is not None:
        feature_desc.append("real squad depth/age")
    print(f"✅ Using {len(feature_cols)} features ({' + '.join(feature_desc)})")

    return {
        "results": results,
        "model": model,
        "le_home": le_home,
        "le_away": le_away,
        "latest_form": latest_form,
        "current_teams": current_teams,
        "latest_season": latest_season,
        "team_features": team_features,
        "squad_latest": squad_latest,
        "feature_cols": feature_cols,
        "features_df": df,   # full historical match-level feature table (for Beat the Model etc.)
    }


# ──────────────────────────────────────────────────────────
# 8. ROLLING SEASON SIMULATION (single season, realistic points)
# ──────────────────────────────────────────────────────────
def simulate_season_rolling(model, le_home, le_away, latest_form, teams,
                             feature_cols, team_features=None, squad_latest=None, seed=42):
    _random.seed(seed)
    np.random.seed(seed)

    fixtures = [(h, a) for h in teams for a in teams if h != a]
    _random.shuffle(fixtures)
    gameweeks = [fixtures[i*9:(i+1)*9] for i in range(34)]

    form = {}
    for _, row in latest_form.iterrows():
        form[row["team"]] = {k: row[k] for k in
            ["form_points", "form_scored", "form_conceded", "form_win_rate"]}

    table = {t: {"pts": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0} for t in teams}
    alpha = 0.25

    # Build a tiny "live" latest_form-like frame we can keep feeding into
    # build_feature_row as form updates match by match.
    def form_df():
        return pd.DataFrame([{"team": t, **v} for t, v in form.items()])

    for gw_matches in gameweeks:
        for home, away in gw_matches:
            if home not in form or away not in form:
                continue

            feat = build_feature_row(home, away, form_df(), le_home, le_away,
                                      team_features, feature_cols, squad_latest=squad_latest)
            if feat is None:
                continue

            proba = model.predict_proba(feat)[0]
            outcome = np.random.choice(["H", "D", "A"], p=proba)

            hf, af = form[home], form[away]
            avg_h = max(0.5, hf["form_scored"]*0.85 + af["form_conceded"]*0.15)
            avg_a = max(0.5, af["form_scored"]*0.85 + hf["form_conceded"]*0.15)
            hg = int(np.random.poisson(avg_h))
            ag = int(np.random.poisson(avg_a))
            if outcome == "H" and hg <= ag: hg = ag + 1
            elif outcome == "A" and ag <= hg: ag = hg + 1
            elif outcome == "D": ag = hg

            if outcome == "H":
                table[home]["pts"] += 3; table[home]["w"] += 1; table[away]["l"] += 1
                h_p, a_p, h_w, a_w = 3, 0, 1, 0
            elif outcome == "A":
                table[away]["pts"] += 3; table[away]["w"] += 1; table[home]["l"] += 1
                h_p, a_p, h_w, a_w = 0, 3, 0, 1
            else:
                table[home]["pts"] += 1; table[away]["pts"] += 1
                table[home]["d"] += 1; table[away]["d"] += 1
                h_p, a_p, h_w, a_w = 1, 1, 0, 0

            table[home]["gf"] += hg; table[home]["ga"] += ag
            table[away]["gf"] += ag; table[away]["ga"] += hg

            for t, p, s, c, w in [(home, h_p, hg, ag, h_w), (away, a_p, ag, hg, a_w)]:
                form[t]["form_points"] = (1-alpha)*form[t]["form_points"] + alpha*p
                form[t]["form_scored"] = (1-alpha)*form[t]["form_scored"] + alpha*s
                form[t]["form_conceded"] = (1-alpha)*form[t]["form_conceded"] + alpha*c
                form[t]["form_win_rate"] = (1-alpha)*form[t]["form_win_rate"] + alpha*w

    out = pd.DataFrame(table).T
    out["gd"] = out["gf"] - out["ga"]
    return out.sort_values(["pts", "gd", "gf"], ascending=False)


def simulate_season_multi(model, le_home, le_away, latest_form, teams,
                           feature_cols, team_features=None, squad_latest=None, n=30):
    """Run N season simulations, return (avg_points_series, title_probability_series)."""
    all_pts = {t: [] for t in teams}
    title_count = {t: 0 for t in teams}

    for seed in range(n):
        s = simulate_season_rolling(model, le_home, le_away, latest_form, teams,
                                     feature_cols, team_features=team_features,
                                     squad_latest=squad_latest, seed=seed)
        for t in teams:
            all_pts[t].append(float(s.loc[t, "pts"]) if t in s.index else 0.0)
        title_count[s.index[0]] = title_count.get(s.index[0], 0) + 1

    avg = pd.Series({t: np.mean(v) for t, v in all_pts.items()}).sort_values(ascending=False)
    title_pct = pd.Series({t: title_count.get(t, 0)/n*100 for t in teams}).sort_values(ascending=False)
    return avg, title_pct


# ──────────────────────────────────────────────────────────
# 9. MAIN (CLI mode)
# ──────────────────────────────────────────────────────────
def main():
    pipeline = build_pipeline()
    print("\n" + "=" * 50)
    print("SIMULATING NEXT SEASON (30 runs, averaged)")
    print("=" * 50)

    avg_pts, title_pct = simulate_season_multi(
        pipeline["model"], pipeline["le_home"], pipeline["le_away"],
        pipeline["latest_form"], pipeline["current_teams"],
        pipeline["feature_cols"], team_features=pipeline["team_features"],
        squad_latest=pipeline["squad_latest"], n=30
    )

    print(f"\nPredicted final table for the season after {pipeline['latest_season']}:\n")
    for i, (team, pts) in enumerate(avg_pts.items(), start=1):
        chance = title_pct.get(team, 0)
        print(f"{i:>2}. {team:<15} {pts:>5.1f} pts   {chance:>4.0f}% title chance")

    print(f"\n🏆 Most likely Champion: {avg_pts.index[0]}")


if __name__ == "__main__":
    main()