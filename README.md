# ⚽ Saudi Pro League Analyzer

> Machine learning match predictor and data hub for the Roshn Saudi Professional League — built from scratch with real scraped data, a Random Forest classifier, Monte Carlo season simulation, and a fully bilingual (English/Arabic) Streamlit app.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Charts-Plotly%20Interactive-3F4F75?logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## What This Is

A portfolio-grade data science project built around Saudi football. Every number comes from real data scraped directly from the official SPL website — 15 seasons of match results, live player stats, and full squad rosters for all 18 current teams. The machine learning model predicts home win / draw / away win probabilities, powers a Monte Carlo season simulator, and drives a "Beat the Model" game where you go head-to-head against the classifier on real historical fixtures.

The app is fully bilingual — switch between English and Arabic at any point, with the entire layout (text, alignment, column order) mirroring right-to-left when Arabic is active.

---

## Live Features

| Tab | What It Does |
|-----|-------------|
| 🔮 **Match Predictor** | Select any two teams → win/draw/away probabilities + interactive radar chart comparing Attack, Defense, Squad Value, Coach, Form, and AFC Pedigree |
| 🥊 **Beat the Model** | A real historical fixture is shown with the score hidden. You guess the result, then the model reveals its own prediction. Running score tracked per session — balloons if you win |
| 🏆 **Next Season Forecast** | 30-run Monte Carlo simulation of a full 34-gameweek season with Poisson-sampled scorelines and exponential form decay. Shows predicted table, title race probabilities, and a live gameweek-by-gameweek walkthrough chart |
| ⚔️ **Head to Head** | Full historical record between any two clubs — win share, goals per season, next-meeting prediction |
| 👤 **Team Profile** | Points-per-season line chart with trophy annotations, W/D/L stacked bar, goals scored vs conceded, biggest wins and worst defeats, auto-generated Team Identity card (e.g. ⚡ High-Octane Attack, 👑 Galácticos) |
| 📜 **All-Time Records** | Title count, longest win streaks, most goals all-time, highest-scoring matches, season-by-season champion table, peak attendance |
| 📈 **Analytics** | Goals per match over 15 seasons, home/away/draw rate trends, goals by gameweek, attendance trend (with COVID annotation), per-season team goal breakdown |
| 🧬 **Squad DNA** | Interactive league-wide squad age comparison, per-team age trend across 15 seasons, season-on-season squad turnover tracker (% of roster changed each summer), and nationality breakdown with flag icons |
---
## 🖥️ Try it 

👉 **[Try the app here](https://abdulmajeedsalmeen-saudi-pro-league-analyzer-app-hessww.streamlit.app)** ← 
---

## Data Pipeline

### Match Data — `spl_matches.csv`
Scraped from `spl.com.sa` using Selenium (JS-rendered site, cookie-accept + page-text-regex parsing). Covers every match result across all 15 seasons of the modern SPL era:

- **3,392 matches** across 15 seasons (2011/12 – 2025/26)
- Fields: season, gameweek, date, home/away team, score, home/away goals, result (H/D/A), venue, city, attendance

### Team Features — `team_features.csv`
Combines manually researched values with live-scraped current-season stats:

| Feature | Source |
|---------|--------|
| `squad_value_eur` | Manually researched market valuations |
| `afc_coeff` | AFC Asian Champions League coefficient |
| `coach_winrate` | Historical win rate per current manager |
| `top_scorer_goals` | Scraped from SPL team stats page |
| `total_goals_season` | Scraped from SPL league table |
| `top_assister` | Scraped from SPL team stats page |
| `top_saves` | Scraped from SPL goalkeeper stats |

All numeric features are min-max normalized to [0, 1] before entering the model.

### Squad History — `squad_history_clean.csv`
5,879 player-season rows scraped from the SPL squad pages (`/squad?compSeason=ID`), covering all 18 current teams across all 15 seasons:

- 162 unique team-season combinations
- Fields: team, season, player_id (SPL's stable numeric ID), player_slug, player_name, shirt_number, age, position, nationality
- **91.5% of rows have a verified `player_id`** — the other 8.5% still have valid name/position/nationality but no stable cross-season identifier (these are players whose age was missing on the source page, causing the positional ID-assignment to become unresolvable)
- Age values on the SPL site reflect each player's **current real-life age** (not their age during that historical season) — this is corrected in the pipeline: `age_at_season = age_scraped - (2026 - season_end_year)`

### Season-Level Squad Features — `squad_features_by_season.csv`
Aggregated per team-season from the squad history:

- `squad_size` — total outfield + goalkeeper count (excluding manager)
- `avg_age` — mean corrected age at that season
- `pct_saudi` — share of Saudi nationals in the squad

These are used as **season-aligned training features** — the 2017/18 Al Hilal row gets their actual 2017/18 values, not today's. This is genuinely leak-free in a way the static team_features.csv values are not.

---

## Machine Learning Model

**Algorithm:** `RandomForestClassifier` (scikit-learn)  
**Task:** 3-class classification — Home Win (H), Draw (D), Away Win (A)  
**Accuracy:** 51% on held-out test set (+54% above the 33% random baseline for a 3-class problem)

### Feature Set (28 total)

**Rolling form features (10)** — computed from a 5-match sliding window, shifted by 1 match to prevent leakage:
- `home_form_points`, `away_form_points`
- `home_form_scored`, `away_form_scored`
- `home_form_conceded`, `away_form_conceded`
- `home_form_win_rate`, `away_form_win_rate`
- `home_team_enc`, `away_team_enc` (label-encoded team identity)

**Static team-quality features (14)** — from `team_features.csv`, normalized:
- Squad value, AFC coefficient, coach win rate
- Top scorer goals, top assister, total goals this season, goalkeeper saves

**Season-aware squad features (4)** — from `squad_features_by_season.csv`, season-aligned:
- `home_squad_size`, `away_squad_size`
- `home_avg_age`, `away_avg_age`

### Key Architecture Decision — Single Feature Builder
All three places that need a feature row (single-match prediction, season simulation, Beat the Model) call the same `build_feature_row()` function in `predict.py`. This was the root cause of most early bugs — three separate implementations inevitably drifted out of sync. Consolidating to one function made every subsequent fix apply everywhere automatically.

### Season Simulation
The Monte Carlo simulator runs 30 full seasons (34 gameweeks, 18 teams, 306 fixtures per run). Each fixture:
1. Calls `build_feature_row()` with live-updated rolling form
2. Samples from `predict_proba()` distribution rather than always taking argmax (so upsets happen)
3. Samples goals from a Poisson distribution calibrated to each team's current form
4. Applies exponential form decay (α = 0.25) after each result

This produces realistic point totals (60–75 for champions rather than an impossible 100+) and a genuine multi-team title race.

---

## Design

The visual design is grounded in the **Roshn Saudi League's own brand identity**: deep broadcast navy (`#080B14`) with the league's multi-color spectrum ring used sparingly as a signature accent — not any club's colors. Fonts are Anton (display/headlines), IBM Plex Mono (numbers/scoreboard digits), IBM Plex Sans (body), and Cairo (Arabic text).

The "broadcast graphics" aesthetic — angular cut-corner panels on hero/champion/fixture cards, the spectrum gradient as a thin top bar accent, monospace digits — mirrors how match data looks on Saudi football broadcast graphics rather than a generic dashboard.

---

## Bugs Fixed Along the Way

### ML / Data
- **Feature leakage in rolling form** — rolling averages were computed without shifting, meaning each match's features included that match's own result. Fixed by shifting 1 row before rolling.
- **Column mismatch crash** — three separate places in the code built feature rows independently and regularly drifted out of sync as features were added. Fixed by consolidating to a single `build_feature_row()` function.
- **Unrealistic simulation (100+ pts)** — simulator was always taking `argmax` from `predict_proba`, making the strongest team win every single match. Fixed by sampling from the probability distribution and using Poisson for goals.
- **Al Qadsiah winning the simulation** — before adding squad value, AFC coeff, and coach win rate features, the model had no way to distinguish between a newly-promoted team and Al Hilal beyond their recent form. Fixed by adding the team-quality feature layer.
- **`FEATURE_COLS` stale import** — `app.py` imported `FEATURE_COLS` from `predict.py` but used it after the model was trained with a different (larger) feature set. Fixed by reading `model.feature_names_in_` directly after training.

### Scraper v1 → v2
Two regex bugs in the squad scraper produced 665 corrupted rows and unreliable `player_id` alignment across 87% of team-season groups in the first run:

1. **Header chrome ingested as first player** — the regex `(\d{1,3})\n` had no left boundary, so it matched `026` embedded inside `"World Cup 2026"` and swallowed the entire page header into the first player's name. Fixed by anchoring to `\n(\d{1,3})\n`.

2. **Missing-age players silently skipped** — some players (especially in older seasons) have no age listed on the site. The original `AGE\n(\d{1,2})\n` pattern required digits, so a player with no age caused the regex engine to skip that player entirely — which silently shifted every subsequent `player_id` assignment off by one (IDs were assigned positionally by zipping parsed matches against the DOM link list). Fixed by making the age group optional: `AGE\n(?:(\d{1,2})\n)?`.

After fixing the scraper, a name↔slug matching pass using `difflib.SequenceMatcher` was applied to recover correct `player_id` alignment from the first run's data. 90.8% of rows achieved a perfect 1.0 similarity score (exact match); rows below 0.92 had their `player_id` nulled out rather than kept with a wrong attribution.

### Age Correction
The SPL website always displays each player's **current real-life age** regardless of which historical season's squad page you're viewing — so a player born in 1992 shows as 33 whether you're looking at their 2015/16 or 2025/26 squad page. This was caught by tracking a known long-tenured player (Salman Al Faraj) across all 15 seasons and observing that his listed age was identical every year. Fixed by back-calculating: `age_at_season = age_scraped - (2026 - season_end_year)`.

---

## Installation

```bash
# Clone
git clone https://github.com/AbdulmajeedSalmeen/saudi-pro-league-analyzer.git
cd saudi-pro-league-analyzer

# Install dependencies
pip install -r requirements.txt

# Run
streamlit run app.py
```

### Requirements
```
streamlit
pandas
numpy
scikit-learn
plotly
selenium
webdriver-manager
arabic-reshaper
python-bidi
```

---

## File Structure

```
saudi-pro-league-analyzer/
├── data/
│   ├── spl_matches.csv             # 3,392 matches, 15 seasons (scraped from spl.com.sa)
│   ├── team_features.csv           # Squad value, AFC coeff, coach WR, player stats (18 teams)
│   ├── squad_history_clean.csv     # 5,879 player-season rows, all 18 teams × 15 seasons
│   └── squad_features_by_season.csv # Aggregated squad size, avg age, Saudi % per team-season
├── notebooks/
│   ├── 01_spl_matches_scraper.py   # Match data + team stats scraper (Selenium)
│   ├── 02_teams_features_scrape.py # Team-level feature scraper (squad value, player stats)
│   └── 03_squad_scrape.py          # Squad roster scraper (Selenium, fixed version)
├── src/
│   └── predict.py                  # ML pipeline — single source of truth for feature engineering
├── app.py                          # Streamlit app (8 tabs, bilingual EN/AR)
├── squad_analytics.py              # Squad DNA module (age identity, turnover, nationality)
├── requirements.txt
└── README.md
```

---

## What's Genuinely Novel Here

Most "football predictor" projects use a generic European league dataset from Kaggle and train a logistic regression on it. This project is different in a few ways:

**Saudi-specific, not a reskin.** Every data point was scraped from the official league website. The team-quality features (AFC Asian Champions League coefficients, Saudi nationality ratios, squad composition) are specific to the SPL's competitive context and roster rules — they wouldn't exist in a European football template.

**Season-aligned squad features.** The squad size and average age features in the training data use each team's actual historical squad for that season, not today's squad applied backwards. This sounds obvious but most projects that add team-level features just use current values and apply them to all historical matches.

**Honest about accuracy.** 51% on a 3-class problem where 33% is random baseline. The model is explicitly described as a "probabilistic signal rather than a crystal ball" — and the Beat the Model game exists specifically to give users a calibrated sense of how hard match prediction actually is.

**The scraping is documented, debugged, and reproducible.** The `notebooks/` folder includes the full scraping pipeline including the diagnostic recon scripts used to understand the site's structure before writing the final scrapers — the kind of incremental, evidence-based approach that's more representative of real data engineering work than a single "here's a clean script."

---

## Author

**Abdulmajeed Salmeen** — [@AbdulmajeedSalmeen](https://github.com/AbdulmajeedSalmeen)  
Built in Jeddah, Saudi Arabia.

---

*Data scraped from [spl.com.sa](https://www.spl.com.sa) for educational and portfolio purposes.*
