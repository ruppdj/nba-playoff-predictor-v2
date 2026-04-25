# NBA Playoff Bracket Prediction — Comprehensive Implementation Plan

> **Context:** This is the original plan proposed after the first user message and two rounds
> of clarifying questions (April 14, 2026). It preceded any code being written.

## 1. Project Directory Structure

```
nba-playoff-predictor/
├── environment.yml
├── Makefile
├── README.md
├── CONTRIBUTING.md
├── LICENSE                          # MIT
├── .gitignore
├── .pre-commit-config.yaml
├── pyproject.toml                   # project metadata + tool config (ruff, mypy)
│
├── conf/
│   ├── config.yaml                  # central config: seasons, paths, hyperparams
│   └── logging.yaml
│
├── data/
│   ├── raw/
│   │   ├── bball_ref/
│   │   │   ├── team_stats/          # per-season team totals + advanced
│   │   │   ├── player_stats/        # per-season player totals + advanced
│   │   │   └── playoff_series/      # historical series results
│   │   ├── nba_api/
│   │   │   ├── team_game_logs/      # game-by-game logs (reg + playoffs)
│   │   │   ├── player_game_logs/
│   │   │   └── injury_reports/      # PDF/JSON from NBA injury API
│   │   └── kaggle/
│   │       └── supplemental/        # ELO datasets, pre-built CSV dumps
│   ├── processed/
│   │   ├── team_season_features.parquet
│   │   ├── player_season_features.parquet
│   │   ├── series_dataset.parquet   # one row per historical playoff series
│   │   ├── injury_adjusted.parquet
│   │   └── era_normalized.parquet
│   └── predictions/
│       └── 2026/
│           ├── bracket_input.csv    # current season features
│           └── bracket_output.csv   # model predictions + probabilities
│
├── notebooks/
│   ├── 00_data_audit.ipynb
│   ├── 01_eda_team_stats.ipynb
│   ├── 02_eda_player_stats.ipynb
│   ├── 03_eda_injuries.ipynb
│   ├── 04_feature_engineering_validation.ipynb
│   ├── 05_era_normalization.ipynb
│   ├── 06_modeling_baseline.ipynb
│   ├── 07_modeling_advanced.ipynb
│   ├── 08_model_evaluation.ipynb
│   └── 09_bracket_prediction_2026.ipynb
│
├── src/
│   └── nba_predictor/
│       ├── __init__.py
│       ├── config.py                # loads conf/config.yaml, exposes typed settings
│       │
│       ├── data/
│       │   ├── __init__.py
│       │   ├── bball_ref_scraper.py
│       │   ├── nba_api_fetcher.py
│       │   ├── kaggle_loader.py
│       │   └── data_validator.py    # schema checks with pandera
│       │
│       ├── features/
│       │   ├── __init__.py
│       │   ├── team_features.py
│       │   ├── player_features.py
│       │   ├── matchup_features.py
│       │   ├── injury_features.py
│       │   ├── era_normalizer.py
│       │   └── feature_pipeline.py  # assembles all features into final DataFrame
│       │
│       ├── models/
│       │   ├── __init__.py
│       │   ├── baseline.py          # LogisticRegression wrappers
│       │   ├── gradient_boosting.py # XGBoost + LightGBM
│       │   ├── ensemble.py          # stacking meta-learner
│       │   ├── series_length.py     # multi-class / ordinal model
│       │   ├── monte_carlo.py       # game-level simulation
│       │   └── calibration.py       # Platt / isotonic calibration
│       │
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── cv_strategy.py       # TimeSeriesSplit by season
│       │   ├── metrics.py           # accuracy, log-loss, Brier, calibration curve
│       │   └── backtesting.py       # walk-forward bracket simulation
│       │
│       ├── tracking/
│       │   ├── __init__.py
│       │   └── mlflow_logger.py     # thin wrapper around mlflow API
│       │
│       └── predict/
│           ├── __init__.py
│           ├── bracket_simulator.py  # applies model round-by-round
│           └── output_formatter.py  # formats predictions to readable bracket
│
├── models/
│   ├── trained/                     # serialized .pkl / .ubj / .txt models
│   └── calibrated/
│
├── mlruns/                          # MLflow tracking directory (gitignored except .gitkeep)
│   └── .gitkeep
│
└── reports/
    ├── figures/
    └── final_bracket_2026.html      # rendered bracket visualization
```

---

## 2. Python Package List (environment.yml)

```yaml
name: nba-predictor
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.11
  - pandas=2.2
  - numpy=1.26
  - scikit-learn=1.4
  - xgboost=2.0
  - lightgbm=4.3
  - mlflow=2.12
  - jupyter
  - jupyterlab
  - matplotlib=3.8
  - seaborn=0.13
  - plotly=5.20           # interactive bracket visualization
  - requests=2.31
  - beautifulsoup4=4.12
  - lxml                  # HTML parser for bball-ref
  - pyarrow=15            # parquet support
  - pyyaml=6.0
  - tqdm
  - scipy=1.12
  - statsmodels=0.14      # calibration, statistical tests
  - optuna=3.6            # hyperparameter tuning
  - shap=0.45             # feature importance / explainability
  - pandera=0.18          # schema validation
  - ruff                  # linting
  - mypy                  # type checking
  - pre-commit
  - pip
  - pip:
    - nba_api==1.4.1
    - sports-reference==0.6.1   # sportsreference package
    - kaggle==1.6.14
    - mord==0.7                 # ordinal regression
    - netcal==1.3               # calibration metrics (ECE, MCE)
```

---

## 3. Data Fetching Strategy

### 3a. Basketball Reference — Specific Tables and Columns

Use direct HTML scraping via `requests` + `BeautifulSoup` with `sports-reference` as a fallback. Rate-limit to 1 request per 4–6 seconds (bball-ref blocks faster than that).

**Team Stats — URLs per season**
- `/leagues/NBA_{year}.html` — basic team totals
- `/leagues/NBA_{year}_advanced.html` — advanced team stats

Target columns from advanced team table:
```
Season, Team, W, L, Age, Pace, ORtg, DRtg, NRtg, eFG%, TOV%, ORB%, FT/FGA,
eFG%_opp, TOV%_opp, DRB%_opp, FT/FGA_opp, Arena, Attend/G
```

**Player Stats — URLs per season**
- `/leagues/NBA_{year}_per_game.html`
- `/leagues/NBA_{year}_advanced.html`

Target columns:
```
Player, Pos, Age, Tm, G, GS, MP,
# Per-game: PTS, AST, TRB, STL, BLK, TOV, FG%, 3P%, FT%, eFG%
# Advanced: PER, TS%, USG%, OWS, DWS, WS, WS/48, OBPM, DBPM, BPM, VORP
```

**Playoff Series Results — Primary Training Labels**
- `/playoffs/NBA_{year}.html` — parse the bracket HTML

Target columns:
```
Season, Round, Series_ID, Higher_Seed_Team, Lower_Seed_Team,
Higher_Seed_Wins, Lower_Seed_Wins, Series_Winner, Series_Length,
Home_Seed, Away_Seed
```

Fetch seasons 1984–2025 (1984 is when the modern 16-team bracket began; 1980–1983 usable with adjustments for 8-team era, flag with `pre_modern=True`).

### 3b. NBA Stats API (nba_api package)

Rate limiting: insert `time.sleep(0.6)` between calls. Use retry logic with exponential backoff (3 attempts). Some endpoints require headers spoofing a browser User-Agent.

```python
HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": "Mozilla/5.0 ...",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.nba.com/",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
}
```

**Endpoints to call:**

| Endpoint class | Key params | Columns of interest |
|---|---|---|
| `leaguegamelog.LeagueGameLog` | `season`, `season_type_all_star="Playoffs"` | GAME_ID, TEAM_ID, WL, PTS, FGM, FGA, FG3M, FG3A, FTM, FTA, OREB, DREB, AST, STL, BLK, TOV, PF, PLUS_MINUS |
| `teamgamelog.TeamGameLog` | per team/season | Same as above, per-game granularity |
| `playergamelog.PlayerGameLog` | `player_id`, `season` | MIN, PTS, REB, AST, STL, BLK, TOV, PLUS_MINUS, FG_PCT |
| `leaguedashteamstats.LeagueDashTeamStats` | `season`, `measure_type_detailed_defense` = "Advanced" | OFF_RATING, DEF_RATING, NET_RATING, PACE, PIE, TS_PCT |
| `leaguedashplayerstats.LeagueDashPlayerStats` | `season`, measure_type = "Advanced" | PIE, USG_PCT, TS_PCT, OFF_RATING, DEF_RATING |
| `commonteamroster.CommonTeamRoster` | `team_id`, `season` | PLAYER_ID, PLAYER, NUM, POSITION, HEIGHT, WEIGHT, BIRTH_DATE, EXP |
| `injuryreport.InjuryReport` (unofficial) | N/A — scrape `official.nba.com/nba-injury-report-*.pdf` | GAME_DATE, TEAM, PLAYER_NAME, STATUS (Out/Questionable/Probable) |

Note: `nba_api` does not have a clean historical injury endpoint. For 2018+, use the official NBA PDF injury reports. For earlier seasons, use `prosportstransactions.com` HTML scraping as a proxy.

### 3c. Kaggle / Supplemental Datasets

- `wyattowalsh/basketball` — comprehensive SQLite DB with historical box scores, players, teams (good for fast bulk load of pre-2020 data)
- `nathanlauga/nba-games` — game-level results with betting spreads
- `FiveThirtyEight RAPTOR ratings` — `projects.fivethirtyeight.com/nba-model/` (archived CSVs on GitHub) — use as a feature, not a label
- `ELO ratings` — fivethirtyeight GitHub `nba-elo/nbaallelo.csv`

---

## 4. Feature Engineering Plan

### 4a. Era Normalization Strategy

All rate stats must be normalized relative to league average for that season. This is the single most important preprocessing step for combining 1984–2025 data.

```
normalized_stat = (team_stat - league_avg_stat) / league_std_stat
```

For counting stats, use per-100-possessions (already provided by bball-ref advanced tables). For cross-era comparison of pace effects, also compute:

```
pace_adjusted_stat = stat * (league_avg_pace / team_pace)
```

Store raw, per-100, and z-scored versions. Use z-scored versions as model inputs. Flag `era` as a categorical feature (ranges: 1980–1994 "Showtime/Physical", 1995–2004 "Defensive", 2005–2014 "Transition", 2015–present "3-and-D") — include as a one-hot or ordinal feature to capture residual era effects the normalization doesn't capture.

### 4b. Team-Level Features (per series, regular season stats)

Compute for both the higher-seed team and lower-seed team, then compute the pairwise difference. Also include last 20-game and last 10-game "hot streak" variants.

```
# Offensive
ORtg_norm, eFG_pct, TS_pct, TOV_pct, ORB_pct, FT_rate, AST_pct
3PA_rate, 3P_pct, pace

# Defensive
DRtg_norm, opp_eFG_pct, opp_TOV_pct, DRB_pct, opp_FT_rate, DREB_pct

# Combined
NRtg_norm, SRS (simple rating system from bball-ref), MOV (margin of victory)

# Season record
Win_pct, Home_Win_pct, Away_Win_pct, Last_10_Win_pct, Streak

# Playoff-specific history (from prior seasons)
Playoff_experience_years  # how many of last 5 years this team was in playoffs
Prior_playoff_win_pct     # team's historical playoff W-L over last 3 seasons
Coach_playoff_experience  # seasons coach has coached in playoffs (from bball-ref coaches page)
```

### 4c. Player-Level Features (aggregated to team)

For each team in a series, aggregate player stats weighted by minutes played:

```
# For each player on roster: compute contribution weight
player_weight = player_MP_pct_of_team_total  # or projected playoff minutes

# Aggregate these player metrics, minutes-weighted:
team_WS48_weighted_avg
team_BPM_weighted_avg       # star power metric
team_VORP_sum               # team's total VORP (additive by design)
team_PER_weighted_avg
team_TS_pct_weighted_avg

# Roster depth features
Top3_BPM_sum                # top 3 players by BPM
Top3_VORP_sum
Top8_WS48_avg               # rotation depth (8-man rotation)
Star_player_BPM             # max individual BPM on roster (star quality)
Has_AllNBA_player           # binary: any All-NBA caliber player (BPM > 5.0)

# Positional balance (five-man lineup construction proxy)
Guard_VORP, Forward_VORP, Center_VORP
```

### 4d. Injury-Adjusted Availability Features

This is where most projects fall short. Build an `AvailabilityWeight` per player:

```
# For each player i on team T in series S:
AvailabilityWeight_i = P(player_i plays | injury_status, history)

# Status mapping:
Out         -> 0.0
Doubtful    -> 0.15
Questionable-> 0.50
Probable    -> 0.85
Available   -> 1.00

# Adjust for chronic injury history:
# Compute each player's GP/G_available ratio over last 3 seasons as base rate

# Injury-adjusted team VORP:
adj_VORP_sum = sum(VORP_i * AvailabilityWeight_i  for i in roster)

# Key player injury flag:
Star_injured = 1 if Star_player AvailabilityWeight < 0.6
Second_star_injured = 1 if second_best player AvailabilityWeight < 0.6
```

For 2026 specifically: scrape the NBA official injury report PDF released 2 days before each series and parse it with `pdfplumber` or `camelot`.

### 4e. Matchup Features (differences between teams)

```
# For each team-level and player-level feature F:
delta_F = higher_seed_F - lower_seed_F

# Specific matchup features:
NRtg_delta, BPM_delta, VORP_delta, adj_VORP_delta
eFG_pct_delta, DRtg_delta
Pace_delta                  # does faster team prefer tempo advantage?
Experience_delta            # playoff experience gap
SRS_delta                   # simple rating system difference

# Seeding and home court:
seed_diff                   # e.g., 1 vs 8 = 7, 2 vs 5 = 3
home_court_advantage        # always 1 for higher seed (in same conference)
conference                  # East / West one-hot

# Historical head-to-head (regular season that year):
H2H_win_pct                 # higher seed's W% vs lower seed in reg season
H2H_NRtg_avg               # avg net rating in H2H matchups
H2H_games_played            # how many times they met (0–4 typically)
```

### 4f. Series Length Features (for multi-class target)

These features matter specifically for predicting 4/5/6/7 games:

```
Competitive_balance_index = 1 - abs(win_prob_higher_seed - 0.5) * 2
# (closer to 0.5 win prob = more likely to go 7)

Team_variance              # game-to-game scoring variance (higher = more uncertainty)
Star_player_variance       # individual star's game-to-game scoring variance
Road_performance_gap       # home vs away record gap (affects likelihood of 4/5)
```

---

## 5. EDA Notebook Plan

**00_data_audit.ipynb** — Data inventory: count rows per season per source, check for missing seasons, identify schema mismatches between bball-ref and nba_api for the same stats, validate team name spellings (team name standardization is a known pain point — build `TEAM_NAME_MAP` here).

**01_eda_team_stats.ipynb** — Distribution of all team-level features over time. Visualize ORtg, DRtg, NRtg trends 1984–2025. Correlation heatmap across features. Identify multicollinearity (ORtg and TS% will be very correlated — decide which to drop or how to handle). Visualize how era normalization changes distributions. Plot champion team feature profiles vs. non-champion playoff teams.

**02_eda_player_stats.ipynb** — Distribution of VORP, BPM, WS/48 for playoff starters vs. non-playoff players. Visualize "star power required to win a championship" — plot champion team's top BPM player by year. Analyze top-3 VORP sum as a championship predictor. Identify which player metrics best separate series winners.

**03_eda_injuries.ipynb** — Missing data analysis: what % of historical series have usable injury data (expect < 50% pre-2015). Visualize injury impact: plot upset rates when a top-3 VORP player is injured. Build heuristic rules for pre-2015 injury proxies (G played / G available). Analyze 2026 current injury situation.

**04_feature_engineering_validation.ipynb** — Validate constructed features match domain knowledge. Check that VORP sum is higher for series winners. Plot win probability vs. NRtg delta. Validate era normalization: post-normalized distributions should be season-agnostic. Feature importance preview using simple correlation with `series_winner`.

**05_era_normalization.ipynb** — Deep dive on era normalization. Show raw vs. z-scored comparison for ORtg across decades. Visualize league average pace, ORtg, 3PA rate over time to motivate era bins. Test different normalization strategies (z-score vs. percentile rank vs. league-relative ratio) and compare their impact on a simple logistic regression baseline.

**06_modeling_baseline.ipynb** — Train logistic regression on series winner. Perform time-series cross-validation (walk-forward by season). Compute accuracy, log-loss, Brier score, calibration curve. This is the performance floor everything else must beat. Also train naive baselines: always pick higher seed (should be ~70% accurate historically), always pick better NRtg team.

**07_modeling_advanced.ipynb** — XGBoost and LightGBM tuning with Optuna. Plot learning curves. SHAP waterfall and summary plots for feature importance. Ensemble / stacking: use logistic regression as meta-learner on top of XGBoost + LightGBM + LogReg base predictions. Series length multi-class model (separate model, same features + competitive balance index). Compare all models on the same CV folds.

**08_model_evaluation.ipynb** — Comprehensive backtesting: simulate full brackets for 2000–2024 using walk-forward trained models. Track: round-by-round accuracy, bracket score (picking further rounds only if earlier rounds correct), log-loss per round, upset detection rate. Calibration analysis (reliability diagrams). Error analysis: what upsets did the model consistently miss? (likely: star player injuries, team momentum, coaching adjustments).

**09_bracket_prediction_2026.ipynb** — Apply trained model to 2026 playoff matchups. Show probability distributions for each series. Simulate full bracket 10,000 times with Monte Carlo to get champion probability per team. Output ranked predictions with confidence intervals. Visualize as a bracket diagram using Plotly or matplotlib patch drawing.

---

## 6. Modeling Plan

### 6a. Target Variables

```python
# Primary: binary series winner
y_winner = 1 if higher_seed_wins else 0
# (encode higher/lower seed consistently — not home/away)

# Secondary: series length (ordinal multi-class)
y_length = {4: 0, 5: 1, 6: 2, 7: 3}  # or keep as 4/5/6/7 integers
```

### 6b. Time-Series Cross-Validation

```python
from sklearn.model_selection import TimeSeriesSplit

# Custom split: each fold trains on seasons 1984..N, tests on season N+1
# Minimum training window: 10 seasons (start testing from ~1994)
# This gives ~30 test seasons of realistic out-of-sample evaluation

def playoff_season_cv_splits(df, min_train_seasons=10):
    seasons = sorted(df['season'].unique())
    for i in range(min_train_seasons, len(seasons)):
        train_seasons = seasons[:i]
        test_season = seasons[i]
        train_idx = df[df['season'].isin(train_seasons)].index
        test_idx = df[df['season'] == test_season].index
        yield train_idx, test_idx
```

Do NOT use standard k-fold — it leaks future data into the training set for temporal data.

### 6c. Model Architecture

**Stage 1 — Series Winner Probability**

```
Model 1: LogisticRegression (L2, C tuned)
  Features: NRtg_delta, BPM_delta, seed_diff, adj_VORP_delta, H2H_win_pct

Model 2: XGBoostClassifier
  Features: All engineered features (~40 total)
  Tuning: Optuna with 100 trials, pruning enabled
  Key params: max_depth 3–6, learning_rate 0.01–0.1, subsample 0.6–0.9,
              colsample_bytree 0.6–0.9, n_estimators 200–1000

Model 3: LGBMClassifier
  Same feature set, separate Optuna study
  Key params: num_leaves 15–63, min_child_samples 5–30

Model 4 (Meta): LogisticRegression stacking
  Features: [P_winner_LR, P_winner_XGB, P_winner_LGBM]
  Trained on out-of-fold predictions from Stage 1 models
```

**Stage 2 — Series Length**

```
Model: LGBMClassifier (multi-class, 4 classes: 4/5/6/7 games)
  OR: Ordinal regression (mord.LogisticIT) — respects ordinal structure

# For ordinal regression, the ordering 4 < 5 < 6 < 7 is natural
# Ordinal regression is theoretically better; compare empirically

Target: 4-class with labels {4, 5, 6, 7}
Evaluation: ordinal accuracy (within-1), exact accuracy, confusion matrix
```

**Stage 3 — Monte Carlo Game Simulation (Optional but Recommended)**

```python
def simulate_series(p_home_win, p_away_win, n_simulations=10000):
    """
    Simulate a 7-game series using per-game win probabilities.
    Returns distribution over series lengths.
    """
    # p_home_win derived from team feature differences + home court
    # Use logistic regression on game-level features for per-game prob
    # Series follows 2-2-1-1-1 home court format
    results = []
    for _ in range(n_simulations):
        wins_a, wins_b = 0, 0
        game_schedule = ['H','H','A','A','H','A','H']  # from higher seed POV
        for i, location in enumerate(game_schedule):
            p = p_home_win if location == 'H' else p_away_win
            if random.random() < p:
                wins_a += 1
            else:
                wins_b += 1
            if wins_a == 4 or wins_b == 4:
                results.append({'winner': 'A' if wins_a==4 else 'B',
                                'length': wins_a + wins_b})
                break
    return pd.DataFrame(results)
```

### 6d. Calibration

Uncalibrated XGBoost/LGBM probabilities are systematically overconfident. Apply:
- `CalibratedClassifierCV` with `method='isotonic'` (enough data) or `'sigmoid'` (Platt)
- Evaluate calibration with `netcal` library: ECE (Expected Calibration Error), reliability diagram
- Target ECE < 0.05

### 6e. Evaluation Metrics

```python
from sklearn.metrics import (
    accuracy_score, log_loss, brier_score_loss
)

metrics = {
    'accuracy': accuracy_score(y_true, y_pred),
    'log_loss': log_loss(y_true, y_prob),
    'brier_score': brier_score_loss(y_true, y_prob),
    # Calibration
    'ece': expected_calibration_error(y_true, y_prob, n_bins=10),
    # Bracket-level
    'bracket_score': simulate_bracket_scoring(y_true_bracket, y_pred_bracket),
    # Upset detection
    'upset_recall': recall_score(upsets_true, upsets_pred),
}
```

Historical benchmarks to target (from academic literature):
- Naive "always higher seed": ~71% accuracy, log-loss ~0.60
- Good model: ~76–78% accuracy, log-loss ~0.52, Brier ~0.19

---

## 7. MLflow Integration

### 7a. Experiment Structure

```
Experiments (top-level groupings in MLflow UI):
  - "series_winner_baseline"
  - "series_winner_xgboost"
  - "series_winner_lgbm"
  - "series_winner_ensemble"
  - "series_length_lgbm"
  - "series_length_ordinal"
  - "bracket_simulation_2026"
```

### 7b. What to Log Per Run

```python
# src/nba_predictor/tracking/mlflow_logger.py

import mlflow

def log_training_run(model, params, cv_metrics, feature_names,
                     X_train, run_name, artifact_dir):
    with mlflow.start_run(run_name=run_name):
        # Parameters
        mlflow.log_params(params)
        mlflow.log_param("n_features", len(feature_names))
        mlflow.log_param("train_seasons", params.get("train_seasons"))
        mlflow.log_param("era_normalization", params.get("era_norm_strategy"))

        # CV Metrics (mean and std over folds)
        for metric_name, values in cv_metrics.items():
            mlflow.log_metric(f"{metric_name}_mean", np.mean(values))
            mlflow.log_metric(f"{metric_name}_std", np.std(values))
            # Log per-fold for trend analysis
            for fold_i, v in enumerate(values):
                mlflow.log_metric(f"{metric_name}_fold_{fold_i}", v, step=fold_i)

        # Artifacts
        mlflow.log_dict({"features": feature_names}, "feature_names.json")
        mlflow.sklearn.log_model(model, "model")      # or mlflow.xgboost / mlflow.lightgbm
        mlflow.log_artifact(f"{artifact_dir}/shap_summary.png")
        mlflow.log_artifact(f"{artifact_dir}/calibration_curve.png")
        mlflow.log_artifact(f"{artifact_dir}/confusion_matrix.png")

        # Tags
        mlflow.set_tag("model_type", model.__class__.__name__)
        mlflow.set_tag("target", "series_winner")
        mlflow.set_tag("data_range", "1984-2025")
```

### 7c. Model Registry

Register the best-performing model per target:
```python
mlflow.register_model(
    f"runs:/{run_id}/model",
    "series_winner_champion"
)
# Transition to Production stage after manual review
```

---

## 8. Pipeline Automation (Makefile)

```makefile
# Makefile

.PHONY: all env fetch process eda train evaluate predict clean

PYTHON = conda run -n nba-predictor python
JUPYTER = conda run -n nba-predictor jupyter nbconvert --to notebook --execute

all: fetch process train evaluate predict

env:
	conda env create -f environment.yml
	conda run -n nba-predictor pre-commit install

## Data pipeline
fetch:
	$(PYTHON) -m nba_predictor.data.bball_ref_scraper \
	    --seasons 1984-2025 \
	    --output data/raw/bball_ref/
	$(PYTHON) -m nba_predictor.data.nba_api_fetcher \
	    --seasons 1996-2025 \
	    --output data/raw/nba_api/
	$(PYTHON) -m nba_predictor.data.kaggle_loader \
	    --output data/raw/kaggle/

process:
	$(PYTHON) -m nba_predictor.features.feature_pipeline \
	    --raw-dir data/raw/ \
	    --output-dir data/processed/

validate:
	$(PYTHON) -m nba_predictor.data.data_validator \
	    --processed-dir data/processed/

eda:
	$(JUPYTER) notebooks/00_data_audit.ipynb
	$(JUPYTER) notebooks/01_eda_team_stats.ipynb
	$(JUPYTER) notebooks/02_eda_player_stats.ipynb
	$(JUPYTER) notebooks/03_eda_injuries.ipynb
	$(JUPYTER) notebooks/04_feature_engineering_validation.ipynb
	$(JUPYTER) notebooks/05_era_normalization.ipynb

train:
	$(PYTHON) -m nba_predictor.models.baseline \
	    --data data/processed/series_dataset.parquet \
	    --mlflow-experiment series_winner_baseline
	$(PYTHON) -m nba_predictor.models.gradient_boosting \
	    --data data/processed/series_dataset.parquet \
	    --model xgboost \
	    --mlflow-experiment series_winner_xgboost
	$(PYTHON) -m nba_predictor.models.gradient_boosting \
	    --data data/processed/series_dataset.parquet \
	    --model lightgbm \
	    --mlflow-experiment series_winner_lgbm
	$(PYTHON) -m nba_predictor.models.ensemble \
	    --data data/processed/series_dataset.parquet \
	    --mlflow-experiment series_winner_ensemble
	$(PYTHON) -m nba_predictor.models.series_length \
	    --data data/processed/series_dataset.parquet \
	    --mlflow-experiment series_length_lgbm

evaluate:
	$(PYTHON) -m nba_predictor.evaluation.backtesting \
	    --data data/processed/series_dataset.parquet \
	    --model-name series_winner_champion \
	    --output reports/
	$(JUPYTER) notebooks/08_model_evaluation.ipynb

predict:
	$(PYTHON) -m nba_predictor.predict.bracket_simulator \
	    --input data/predictions/2026/bracket_input.csv \
	    --model-name series_winner_champion \
	    --simulations 10000 \
	    --output data/predictions/2026/bracket_output.csv
	$(JUPYTER) notebooks/09_bracket_prediction_2026.ipynb

mlflow-ui:
	conda run -n nba-predictor mlflow ui --backend-store-uri mlruns/ --port 5000

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	rm -rf data/processed/*.parquet
```

---

## 9. GitHub Project Structure

### README.md outline

```markdown
# NBA Playoff Bracket Predictor

Predicts NBA playoff series winners and series lengths using historical data
(1984–2025) from Basketball Reference and the NBA Stats API.
Tracks experiments with MLflow. Predicts the 2026 bracket.

## Results
[Table: model accuracy / log-loss vs. baselines]
[2026 Bracket Prediction image]

## Quick Start
make env && make fetch && make process && make train && make predict

## Project Structure
[tree of key directories]

## Data Sources
## Feature Engineering
## Model Architecture
## Reproducing Results
## 2026 Predictions
## License
```

### .gitignore

Critical entries:
```
# Data (too large, reproducible via make fetch)
data/raw/
data/processed/

# Keep predictions (small, meaningful output)
!data/predictions/

# MLflow runs (large binary artifacts)
mlruns/
!mlruns/.gitkeep

# Trained models (reproducible via make train)
models/trained/
models/calibrated/

# Jupyter checkpoints
.ipynb_checkpoints/
**/.ipynb_checkpoints/

# Conda
.conda/
*.egg-info/

# Python
__pycache__/
*.pyc
.mypy_cache/
.ruff_cache/

# Secrets
.env
*.key
```

### What to commit to git

- All source code in `src/`
- All notebooks (with outputs cleared before committing — enforce via pre-commit hook using `nbstripout`)
- `environment.yml`, `Makefile`, `conf/config.yaml`
- `data/predictions/2026/bracket_output.csv` — the final output
- `reports/figures/` — key visualizations
- `mlruns/.gitkeep` — placeholder only, not actual run data

---

## 10. Applying to the 2026 Bracket

### 10a. Current Season Feature Construction

Run the feature pipeline with `season=2026` but using only regular season data up to the playoff cutoff. Pull:
- Final regular season standings (seeds 1–8 per conference)
- 2025–26 regular season team advanced stats (the full season)
- 2025–26 player stats for all playoff-bound rosters
- Current injury report from `official.nba.com` (2 days before each series)

### 10b. Prediction Loop

```python
# src/nba_predictor/predict/bracket_simulator.py

def simulate_full_bracket(bracket_input, winner_model, length_model,
                           n_simulations=10000):
    """
    bracket_input: dict of {round: [(team_a, team_b, seed_a, seed_b), ...]}
    Returns: champion probabilities + series predictions
    """
    rounds = ['first_round', 'conf_semis', 'conf_finals', 'nba_finals']
    results = {team: 0 for team in all_teams}

    for sim in range(n_simulations):
        current_bracket = bracket_input.copy()

        for round_name in rounds:
            next_round_teams = []
            for matchup in current_bracket[round_name]:
                features = build_matchup_features(matchup, season=2026)
                p_higher_seed_wins = winner_model.predict_proba(features)[0][1]

                # Sample stochastically
                higher_seed_wins = random.random() < p_higher_seed_wins
                winner = matchup.higher_seed if higher_seed_wins else matchup.lower_seed
                next_round_teams.append(winner)

            current_bracket[round_name + '_winner'] = next_round_teams

        champion = current_bracket['nba_finals_winner'][0]
        results[champion] += 1

    return {team: count/n_simulations for team, count in results.items()}
```

### 10c. Output Format

For each series:
```
Series: OKC (1) vs. MEM (8)
  P(OKC wins) = 0.87   P(MEM wins) = 0.13
  Expected length: 5.1 games
  P(4 games) = 0.18,  P(5) = 0.34,  P(6) = 0.28,  P(7) = 0.20

Champion probabilities (from 10,000 simulations):
  OKC Thunder:   34.2%
  BOS Celtics:   18.7%
  ...
```

---

## 11. Key Gotchas and Risk Mitigations

### Rate Limiting / Scraping

- Basketball Reference: enforce `time.sleep(4)` minimum. Implement a `RateLimiter` class with a token bucket. If you hit 429s, back off exponentially up to 5 minutes. Cache all raw HTML responses to disk before parsing — you only want to scrape once. Use `requests_cache` with a SQLite backend for this.
- NBA Stats API: 0.6 second minimum between calls. The API returns 400/timeout errors for large date ranges — chunk requests by 30-day windows for game logs.
- Do all scraping in a single overnight run before any processing. Never re-scrape during model training.

### Team Name Standardization

This is the single largest data cleaning headache. Team names in bball-ref HTML, nba_api responses, Kaggle CSVs, and injury reports are all different ("OKC", "Oklahoma City Thunder", "Oklahoma City", "Thunder"). Build `TEAM_NAME_MAP` in `conf/config.yaml` as a canonical lookup, and apply it as the first step in every data loader. Use Basketball Reference's team abbreviations as the canonical form (3-letter: BOS, LAL, GSW, etc.).

### Missing Data Across Eras

- Injury data: essentially unavailable before 2010 in structured form. For 1984–2009, use `games played / 82` as an availability proxy. Flag with `has_injury_data = False` and impute using that proxy.
- Advanced stats: bball-ref has team advanced stats back to 1973, but player-level BPM/VORP only back to 1973 (BPM retroactively computed). `nba_api` has no pre-1996 game-level data. Use bball-ref for the full historical range.
- `nba_api` only has data from 1996-97 season onward. For 1984–1995, rely entirely on bball-ref scraped data.

### Era Normalization Edge Cases

- League-average stats shift dramatically in 2015+ due to the 3-point revolution. A team with 0.36 3P% in 2005 was excellent; in 2025 it is mediocre. Z-scoring handles this if you recompute per season, but verify your normalization is applied per-season (common bug: accidentally using the full dataset mean/std).
- Expansion years (1988, 1995, 2004) temporarily dilute league average. Consider weighting by minutes played rather than team count when computing the league average.
- The 2011–12 lockout season was 66 games; the 2019–20 bubble season was unusual. Create a `season_flag` column for aberrant seasons and include it as a feature or use weighted samples.

### Data Leakage

- Never include any stats from the playoff series itself as features (obvious, but easy to accidentally include post-hoc compiled datasets from Kaggle)
- When computing "playoff performance adjustments" from prior seasons, use only seasons strictly before the current series
- For the 2026 prediction: use only regular season stats through the end of the regular season, not any playoff data

### Reproducibility

- Set `random_state=42` in all sklearn, xgboost, lightgbm, and optuna objects
- Pin all package versions in `environment.yml` to exact versions
- Log the git commit hash as an MLflow tag on every run:
  ```python
  import subprocess
  git_hash = subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip()
  mlflow.set_tag('git_commit', git_hash)
  ```
- Store `data/processed/` file checksums (MD5) in a `data/processed/checksums.txt` file that is committed to git, so collaborators can verify they reproduced the same processed data

### Series Length Model Challenges

The 4/5/6/7 class distribution is highly imbalanced (7-game series are most common; 4-game sweeps are rarest). Use `class_weight='balanced'` in LightGBM or oversample sweeps. Also note: series length prediction is inherently noisy (~75% variance is random game-to-game variation). Set realistic expectations — outperforming a "predict 6 games always" baseline is the achievable goal.

---

## Implementation Sequencing (Recommended Order)

**Week 1**: Set up repo, `environment.yml`, `conf/config.yaml`, write `bball_ref_scraper.py`, run overnight scrape for all seasons. Build team name standardization map.

**Week 2**: Write `nba_api_fetcher.py`, fetch 1996–2025 game logs. Build `data_validator.py`. Run `00_data_audit.ipynb` and `01_eda_team_stats.ipynb`.

**Week 3**: Build `era_normalizer.py` and `team_features.py`. Run `05_era_normalization.ipynb`. Build `series_dataset.parquet` (one row per series, all team-level features). This is the core training data.

**Week 4**: Add `player_features.py` and `injury_features.py`. Run `02_eda_player_stats.ipynb` and `03_eda_injuries.ipynb`. Augment `series_dataset.parquet` with player-level aggregates.

**Week 5**: Build `matchup_features.py` and finalize `feature_pipeline.py`. Run `04_feature_engineering_validation.ipynb`. Train baseline models, validate CV setup.

**Week 6**: Train XGBoost + LightGBM, run Optuna studies. Build ensemble. Set up MLflow properly. Run `07_modeling_advanced.ipynb` and `08_model_evaluation.ipynb`.

**Week 7**: Build `bracket_simulator.py`, run 2026 prediction. Polish `09_bracket_prediction_2026.ipynb`. Write README. Final `make all` end-to-end test.

---

## Critical Files for Implementation

- `src/nba_predictor/features/feature_pipeline.py` — assembles all features into the final `series_dataset.parquet`; the central integration point where all data sources and feature modules converge
- `src/nba_predictor/data/bball_ref_scraper.py` — the primary data acquisition module; everything downstream depends on it working correctly with proper rate limiting and caching
- `src/nba_predictor/evaluation/cv_strategy.py` — the walk-forward cross-validation logic; getting this wrong invalidates all model comparisons
- `src/nba_predictor/predict/bracket_simulator.py` — the final product; applies trained models round-by-round with Monte Carlo simulation for the 2026 bracket
- `conf/config.yaml` — the single source of truth for all seasons, paths, feature lists, and hyperparameter search spaces; touches every module
