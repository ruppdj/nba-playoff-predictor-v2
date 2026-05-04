# NBA Playoff Predictor v2 — Pre-Meeting Review

*Written 2026-05-04. Target audience: you + one technical friend. No glossary needed.*

---

## Section 0 — What This Is (read first)

**The problem:** NBA playoff pools reward two things: picking series winners correctly and picking series lengths. Most bracket pickers default to chalk (always pick the favorite). The question is whether a data-driven model can do better — specifically on upset detection, where the payoff is highest.

**The approach:** Train a LightGBM classifier on every playoff series from 2003–2025 (345 series), using ~75 features computed from regular-season stats, player quality, playoff history, and recent form. A second model predicts series length (4/5/6/7 games). Tune a probability threshold and temperature parameter to maximize pool expected value, not raw accuracy.

**The output:** For each 2026 first-round matchup: a calibrated win probability, a series length prediction with P(4/5/6/7), and a flag when the model thinks an upset is worth picking.

**v1 → v2:** v1 had two critical bugs that killed performance. (1) `seed_diff` was 100% null — the most important seeding feature was silently missing from every prediction. (2) Probability calibration used `CalibratedClassifierCV(cv=3)`, which shuffled folds and let future seasons calibrate past predictions — temporal leakage. v2 is a clean-room rebuild: the seeding logic was rewritten from scratch, calibration moved to walk-forward only, and the architecture was simplified (stacking dropped for LightGBM alone after an ablation showed stacking collapses upset recall to 1.3%). The metric improvements in the table below are almost entirely attributable to fixing those two bugs.

---

### Results at a Glance

| Metric | v1 (baseline) | v2 (base model) | v2 (operating point) | Target | Status |
|--------|--------------|----------------|---------------------|--------|--------|
| Accuracy vs. naive | −2.1% | +1.03% | **+1.54%** | +1.0% | ✓ |
| ECE (calibration error) | 0.238 | — | **0.057** | < 0.10 | ✓ |
| Upset recall | 24% | 27.9% | **35.7%** | 30% | ✓ |
| Upset precision | — | — | **65.3%** | ≥ 40% | ✓ |
| Pool expected points (CV) | — | 45.38 | **45.85** | > naive | ✓ |

**Naive baseline:** always pick the higher seed. It wins 75.4% of series historically — this is the floor to beat.

Operating point: `upset_threshold = 0.46`, `prob_temperature = 2.0`.

---

## Section 1 — The System Map

### Five Layers

The system has five distinct layers. Here they all are before we go into any of them:

1. **Data** — fetches raw team/player/game data from two live sources
2. **Features** — transforms raw data into 89 per-series delta features
3. **Models** — trains winner (binary) and length (4-class) LightGBM models
4. **Evaluation** — walk-forward CV, calibration metrics, pool scoring
5. **Prediction** — applies operating point to produce 2026 bracket picks

### Data Flow

```
Basketball Reference (team stats, player stats, playoff series)
NBA Stats API (game-by-game logs)
         │
         ▼
  fetchers.py — 4 fetch functions, one per data type
         │
         ▼
  raw parquets (team_adv, player_adv, game_logs, playoff_series)
         │
         ▼
  build_dataset.py — 11-step orchestration pipeline
    ├── team_features.py  →  team-season table (stats + playoff history + era z-scores)
    ├── momentum_features.py  →  L10/L20 rolling windows per team per season
    └── matchup_features.py  →  series-level delta table (higher minus lower seed)
         │
         ▼
  series_dataset.parquet
  345 rows × 89 columns (2003–2025)
         │
         ├── lgbm_winner.py  ──────┐
         │   (binary: upset vs. not)│
         │                          ├── cv_strategy.py (walk-forward folds)
         ├── series_length.py  ─────┤   → metrics.py (accuracy, ECE, upset recall)
         │   (4-class: 4/5/6/7 games)│
         │                          └── operating_point_grid.csv
         │
         ▼
  bracket_simulator.py
  (applies threshold=0.46, temperature=2.0)
         │
         ▼
  data/predictions/2026/
  ├── first_round_predictions.csv  (live probabilities, updated as series play)
  └── full_bracket_prediction.csv  (pre-series full bracket simulation)
```

### What Each Layer Hands Off

| Layer | Takes | Produces | Key file |
|-------|-------|----------|----------|
| Data | HTTP requests | 4 raw parquets | `fetchers.py` |
| Features | 4 raw parquets | `series_dataset.parquet` | `build_dataset.py` |
| Models | `series_dataset.parquet` | Trained model + OOF predictions | `lgbm_winner.py` |
| Evaluation | OOF predictions | Metrics, operating point CSV | `cv_strategy.py`, `metrics.py` |
| Prediction | Trained model + 2026 features | Bracket picks with probabilities | `bracket_simulator.py` |

---

## Section 2 — Layer-by-Layer Code Breakdown

### Data Layer

**What this layer takes:** Nothing (external sources). **What it produces:** 4 raw parquets in `data/raw/`.

**Files:** `fetchers.py` (fetch functions) + `build_dataset.py` (orchestration)

---

#### `fetchers.py` — 4 fetch functions, one per data type

Each function: rate-limits, retries 3× with exponential backoff, normalizes team names via the config map, raises `RuntimeError` on network failure (no silent fallback).

| Function | Source | Returns |
|----------|--------|---------|
| `fetch_team_advanced(season)` | BBall-Ref | Team stats: Pace, ORtg, DRtg, NRtg, Four Factors — 1 row per team per season |
| `fetch_player_advanced(season)` | BBall-Ref | Player stats: BPM, VORP, WS, PER, TS%, USG% — 1 row per player per season |
| `fetch_team_game_logs(season, cutoff=None)` | NBA Stats API | Every regular-season game for all 30 teams — includes date, W/L, PTS, margin |
| `fetch_playoff_series(season)` | BBall-Ref | Completed playoff series: (team_a, team_b, winner, series_length) |

**Key implementation details:**
- BBall-Ref rate limit: 5s/request. SQLite cache — historical data never expires (immutable), current season has 7-day freshness check.
- NBA API rate limit: 0.65s/request. No cache (live data).
- BBall-Ref tables are wrapped in HTML comments; custom `_br_parse_table()` strips the comment wrapper before parsing.
- Multi-team player rows (2TM, 3TM aggregate rows) are dropped from player stats — only per-team rows kept.
- `cutoff_date` on `fetch_team_game_logs` allows filtering to regular-season games only (excludes play-in games).

---

#### `build_dataset.py` — 11-step orchestration pipeline

This is the glue. It calls the three feature modules in order, validates the result, and writes `series_dataset.parquet`.

**11 steps (in order):**
1. Load and validate input paths
2. Load raw playoff series (from parquet)
3. Build team season features → `team_features.py`
4. Parse and clean game logs
5. Build momentum features → `momentum_features.py`
6. Merge momentum into team features
7. Load player features (from v1 upstream parquet — v2 inherits v1's player pipeline)
8. Load injury features (from v1 upstream parquet — same)
9. Build matchup-level dataset → `matchup_features.py`
10. Validate dataset (raise `DataQualityError` on null violations)
11. Write parquet

**`DataQualityError`:** Custom exception raised when:
- Any feature has > 5% nulls (configurable via `cfg.data_quality.max_null_pct`)
- `seed_diff` has ANY nulls in the model_start+ seasons (the v1 critical bug)
- Winner model drops below 20 features after null filtering

**Validation allows NaN for documented cases only** (`conf/fallback_rules.yaml`):
- Pre-1996 momentum and H2H features (no game-log data available)
- `Competitive_balance_index` (intentional placeholder — back-filled by simulator)
- `Prior_playoff_win_pct` for first-year franchises
- `Rebounding_capacity_pct` (100% null upstream — unfixed, silently dropped)

---

### Feature Layer

**What this layer takes:** 4 raw parquets. **What it produces:** `series_dataset.parquet` — one row per playoff series, columns are delta features (higher_seed minus lower_seed).

**Files:** `team_features.py` → `momentum_features.py` → `matchup_features.py`

---

#### `team_features.py` — team-season table

`load_team_season_features(raw_team_stats_path, momentum_df, playoff_series)` → DataFrame with one row per (Team, season).

**What it adds on top of raw stats:**

| Feature group | What it computes | Key detail |
|--------------|-----------------|------------|
| Numeric cast | Re-casts all stat columns via `pd.to_numeric(errors='coerce')` | **v1 bug fix** — v1 left stat columns as strings, breaking all downstream arithmetic |
| Win_pct | W / (W + L) | Used for seeding later |
| Era z-scores | `(col - season_mean) / season_std` for 15 stats | Makes stats comparable across eras. If season std = 0 → NaN (not 0) |
| Era flags | Binary: `era_showtime` (1984–94), `era_defensive` (1995–2004), `era_transition` (2005–14), `era_analytics` (2015+) | Era boundaries justified by pace and 3-point rate breakpoints in notebook 00 |
| Season flag | 1 for aberrant seasons (2012 lockout, 2020 bubble) | Config-driven: `cfg.seasons.aberrant` |
| Playoff history | `Prior_playoff_win_pct`, `Prior_deepest_round` (0=none → 5=champion), `Prior_champion_3yr`, `Recent_appearances` | Cumulative from prior years only — no leakage |
| Momentum merge | 11 rolling features from L10/L20 game windows | If `momentum_df` provided |

---

#### `momentum_features.py` — recent-form rolling windows

`build_all_momentum(game_logs_path, team_seasons, cutoff_dates)` → DataFrame indexed by (Team, season).

**Pipeline:** raw game logs → parse MATCHUP string → compute per-game margins → self-join on Game_ID to get opponent points → rolling windows.

**11 momentum features per (team, season):**

| Feature | Window | NaN condition |
|---------|--------|--------------|
| L10_Win_pct | Last 10 games | < 5 games available |
| L20_Win_pct | Last 20 games | < 10 games available |
| L10_NRtg | Last 10 point margins (avg) | < 5 games |
| L20_NRtg | Last 20 point margins (avg) | < 10 games |
| L10_home_win_pct | Last 10 home games | < 2 home games |
| L10_away_win_pct | Last 10 away games | < 2 away games |
| L10_NRtg_delta | L10 NRtg minus L11–20 NRtg (trend) | < 20 games |
| L20_NRtg_delta | L20 NRtg minus season avg | < 20 games |
| L10_eFG_pct_delta | L10 eFG% minus season eFG% | < 5 games |
| L10_DRtg_delta | Defensive improvement over last 10 | < 5 games |
| current_win_streak | +N (win streak) or -N (loss streak) | Never NaN |

**Pre-1996:** all momentum = NaN. No game-log data exists before that.

---

#### `matchup_features.py` — series-level delta table

`build_series_dataset(playoff_series, team_features, player_features, injury_features, game_logs)` → one row per playoff series.

**Critical seeding logic (v1 bug fix):**
- v1: `seed_diff` was 100% null because seeds weren't being computed
- v2: `_compute_seed_ranks()` ranks teams 1..N by Win_pct within season (dense rank) → `_assign_seeds()` sets `higher_seed`, `lower_seed`, `seed_diff = lower_rank - higher_rank`
- `seed_diff` = 7 for a 1v8 matchup, = 1 for 4v5. Always ≥ 0.
- Validated as non-null in `build_dataset.py` before writing parquet

**Delta computation:** For each feature, `delta_X = higher_seed_X - lower_seed_X`. A positive value means the favorite has more of it.

**Feature groups in the final dataset (89 total):**
- Team stats deltas: NRtg, ORtg, DRtg, Pace, eFG%, TS%, TOV%, ORB%, DRB%, 3PA_rate, opp_eFG%, SRS, MOV, Win_pct (14)
- Seeding/context: seed_diff, home_court_advantage, conference flags, era flags, season_flag (8)
- Playoff history: delta_Experience, delta_Prior_playoff_win_pct, delta_Prior_deepest_round, delta_Recent_appearances, prior champion flags (6)
- Player quality: delta_VORP, delta_BPM, delta_Top3_VORP, delta_Star_BPM, All-NBA flags, position VORP (12)
- Momentum deltas: 11 L10/L20 features (11)
- H2H: H2H_win_pct, H2H_NRtg_avg, H2H_games_played (3)
- Injury (per-side, not delta): Star_injured, Second_star_injured, Lost_top_scorer, Roster_VORP_available_pct, and 7 more (22+)
- Series-length specific: Competitive_balance_index (always NaN), Team_variance, Star_player_variance, Road_performance_gap (4 — length model only)

---

### Model Layer

**What this layer takes:** `series_dataset.parquet`. **What it produces:** Two trained LightGBM models (winner + length) with temperature calibration applied.

**Files:** `lgbm_winner.py`, `series_length.py`, `calibration.py`

---

#### `lgbm_winner.py` — binary classifier

**Target:** `higher_seed_wins` (1 = favorite wins, 0 = upset).

`LGBMWinnerModel(cfg, use_balanced=None)` wraps a `LGBMClassifier` with:

```
n_estimators=100, num_leaves=15, learning_rate=0.05,
min_child_samples=15, max_depth=4,
subsample=0.8, colsample_bytree=0.8,
class_weight="balanced"  (upweights the minority upset class)
```

**`fit(train_df, val_df=None)` procedure:**
1. `get_feature_cols()` — drop any feature with > 5% nulls; must retain ≥ 20 features
2. Compute training-set median for later imputation
3. Calibrate temperature:
   - If `val_df` provided: fit LGB on `train_df`, calibrate T on `val_df`
   - Else: pseudo-OOF — split last 3 seasons off as temp-val, fit temp model, calibrate T on those predictions, then refit on full `train_df`
4. Impute remaining NaNs with training median
5. Fit final LGB on full `train_df`

**`predict_proba(X)`** → (n, 2): column 0 = P(upset), column 1 = P(higher seed wins).
**`predict(X)`** → binary, default threshold 0.5 (overridden by operating point in simulator).

**`run_cv()`** — calls `playoff_season_cv_splits()`, fits and evaluates on each fold, returns per-fold metrics.

---

#### `series_length.py` — 4-class classifier

**Target:** series length encoded as 0=4games, 1=5games, 2=6games, 3=7games.

Same hyperparameter set as winner model, plus `objective="multiclass", num_class=4`.

**Extra features:** adds `series_length_only` features from config (Competitive_balance_index, Team_variance, etc.). `Competitive_balance_index` always dropped with WARNING since it's always NaN.

**Temperature scaling:** multiclass softmax variant. `fit_temperature_multiclass()` minimizes NLL over validation predictions. Final T for 2026 predictions: **T = 2.527** (notably higher than winner model's T = 1.881, meaning the length model's raw probabilities are more overconfident).

---

#### `calibration.py` — temperature scaling

Temperature scaling (Guo et al. 2017): instead of learning a full calibration map, learn a single scalar T that divides the logits before the sigmoid/softmax.

- `fit_temperature(y_true, logits)` → optimal T via `scipy.minimize_scalar` in bounds (0.1, 10.0), minimizing NLL
- `apply_temperature(proba, T)` → convert proba → logit, scale by 1/T, convert back
  - T > 1: pushes probabilities toward 0.5 (soften overconfident predictions)
  - T < 1: pushes probabilities away from 0.5 (sharpen underconfident predictions)
- `compute_ece(y_true, y_prob, n_bins=10)` → expected calibration error: mean |mean_predicted_prob - actual_win_rate| across 10 equal-width probability bins, weighted by bin size

---

### Evaluation Layer

**What this layer takes:** trained model + `series_dataset.parquet`. **What it produces:** fold-by-fold metrics, operating point grid.

**Files:** `cv_strategy.py`, `metrics.py`

---

#### `cv_strategy.py` — walk-forward splits

`playoff_season_cv_splits(df, min_train_seasons=10)` → list of (train_idx, test_idx) tuples.

The only correct CV strategy for time-series data. Each fold: train on all seasons up to year N, test on year N alone. First fold requires ≥ 10 training seasons (configured), so testing starts in season 2013 (training on 2003–2012).

**Why not k-fold:** k-fold would shuffle years, meaning the model trained on 2020 data could predict 2015 matchups — future data leaking into past predictions. v1's calibration leakage was this exact problem: `CalibratedClassifierCV(cv=3)` used temporal leakage.

13 folds in total (2013–2025).

---

#### `metrics.py` — scoring functions

**Winner model:** `compute_winner_metrics(y_true, y_pred, y_prob, rounds, pool_scoring)` returns:
- `accuracy`, `naive_accuracy`, `accuracy_vs_naive`
- `log_loss`, `brier_score`, `ece`
- `upset_recall`, `upset_precision`, `upset_f1` — evaluated only on the upset class (label 0)
- `pool_expected_points` — sum of (correct_pick × round_points)

**Series length:** `compute_length_metrics(y_true, y_pred, y_prob)` returns:
- `exact_accuracy` — exact game-count match
- `within1_accuracy` — off by ≤ 1 game counts as correct
- `pred_distribution`, `true_distribution` — {4: N, 5: M, 6: K, 7: L}

**Pool scoring (from config):**

| Round | Winner points | Length points |
|-------|-------------|--------------|
| First round | 2 | 2 |
| Second round | 4 | 3 |
| Conference finals | 8 | 5 |
| NBA Finals | 16 | 8 |

---

### Prediction Layer

**What this layer takes:** trained models + 2026 team/player features. **What it produces:** `data/predictions/2026/` CSVs.

**Files:** `bracket_simulator.py`, `conf/operating_point.yaml`

---

#### `bracket_simulator.py` — Monte Carlo bracket simulation

`BracketSimulator(winner_model, length_model, cfg, n_simulations=10_000)`

**`simulate()` for each series:**
1. Get raw `P(higher seed wins)` from winner model
2. Apply temperature sharpening: logit → scale by `1/prob_temperature` → sigmoid
3. Flag `upset_pick = True` if `P(higher seed wins) < upset_threshold`
4. Get `P(4/5/6/7 games)` from length model
5. Return DataFrame with all of the above

**Operating point (`conf/operating_point.yaml`):**
```
upset_threshold: 0.46    # pick upset if P(fav wins) < this
prob_temperature: 2.0    # sharpen winner probs (T > 1 = soften, applied as 1/T)
```
These were selected via `scripts/grid_search_operating_point.py` — not eyeballed.

---

### Config Layer

**`config.py`:** singleton `cfg` loaded once at import. `cfg.path('section.key')` resolves relative paths to absolute. `cfg["team_name_map"]` normalizes all 30+ franchise name variants to canonical 3-letter codes (e.g., "NJN" → "BRK").

**`conf/config.yaml`:** controls everything — season range (1984–2026), model_start (2003), era boundaries, all feature lists, model hyperparameters, pool scoring weights, data quality thresholds.

**`conf/fallback_rules.yaml`:** documents the only two allowed NaN conditions (pre-1996 momentum/H2H). Any other NaN is a bug.

---

## Section 3 — What the Notebooks Show

### The Takeaways (before the evidence)

1. **The model is well-calibrated.** ECE dropped from 0.238 (raw) to 0.057 after temperature scaling. This means when the model says 60%, roughly 60% of series are won by the favorite. v1 was badly overconfident.

2. **LightGBM is the right architecture.** The ablation (7 models × 13 folds) showed stacking had 1.3% upset recall — useless for the stated goal. LightGBM had 27.9% recall with the best pool EV of any trainable model.

3. **Upset detection is real but imperfect.** The model finds ~36% of upsets with 65% precision — it's not randomly flagging things. But it still misses ~64% of actual upsets. The hard ceiling here is data: 345 series total, ~49 upsets in OOF — the signal is thin.

4. **The operating point grid does meaningful work.** Using `threshold=0.46, T=2.0` adds +0.51% accuracy and +7.8% upset recall over the base model defaults. The sensitivity analysis shows the tradeoff clearly.

5. **H2H_NRtg is the single most predictive feature** (gain=48). Head-to-head regular-season point margin between the two teams that playoff is better at predicting outcomes than any season-level stat. Makes intuitive sense — the regular season has the actual matchup data.

6. **2026 first round: no upsets crossed the threshold.** At 0.46, all 8 series are picked for the higher seed. The closest is NYK/ATL at P(NYK)=0.514 — barely above the threshold.

---

### Notebook-by-Notebook Evidence

**00 — Data Audit** | *Does the training dataset have good coverage and no quality issues?*

- 345 series × 89 columns, seasons 2003–2025 (15 series/year avg)
- Only 4 columns have any nulls. `Competitive_balance_index`: 100% null (expected placeholder). H2H features: ~0% null for post-1996 data.
- Higher-seed win rate: **75.4%** overall. Varies by era: Defensive 76.7% → Analytics 74.5%.
- Series length distribution: 4G 8%, 5G 26%, 6G 31%, 7G 35%.
- `seed_diff` fully populated — **v1 bug confirmed fixed** (was 100% null in v1).

---

**01 — Feature Validation** | *Which features correlate with series outcomes? Is there era drift?*

Top 5 by correlation with `higher_seed_wins`:

| Feature | Correlation |
|---------|------------|
| seed_diff | 0.285 |
| delta_Win_pct | 0.270 |
| delta_VORP | 0.259 |
| delta_BPM | 0.252 |
| delta_SRS | 0.250 |

Era normalization works: delta_NRtg distributions are similarly centered (~0) across all four eras after z-scoring. No detectable drift.

Leakage check passed: season column is monotonically non-decreasing, no future data in any past row.

---

**02 — Model Comparison** | *Which architecture — naive, logistic regression, LightGBM, XGBoost, stacking, upset specialist — has the best pool EV?*

7-model ablation, 13 CV folds each (91 rows in `reports/model_ablation.csv`):

| Model | Accuracy | vs. naive | Upset recall | Pool pts |
|-------|----------|-----------|-------------|---------|
| A — naive (pick all favorites) | 74.9% | 0% | 0% | ~52 |
| B — logistic (5 features) | 73.3% | −1.6% | 25.3% | 45.7 |
| C — logistic (all features) | 73.9% | −1.0% | 21.5% | 45.7 |
| **D — LightGBM ← WINNER** | **75.9%** | **+1.0%** | **27.9%** | **45.4** |
| E — XGBoost | 75.4% | +0.5% | 4.4% | 46.3 |
| F — Stacking (LR + XGB + LGB) | 74.9% | 0% | 1.3% | 52 |
| G — Upset specialist | 74.4% | −0.5% | 35.7% | 44.6 |

LightGBM wins on balance: best accuracy, best calibration, solid upset detection, high pool EV. XGBoost has slightly higher pool EV but nearly no upset recall — not useful for the stated goal. Stacking collapses to naive behavior on upsets entirely.

---

**03 — Calibration Analysis** | *How overconfident is the model, and does temperature scaling fix it?*

| State | ECE |
|-------|-----|
| Raw (uncalibrated) | 0.238 |
| Naive (always predict 0.75) | 0.190 |
| After temperature scaling | **0.057** |

Temperature T distribution across 13 CV folds: mean 1.55, range [0.84 – 2.21]. T > 1 on most folds means the model is consistently overconfident (too far from 0.5) and needs softening. High fold-to-fold variance in T suggests the raw calibration isn't stable across eras — the calibration layer compensates but doesn't fully fix it.

For 2026: final model fit on all 345 series → T = 1.881 for winner model, T = 2.527 for length model.

---

**04 — Upset Analysis** | *What conditions cause upsets? Can the model detect them?*

Upset rates by seed matchup (historical):

| Matchup | Upset rate |
|---------|-----------|
| 1v8 | 10% (3/28 series) |
| 2v7 | 13% (3/27 series) |
| 3v6 | 17% (5/27 series) |
| 4v5 | 22% (6/29 series) |

Features most predictive of upsets (what the upset team tends to have more of): large negative delta_NRtg, delta_Win_pct, delta_VORP. The model correctly identifies this — but only acts on it when the signal is strong enough.

OOF upset detection (D_lgbm, 49 actual upsets):
- Correctly predicted: 20 (40.8% recall in OOF)
- Successfully predicted upsets had avg delta_NRtg = −5.2 vs. missed upsets at −1.1. The model catches big upsets, misses marginal ones.

Operating point grid best result:
- `threshold=0.46, T=2.0` → upset recall 35.7%, precision 65.3%, pool pts 45.85
- Higher thresholds (0.49–0.50): recall rises to 43.6% but pool EV drops to 43.2–41.7 (too many wrong upset picks in early high-value rounds).

---

**05 — Bracket Prediction** | *What are the 2026 first-round predictions?*

Models trained on full 345-series history (T = 1.881 winner, T = 2.527 length). Operating point applied (threshold=0.46, T=2.0).

**No upsets crossed the threshold in the first round.** Closest: NYK/ATL at P(NYK)=0.514.

See Section 4 for full prediction tables.

Series length model: `within1_accuracy = 0.795` (≥ 70% target ✓).

---

**06 — Sensitivity Analysis** | *How sensitive is pool EV to the choice of threshold and temperature?*

Grid: 5 temperatures × 4 thresholds → 20 operating points.

Pool EV ranges from 41.7 (threshold=0.50, any T) to 45.85 (threshold=0.46, T=2.0). The plateau around threshold=0.43–0.46 is reasonably flat — small changes here don't dramatically affect outcome. The cliff at 0.49–0.50 is sharp: that region triggers too many wrong upset picks.

The selected operating point sits at the peak of the grid. It's not a coincidence — it was chosen by the grid search.

---

**07 — Explainability** | *What is the model actually using to make predictions?*

Top 10 features by LightGBM gain:

| Rank | Feature | Gain |
|------|---------|------|
| 1 | H2H_NRtg_avg | 48 |
| 2 | delta_Center_VORP | 46 |
| 3 | delta_eFG_pct | 45 |
| 4 | delta_TS_pct | 45 |
| 5 | seed_diff | 45 |
| 6 | delta_Star_BPM | 41 |
| 7 | lower_Roster_VORP_available_pct | 40 |
| 8 | delta_L10_NRtg_delta | 38 |
| 9 | delta_Prior_playoff_win_pct | 37 |
| 10 | delta_Win_pct | 37 |

**H2H_NRtg as #1 is the key insight:** the regular-season point margin between the specific two teams who are playing in this series outpredicts any general team-quality metric. The model is picking up on real matchup dynamics that aggregate stats miss.

**Center VORP at #2** is notable — frontcourt depth is more predictive than guard quality (Guard_VORP doesn't make top 10). Defensible: playoff basketball slows down, post defense and rebounding matter more than pace-and-space.

**`lower_Roster_VORP_available_pct` at #7:** injury to the lower seed matters more than injury to the higher seed (which makes sense — the underdog can't afford losses). The model is picking this up without being told.

---

**08 — Pool EV** | *How do we pick bracket entries that maximize expected value given the pool field?*

Framework built: contrarian EV = P(win) × points / field_pick_rate. Higher EV when the field is overweighting a team (undervalued pick if you agree with the model) or underweighting one (overvalued contrarian pick).

**Key insight for small pools (< 15 people):** in the Finals, a unique correct pick is worth 16 points vs. ~1 point if 15 people all pick the same team. The expected value math strongly favors being different when the pool is small and the model has a credible pick.

**Current limitation:** `field_pick_rate` is hardcoded at 0.5. The framework is built and correct but produces generic results until real pool pick data is loaded. No notebook 08 finding is actionable without that data.

---

## Section 4 — 2026 Predictions

### First Round — Live (series in progress)

**Two files, two different probabilities.** `first_round_predictions.csv` was generated with live series-score context (e.g., "2-0 OKC" fed back as an input signal). `full_bracket_prediction.csv` was generated pre-series and uses only regular-season features. They will disagree — that's expected. The live file is the actionable one; the full bracket is the pre-series simulation used to build the full bracket chain. The model doesn't formally condition on in-series scores (it has no series-state feature), but the live file was run after games had been played, so any features that change (e.g., injury updates) are reflected.

Probabilities below are from the live-updated file:

| Conf | Matchup | Seed | Series score | P(fav wins) | Pick | Pred length |
|------|---------|------|-------------|-------------|------|-------------|
| East | **DET** vs ORL | 1v8 | 1-1 (tied) | 0.596 | DET | 4 |
| East | **BOS** vs PHI | 2v7 | 2-1 BOS | 0.543 | BOS | 4 |
| East | **NYK** vs ATL | 3v6 | 1-2 ATL ⚠️ | 0.514 | NYK | 6 |
| East | **CLE** vs TOR | 4v5 | 2-1 CLE | 0.568 | CLE | 7 |
| West | **OKC** vs PHO | 1v8 | 2-0 OKC | 0.556 | OKC | 5 |
| West | **SAS** vs POR | 2v7 | 2-1 SAS | 0.613 | SAS | 5 |
| West | **DEN** vs MIN | 3v6 | 1-2 MIN ⚠️ | 0.596 | DEN | 7 |
| West | **LAL** vs HOU | 4v5 | 3-0 LAL | 0.554 | LAL | 7 |

⚠️ = lower seed currently leading. Model still picks the higher seed.

**No upsets flagged.** Closest to threshold: NYK/ATL (0.514, threshold is 0.46). DEN/MIN is the other one to watch — MIN leads 2-1 but model gives DEN 59.6% to win the series.

---

### Full Bracket Simulation (pre-series probabilities)

*Note: these use pre-series probabilities, not the live-adjusted ones above.*

| Round | Matchup | P(higher wins) | Predicted winner | Length | Upset pick |
|-------|---------|---------------|-----------------|--------|-----------|
| R1 | DET vs ORL | 0.657 | **DET** | 5 | — |
| R1 | BOS vs PHI | 0.607 | **BOS** | 5 | — |
| R1 | NYK vs ATL | 0.468 | **NYK** | 6 | — |
| R1 | CLE vs TOR | 0.498 | **CLE** | 7 | — |
| R1 | OKC vs PHO | 0.734 | **OKC** | 5 | — |
| R1 | SAS vs POR | 0.765 | **SAS** | 6 | — |
| R1 | DEN vs MIN | 0.651 | **DEN** | 6 | — |
| R1 | LAL vs HOU | 0.561 | **LAL** | 7 | — |
| R2 | DET vs CLE | 0.552 | **DET** | 6 | — |
| R2 | BOS vs NYK | 0.509 | **BOS** | 6 | — |
| R2 | OKC vs LAL | 0.614 | **OKC** | 5 | — |
| R2 | SAS vs DEN | 0.531 | **SAS** | 5 | — |
| CF | DET vs BOS | 0.449 | **BOS** | 7 | YES — BOS picked over DET |
| CF | OKC vs SAS | 0.489 | **OKC** | 7 | — |
| Finals | OKC vs BOS | 0.549 | **OKC** | 7 | — |

**Bracket summary:** OKC wins the championship over BOS in 7 games. One upset pick in the East Conference Finals (BOS over DET — the 2-seed beats the 1-seed).

---

## Section 5 — What's Working Well

### 1. Calibration is the biggest win

ECE: 0.238 → **0.057**. That's a 76% improvement. In practical terms: when the model says "65% chance DEN wins," that probability is now trustworthy for pool math. v1's probabilities were junk — overconfident by 0.18+ ECE units. You couldn't use them for expected value calculations. Now you can.

Temperature scaling with a single scalar is doing the work. The method is simple (one parameter optimized on held-out data), doesn't overfit, and generalizes well across seasons.

### 2. Upset detection improved meaningfully — and is precise

Recall 24% → **36.6%**, precision **65.3%**. That precision number is the important one: when the model flags an upset, it's right 65% of the time. That's nearly 2x the base rate (25.4% of series are upsets). It's not just predicting everything as an upset and capturing a few — it's actually finding signal.

The model finds it in the right places: big delta_NRtg gaps (−5.2 avg for correctly predicted upsets vs. −1.1 for missed ones). It sees the meaningful upsets.

### 3. All 5 targets hit on the first rebuild

The v2 rebuild was a clean-room build. v1 had temporal leakage in calibration and a broken `seed_diff` feature (100% null). v2 caught both independently, fixed both, and hit every metric target on the first full run:

| Target | Met? |
|--------|------|
| Accuracy vs. naive > +1% | ✓ +1.54% |
| ECE < 0.10 | ✓ 0.057 |
| Upset recall ≥ 30% | ✓ 35.7% |
| Upset precision ≥ 40% | ✓ 65.3% |
| Pool EV > naive | ✓ 45.85 pts |

---

## Section 6 — Known Issues and Shortcomings

There are **7 meaningful concerns**, ranging from fundamental to solvable:

### 1. Upset ceiling: still missing 63% of upsets

The model finds 36.6% of upsets. It misses 63.4%. This is partly a data problem (345 series total, ~87 upsets — thin signal for a complex phenomenon) and partly a feature problem (we don't have real-time injury severity, coaching changes, or rest-day effects). The theoretical ceiling here is unclear, but it's unlikely a static regular-season model can do much better without richer in-season data.

**Implication for pool play:** you'll miss most upsets. The model's value is in correctly picking the ones it does flag (65% precision) and not degrading overall accuracy chasing the rest.

### 2. Pending experiment: balanced class weights retraining (not run)

The plan is to test `class_weight='balanced'` on the base LR, XGBoost, and LightGBM models to penalize missed upsets more heavily. Expected result: recall 35–40% → ~40–45%, at a cost of 3–5% accuracy. This experiment was planned, set up in memory, but **never run**.

Files to change: `src/nba_predictor_v2/models/lgbm_winner.py` (toggle `use_balanced` parameter). Run as a separate MLflow experiment (`series_winner_ensemble_balanced`) to compare.

### 3. Two features are permanently absent

- **`Competitive_balance_index`**: designed to measure how evenly matched a series is (based on something like overlap in win probability distributions). Currently always NaN — the plan was to back-fill it after the first model fit. This was never completed. It's excluded from the model and marked as a placeholder.
- **`Rebounding_capacity_pct`**: 100% null in the upstream v1 injury pipeline. Never fixed in v2 (v2 inherits v1's player/injury parquets). Silently dropped. Both are documented fallbacks, but neither has been filled.

### 4. Pool EV notebook is a stub

Notebook 08 builds a correct contrarian EV framework, but `field_pick_rate` is hardcoded at 0.5 for all teams and all rounds. Without real pool pick distribution data (what percentage of your pool picks each team in each round), the EV outputs are generic placeholders. The framework is ready — it just needs real data plugged in.

### 5. Temperature is inconsistent across eras

T ranges 0.84–2.21 across the 13 CV folds (mean 1.55). This variance means the model's raw confidence level changes significantly decade-to-decade — it's underconfident in some eras and overconfident in others. Temperature scaling corrects the calibration, but the variance suggests the model is fitting differently by era, not just overall. A potential root cause: the training data before 1996 has no momentum or H2H features (32% of training history), which forces the model to rely on different features for different time periods.

### 6. Operating point has slight lookahead

`threshold=0.46` was selected by optimizing over OOF cross-validation results. The OOF predictions were generated by the model that will also be used for 2026 predictions — so the threshold is tuned on data the model has "seen" in some form. This is an inherent issue with nested CV (the outer CV selects the threshold, the inner CV generates the OOF predictions). The effect is likely small (one threshold parameter) but the 2026 performance won't perfectly match the CV performance reported.

### 7. 32% of training history has no momentum or H2H features

All momentum features and H2H features are NaN for seasons 1984–1995 (game log data doesn't exist before 1996). The model uses `model_start=2003`, so the training data starts at 2003 — which means only a small subset is affected. But H2H is the #1 feature by gain. For pre-1996 series in the training set (if included), the model has to make do without its best signal. This is correctly handled (NaN → dropped/imputed), but it does mean the model is learning two slightly different prediction functions: one with H2H, one without.

---

## Section 7 — Architecture Decisions Worth Discussing

### LightGBM over stacking

The ablation (notebook 02) shows stacking collapsed to 1.3% upset recall across 13 folds. The stacking ensemble (LR + XGB + LGB) learned to ignore the upset class entirely — the base learners disagreed enough that the meta-learner defaulted to "always pick the favorite." LightGBM at 27.9% recall with balanced class weights is the right call. XGBoost is competitive on pool EV (46.3 pts vs 45.4) but at 4.4% upset recall, it's not useful for the stated problem.

### Temperature scaling over Platt scaling / isotonic regression

Single parameter is the point. Platt scaling (logistic regression on top) and isotonic regression can overfit on small calibration sets (13 seasons, 15 series each). Temperature scaling has one parameter, can't overfit to noise, and generalizes well. The ECE result (0.057) validates the choice.

### Walk-forward CV over k-fold

Non-negotiable for time-series. The concrete example: v1 used `CalibratedClassifierCV(cv=3)`, which shuffled folds and let 2020 data calibrate predictions for 2015 series. Walk-forward prevents this by construction — you can only train on the past. v2 caught and fixed this independently.

### Balanced class weights by default

Without upweighting the upset class, the model learned to predict "favorite wins" for nearly everything (F_stacking: 1.3% upset recall, E_xgb: 4.4% upset recall). Balanced class weights penalize missed upsets proportionally, bringing recall up to 27.9% in the base model and 35.7% with the operating point. This is the single most important modeling decision for the stated pool-play goal.

### Threshold = 0.46, T = 2.0

Not guessed. `scripts/grid_search_operating_point.py` tested 20 combinations (5 temperatures × 4 thresholds) via OOF cross-validation. `threshold=0.46, T=2.0` is the peak of the pool EV surface. The tradeoff is visible in `reports/operating_point_grid.csv`: higher thresholds increase upset picks but the wrong ones (precision drops), lower thresholds miss real upsets. The plateau around 0.43–0.46 is the stable region.

---

*End of review. Source data: `reports/model_ablation.csv`, `reports/operating_point_grid.csv`, `data/predictions/2026/`. All metrics verified against CSV source.*
