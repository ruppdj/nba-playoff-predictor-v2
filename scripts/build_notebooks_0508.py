"""Build notebooks 05-08 for NBA Playoff Predictor v2."""
import nbformat as nbf
from pathlib import Path

nb_dir = Path("notebooks")
nb_dir.mkdir(exist_ok=True)

def md(text): return nbf.v4.new_markdown_cell(text)
def code(text): return nbf.v4.new_code_cell(text)
def save(nb, name):
    path = nb_dir / name
    with open(path, "w") as f:
        nbf.write(nb, f)
    print(f"  Written: {path}")

SETUP = """\
import sys, warnings
sys.path.insert(0, '../src')
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['figure.dpi'] = 100
from nba_predictor_v2.config import cfg
"""

# ── 05: Bracket Prediction ───────────────────────────────────────────────────
nb05 = nbf.v4.new_notebook()
nb05.cells = [
md("# 05 — Bracket Prediction (2025 Proxy)\n\nTrain final models and predict 2026 first-round series using 2025 features as a proxy.\nReal predictions require running `make fetch-current` first."),
code(SETUP + """
from nba_predictor_v2.models.lgbm_winner import LGBMWinnerModel
from nba_predictor_v2.models.series_length import LGBMSeriesLengthModel
import yaml
series_df = pd.read_parquet('../data/processed/series_dataset.parquet')
print(f"Training data: {len(series_df)} series, {series_df['season'].min()}–{series_df['season'].max()}")
"""),
code("""
winner_model = LGBMWinnerModel(cfg)
winner_model.fit(series_df)
length_model = LGBMSeriesLengthModel(cfg)
length_model.fit(series_df)
print(f"Winner T={winner_model.temperature:.3f}, Length T={length_model.temperature:.3f}")
"""),
code("""
bracket_2025 = series_df[
    (series_df['season'] == 2025) &
    (series_df['series_round'].str.contains('First Round'))
].copy()
print(f"2025 First Round matchups ({len(bracket_2025)} series):")
for _, row in bracket_2025.iterrows():
    print(f"  {row['higher_seed']} vs {row['lower_seed']}")
"""),
code("""
with open('../conf/operating_point.yaml') as f:
    op = yaml.safe_load(f)
upset_threshold = op['upset_threshold']
prob_temperature = op['prob_temperature']
print(f"Operating point: threshold={upset_threshold}, T={prob_temperature}")
raw_prob = winner_model.predict_proba(bracket_2025)[:, 1]
clipped = np.clip(raw_prob, 1e-7, 1 - 1e-7)
softened_prob = 1.0 / (1.0 + np.exp(-np.log(clipped / (1.0 - clipped)) / prob_temperature))
upset_pick = softened_prob < upset_threshold
pred_lengths = length_model.predict(bracket_2025)
results = bracket_2025[['higher_seed', 'lower_seed', 'series_round', 'higher_seed_wins', 'series_length']].copy()
results['P_higher_wins'] = softened_prob.round(3)
results['pred_winner'] = np.where(upset_pick, results['lower_seed'], results['higher_seed'])
results['actual_winner'] = np.where(results['higher_seed_wins'] == 1, results['higher_seed'], results['lower_seed'])
results['pred_length'] = pred_lengths
results['correct_winner'] = results['pred_winner'] == results['actual_winner']
results['upset_pick'] = upset_pick
print(results[['higher_seed','lower_seed','P_higher_wins','pred_winner','actual_winner','correct_winner','pred_length','series_length','upset_pick']].to_string(index=False))
"""),
code("""
fig, ax = plt.subplots(figsize=(10, 5))
labels = [f"{r['higher_seed']} v {r['lower_seed']}" for _, r in results.iterrows()]
colors = ['#d73027' if u else '#4575b4' for u in results['upset_pick']]
ax.barh(labels, results['P_higher_wins'], color=colors)
ax.axvline(0.5, color='black', linestyle='--', linewidth=1)
ax.axvline(upset_threshold, color='gray', linestyle=':', linewidth=1.5, label=f'Threshold ({upset_threshold})')
ax.set_xlabel('P(Higher Seed Wins)')
ax.set_title('2025 First Round Predictions\\n(Blue=higher seed pick, Red=upset pick)')
ax.legend()
plt.tight_layout()
from pathlib import Path
Path('../reports/figures').mkdir(parents=True, exist_ok=True)
plt.savefig('../reports/figures/05_bracket_predictions.png', dpi=100, bbox_inches='tight')
plt.show()
print(f"Winner accuracy: {results['correct_winner'].mean():.3f}")
print(f"Upset picks: {results['upset_pick'].sum()} / {len(results)}")
print("\\nNote: For real 2026 predictions, run: make fetch-current SEASON=2026 CUTOFF=<date>")
"""),
]

# ── 06: Sensitivity Analysis ─────────────────────────────────────────────────
nb06 = nbf.v4.new_notebook()
nb06.cells = [
md("# 06 — Sensitivity Analysis\n\nHow do bracket outcomes change across `upset_threshold` and `prob_temperature`?"),
code(SETUP + """
grid = pd.read_csv('../reports/operating_point_grid.csv')
print(f"Grid: {grid.shape}")
"""),
code("""
pivot = grid.pivot(index='upset_threshold', columns='prob_temperature', values='pool_expected_points')
fig, ax = plt.subplots(figsize=(8, 5))
im = ax.imshow(pivot.values, aspect='auto', cmap='RdYlGn')
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels([f'T={t}' for t in pivot.columns])
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels([f'thr={t:.2f}' for t in pivot.index])
for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        ax.text(j, i, f'{pivot.values[i,j]:.1f}', ha='center', va='center', fontsize=9)
plt.colorbar(im, ax=ax, label='pool_expected_points')
ax.set_title('Pool Expected Points Heatmap')
plt.tight_layout()
from pathlib import Path
Path('../reports/figures').mkdir(parents=True, exist_ok=True)
plt.savefig('../reports/figures/06_heatmap.png', dpi=100, bbox_inches='tight')
plt.show()
"""),
code("""
best_temp = grid.groupby('prob_temperature')['pool_expected_points'].mean().idxmax()
sub = grid[grid['prob_temperature'] == best_temp].sort_values('upset_threshold')
fig, ax1 = plt.subplots(figsize=(8, 4))
ax2 = ax1.twinx()
ax1.plot(sub['upset_threshold'], sub['accuracy'], 'b-o', label='Accuracy')
ax1.plot(sub['upset_threshold'], sub['naive_accuracy'], 'b--', alpha=0.5, label='Naive accuracy')
ax2.plot(sub['upset_threshold'], sub['upset_recall'], 'r-s', label='Upset recall')
ax2.plot(sub['upset_threshold'], sub['upset_precision'], 'r--^', label='Upset precision')
ax1.set_xlabel('Upset Threshold')
ax1.set_ylabel('Accuracy', color='blue')
ax2.set_ylabel('Upset Recall/Precision', color='red')
ax1.set_title(f'Metrics vs Threshold (T={best_temp})')
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1+lines2, labels1+labels2, loc='best', fontsize=8)
plt.tight_layout()
plt.savefig('../reports/figures/06_threshold_sensitivity.png', dpi=100, bbox_inches='tight')
plt.show()
"""),
code("""
import yaml
with open('../conf/operating_point.yaml') as f:
    op = yaml.safe_load(f)
print("Recommended Operating Point:")
for k, v in op.items():
    print(f"  {k}: {v}")
# Show full sorted grid
print("\\nFull grid (sorted by pool_expected_points):")
print(grid.sort_values('pool_expected_points', ascending=False).to_string(index=False, float_format='%.4f'))
"""),
]

# ── 07: Explainability ───────────────────────────────────────────────────────
nb07 = nbf.v4.new_notebook()
nb07.cells = [
md("# 07 — Model Explainability\n\nFeature importance and SHAP analysis for LGBMWinnerModel."),
code(SETUP + """
from nba_predictor_v2.models.lgbm_winner import LGBMWinnerModel
series_df = pd.read_parquet('../data/processed/series_dataset.parquet')
model = LGBMWinnerModel(cfg)
model.fit(series_df)
print(f"Model trained: {len(model.feature_cols)} features, T={model.temperature:.3f}")
"""),
code("""
import pandas as pd
fi = pd.Series(model.model.feature_importances_, index=model.feature_cols).sort_values(ascending=False)
top20 = fi.head(20)
fig, ax = plt.subplots(figsize=(8, 7))
top20[::-1].plot(kind='barh', ax=ax, color='steelblue')
ax.set_xlabel('Feature Importance (Gain)')
ax.set_title('Top 20 Features — LightGBM Gain Importance')
plt.tight_layout()
from pathlib import Path
Path('../reports/figures').mkdir(parents=True, exist_ok=True)
plt.savefig('../reports/figures/07_feature_importance.png', dpi=100, bbox_inches='tight')
plt.show()
print("Top 10 by gain:")
for f, v in top20.head(10).items():
    print(f"  {f}: {v:.0f}")
"""),
code("""
try:
    import shap
    X = series_df[model.feature_cols].fillna(model._train_median)
    explainer = shap.TreeExplainer(model.model)
    shap_values = explainer.shap_values(X)
    fig, ax = plt.subplots(figsize=(8, 7))
    shap.summary_plot(shap_values, X, plot_type='bar', max_display=20, show=False)
    plt.title('SHAP Feature Importance (Mean |SHAP|)')
    plt.tight_layout()
    plt.savefig('../reports/figures/07_shap_importance.png', dpi=100, bbox_inches='tight')
    plt.show()
except ImportError:
    print("shap not installed — run: pip install shap")
    print("Showing correlation-based importance instead:")
    X = series_df[model.feature_cols].fillna(series_df[model.feature_cols].median())
    corr = X.corrwith(series_df['higher_seed_wins']).abs().sort_values(ascending=False).head(15)
    print(corr.to_string())
"""),
code("""
X_all = series_df[model.feature_cols].fillna(series_df[model.feature_cols].median())
corr = X_all.corrwith(series_df['higher_seed_wins']).abs().sort_values(ascending=False).head(15)
fig, ax = plt.subplots(figsize=(7, 6))
corr[::-1].plot(kind='barh', ax=ax, color='coral')
ax.set_xlabel('|Pearson Correlation with higher_seed_wins|')
ax.set_title('Feature-Target Correlation (Top 15)')
plt.tight_layout()
plt.savefig('../reports/figures/07_feature_correlation.png', dpi=100, bbox_inches='tight')
plt.show()
"""),
]

# ── 08: Pool EV ─────────────────────────────────────────────────────────────
nb08 = nbf.v4.new_notebook()
nb08.cells = [
md("# 08 — Pool Expected Value Analysis\n\nFramework for maximizing expected points in a bracket pool.\nRequires real pool CSV data to populate `field_pick_rate` — uses placeholder 0.5 until available.\n\n**Pool CSV format expected:** `year, participant, higher_seed, lower_seed, pick_winner, pick_length`"),
code(SETUP + """
from nba_predictor_v2.models.lgbm_winner import LGBMWinnerModel
from nba_predictor_v2.models.series_length import LGBMSeriesLengthModel
import yaml
series_df = pd.read_parquet('../data/processed/series_dataset.parquet')
pool_scoring = cfg.get('pool_scoring', {})
winner_pts = pool_scoring.get('winner_points', {'first_round': 2, 'second_round': 4, 'conf_finals': 8, 'nba_finals': 16})
length_pts = pool_scoring.get('length_points', {'first_round': 2, 'second_round': 3, 'conf_finals': 5, 'nba_finals': 8})
print("Pool scoring:", winner_pts)
"""),
code("""
winner_model = LGBMWinnerModel(cfg)
winner_model.fit(series_df)
length_model = LGBMSeriesLengthModel(cfg)
length_model.fit(series_df)

bracket = series_df[
    (series_df['season'] == 2025) &
    (series_df['series_round'].str.contains('First Round'))
].copy()

with open('../conf/operating_point.yaml') as f:
    op = yaml.safe_load(f)

raw_prob = winner_model.predict_proba(bracket)[:, 1]
clipped = np.clip(raw_prob, 1e-7, 1 - 1e-7)
p_higher = 1.0 / (1.0 + np.exp(-np.log(clipped/(1.0-clipped)) / op['prob_temperature']))
p_upset = 1.0 - p_higher

ROUND_KEY_MAP = {
    'Eastern Conference First Round': 'first_round',
    'Western Conference First Round': 'first_round',
}
results = bracket[['higher_seed','lower_seed','series_round']].copy()
results['P_higher_wins'] = p_higher.round(3)
results['P_upset'] = p_upset.round(3)
results['round_key'] = results['series_round'].map(ROUND_KEY_MAP).fillna('first_round')
results['w_pts'] = results['round_key'].map(winner_pts)
results['field_pick_rate_higher'] = 0.5  # PLACEHOLDER — replace with real pool data

results['EV_chalk'] = results['P_higher_wins'] * results['w_pts']
results['EV_upset'] = results['P_upset'] * results['w_pts']
results['EV_contrarian_higher'] = results['P_higher_wins'] * results['w_pts'] / results['field_pick_rate_higher']
results['EV_contrarian_upset'] = results['P_upset'] * results['w_pts'] / (1 - results['field_pick_rate_higher'])

results['chalk_pick'] = np.where(results['P_higher_wins'] >= 0.5, results['higher_seed'], results['lower_seed'])
results['contrarian_pick'] = np.where(results['EV_contrarian_higher'] >= results['EV_contrarian_upset'], results['higher_seed'], results['lower_seed'])
results['balanced_pick'] = np.where(results['round_key'].isin(['first_round','second_round']), results['chalk_pick'], results['contrarian_pick'])

print(results[['higher_seed','lower_seed','P_higher_wins','chalk_pick','contrarian_pick','balanced_pick']].to_string(index=False))
"""),
code("""
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(results))
w = 0.28
labels = [f"{r['higher_seed']}v{r['lower_seed']}" for _, r in results.iterrows()]
ax.bar(x - w, results['EV_chalk'], w, label='Chalk EV', color='#4575b4')
ax.bar(x, results['EV_contrarian_higher'], w, label='Contrarian-Higher EV', color='#91bfdb')
ax.bar(x + w, results['EV_contrarian_upset'], w, label='Contrarian-Upset EV', color='#d73027')
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
ax.set_ylabel('Expected Points')
ax.set_title('Bracket EV by Strategy\\n(placeholder field_pick_rate=0.50)')
ax.legend(fontsize=8)
plt.tight_layout()
from pathlib import Path
Path('../reports/figures').mkdir(parents=True, exist_ok=True)
plt.savefig('../reports/figures/08_bracket_ev.png', dpi=100, bbox_inches='tight')
plt.show()
"""),
code("""
print(\"\"\"
=== How to Use with Real Pool Data ===

1. Create a CSV with historical pool picks:
   columns: year, participant, higher_seed, lower_seed, pick_winner, pick_length

2. Compute field_pick_rate for each matchup:
   field_pick_rate = (# participants picking higher seed) / (# total participants)

3. Replace placeholder 0.5 in results['field_pick_rate_higher'] with actual rates

4. Key insight — contrarian value is highest when:
   - Field heavily favors a team (pick_rate > 70%)
   - Model also favors that team (P_wins > 60%)
   - High-point round (CF or Finals — 8/16 pts)

5. In a small pool (<15 people):
   - Correct unique pick in Finals = 16 pts vs ~0 pts for the field
   - Even 30% chance of being right is worth it if nobody else picks it
\"\"\")
"""),
]

print("Building notebooks 05-08...")
save(nb05, "05_bracket_prediction.ipynb")
save(nb06, "06_sensitivity_analysis.ipynb")
save(nb07, "07_explainability.ipynb")
save(nb08, "08_pool_ev.ipynb")
print("Done.")
