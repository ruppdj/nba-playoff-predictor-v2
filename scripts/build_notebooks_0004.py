"""
build_notebooks_0004.py — Generate analysis notebooks 00–04 as .ipynb files.

Notebooks created:
  notebooks/00_data_audit.ipynb
  notebooks/01_feature_validation.ipynb
  notebooks/02_model_comparison.ipynb
  notebooks/03_calibration_analysis.ipynb
  notebooks/04_upset_analysis.ipynb
"""

from __future__ import annotations

from pathlib import Path

import nbformat

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"
NOTEBOOKS_DIR.mkdir(exist_ok=True)


def write_nb(name: str, cells: list) -> Path:
    nb = nbformat.v4.new_notebook()
    nb.cells = cells
    path = NOTEBOOKS_DIR / name
    with open(path, "w") as f:
        nbformat.write(nb, f)
    print(f"  Written: {path}")
    return path


# ===========================================================================
# 00_data_audit.ipynb
# ===========================================================================
def build_00():
    cells = [
        nbformat.v4.new_markdown_cell("# 00 — Data Audit\n\nLoad the series dataset and inspect shape, types, null rates, era distribution, target distribution, and series-length distribution."),

        nbformat.v4.new_code_cell(
            "import sys, warnings\n"
            "sys.path.insert(0, '../src')\n"
            "warnings.filterwarnings('ignore')\n"
            "\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "import matplotlib.ticker as mticker\n"
            "import seaborn as sns\n"
            "\n"
            "sns.set_theme(style='whitegrid', font_scale=1.1)\n"
            "\n"
            "df = pd.read_parquet('../data/processed/series_dataset.parquet')\n"
            "print(f'Shape: {df.shape}')\n"
            "print(f'Columns: {list(df.columns[:20])} ...')\n"
            "print(f'Seasons: {df[\"season\"].min()} – {df[\"season\"].max()}')"
        ),

        nbformat.v4.new_markdown_cell("## 1. Column dtypes and null rates"),

        nbformat.v4.new_code_cell(
            "null_rate = df.isnull().mean().sort_values(ascending=False)\n"
            "dtype_df = pd.DataFrame({\n"
            "    'dtype': df.dtypes,\n"
            "    'null_rate': null_rate,\n"
            "    'n_unique': df.nunique(),\n"
            "})\n"
            "print('Top 20 columns by null rate:')\n"
            "display(dtype_df.head(20))\n"
            "print(f'\\nTotal columns with any nulls: {(null_rate > 0).sum()}')"
        ),

        nbformat.v4.new_markdown_cell("## 2. Era distribution"),

        nbformat.v4.new_code_cell(
            "era_cols = [c for c in df.columns if c.startswith('era_')]\n"
            "print('Era columns:', era_cols)\n"
            "\n"
            "era_map = {\n"
            "    'era_showtime': 'Showtime/Physical (1984-1994)',\n"
            "    'era_defensive': 'Defensive Era (1995-2004)',\n"
            "    'era_transition': 'Transition Era (2005-2014)',\n"
            "    'era_analytics': 'Analytics/3-and-D (2015+)',\n"
            "}\n"
            "\n"
            "if era_cols:\n"
            "    era_counts = {label: int(df[col].sum()) for col, label in era_map.items() if col in df.columns}\n"
            "    era_series = pd.Series(era_counts, name='series_count')\n"
            "\n"
            "    fig, ax = plt.subplots(figsize=(10, 4))\n"
            "    colors = sns.color_palette('Set2', len(era_series))\n"
            "    bars = ax.bar(era_series.index, era_series.values, color=colors)\n"
            "    ax.bar_label(bars, padding=3)\n"
            "    ax.set_title('Number of Series per Era')\n"
            "    ax.set_ylabel('Series Count')\n"
            "    ax.set_xlabel('')\n"
            "    plt.xticks(rotation=20, ha='right')\n"
            "    plt.tight_layout()\n"
            "    plt.show()\n"
            "    print(era_series.to_string())\n"
            "else:\n"
            "    # Fall back to binning by season\n"
            "    bins = [2002, 2004, 2014, 2099]\n"
            "    labels = ['Defensive/Pre-analytics (2003-04)', 'Transition (2005-14)', 'Analytics (2015+)']\n"
            "    df['_era'] = pd.cut(df['season'], bins=bins, labels=labels)\n"
            "    print(df['_era'].value_counts().sort_index())"
        ),

        nbformat.v4.new_markdown_cell("## 3. Target distribution: `higher_seed_wins`"),

        nbformat.v4.new_code_cell(
            "win_rate_overall = df['higher_seed_wins'].mean()\n"
            "print(f'Overall higher-seed win rate: {win_rate_overall:.3f}  ({win_rate_overall*100:.1f}%)')\n"
            "\n"
            "# By era\n"
            "if era_cols:\n"
            "    era_col_present = [c for c in era_cols if c in df.columns]\n"
            "    # Build era label column\n"
            "    def get_era(row):\n"
            "        for c in era_col_present:\n"
            "            if row.get(c, 0) == 1:\n"
            "                return era_map.get(c, c)\n"
            "        return 'Unknown'\n"
            "    df['_era_label'] = df.apply(get_era, axis=1)\n"
            "else:\n"
            "    df['_era_label'] = pd.cut(df['season'], bins=[2002, 2004, 2014, 2099],\n"
            "                              labels=['Defensive/Pre-analytics', 'Transition', 'Analytics'])\n"
            "\n"
            "era_win = df.groupby('_era_label', observed=True)['higher_seed_wins'].agg(['mean', 'count'])\n"
            "era_win.columns = ['win_rate', 'n_series']\n"
            "print('\\nHigher-seed win rate by era:')\n"
            "display(era_win.round(3))"
        ),

        nbformat.v4.new_code_cell(
            "# By seed matchup\n"
            "seed_matchup_col = 'seed_matchup' if 'seed_matchup' in df.columns else None\n"
            "\n"
            "if seed_matchup_col:\n"
            "    matchup_win = df.groupby(seed_matchup_col)['higher_seed_wins'].agg(['mean', 'count'])\n"
            "else:\n"
            "    # Derive from higher_seed / lower_seed columns if available\n"
            "    if 'higher_seed' in df.columns and 'lower_seed' in df.columns:\n"
            "        df['_matchup'] = df['higher_seed'].astype(str) + 'v' + df['lower_seed'].astype(str)\n"
            "        matchup_win = df.groupby('_matchup')['higher_seed_wins'].agg(['mean', 'count'])\n"
            "    else:\n"
            "        matchup_win = None\n"
            "\n"
            "if matchup_win is not None:\n"
            "    matchup_win.columns = ['win_rate', 'n_series']\n"
            "    matchup_win = matchup_win.sort_index()\n"
            "    print('Higher-seed win rate by seed matchup:')\n"
            "    display(matchup_win.round(3))\n"
            "\n"
            "    fig, ax = plt.subplots(figsize=(10, 4))\n"
            "    ax.bar(matchup_win.index.astype(str), matchup_win['win_rate'],\n"
            "           color=sns.color_palette('Blues_d', len(matchup_win)))\n"
            "    ax.axhline(win_rate_overall, color='red', linestyle='--', label=f'Overall mean {win_rate_overall:.2f}')\n"
            "    ax.set_ylim(0, 1.0)\n"
            "    ax.set_title('Higher-Seed Win Rate by Seed Matchup')\n"
            "    ax.set_ylabel('Win Rate')\n"
            "    ax.legend()\n"
            "    plt.tight_layout()\n"
            "    plt.show()\n"
            "else:\n"
            "    print('seed_matchup column not found; skipping matchup chart')"
        ),

        nbformat.v4.new_markdown_cell("## 4. Series length distribution"),

        nbformat.v4.new_code_cell(
            "if 'series_length' in df.columns:\n"
            "    len_counts = df['series_length'].value_counts().sort_index()\n"
            "    print('Series length distribution:')\n"
            "    print(len_counts.to_string())\n"
            "\n"
            "    fig, ax = plt.subplots(figsize=(7, 4))\n"
            "    ax.bar(len_counts.index.astype(str), len_counts.values,\n"
            "           color=sns.color_palette('Set1', len(len_counts)))\n"
            "    for rect, v in zip(ax.patches, len_counts.values):\n"
            "        ax.text(rect.get_x() + rect.get_width()/2, rect.get_height() + 1,\n"
            "                str(v), ha='center', va='bottom')\n"
            "    ax.set_title('Distribution of Series Length (games played)')\n"
            "    ax.set_xlabel('Games in Series')\n"
            "    ax.set_ylabel('Count')\n"
            "    plt.tight_layout()\n"
            "    plt.show()\n"
            "else:\n"
            "    print('series_length column not found')"
        ),

        nbformat.v4.new_markdown_cell("## 5. Feature null heatmap"),

        nbformat.v4.new_code_cell(
            "numeric_cols = df.select_dtypes(include='number').columns.tolist()\n"
            "id_cols = ['season', 'higher_seed_wins', 'series_length', 'series_round',\n"
            "           'higher_seed', 'lower_seed']\n"
            "feat_cols = [c for c in numeric_cols if c not in id_cols]\n"
            "\n"
            "null_frac = df[feat_cols].isnull().mean().sort_values(ascending=False)\n"
            "has_nulls = null_frac[null_frac > 0]\n"
            "\n"
            "print(f'Columns with any nulls: {len(has_nulls)}')\n"
            "print(has_nulls.head(20).to_string())\n"
            "\n"
            "# Heatmap: top-30 columns by null rate\n"
            "top_null_cols = has_nulls.head(30).index.tolist()\n"
            "if top_null_cols:\n"
            "    null_mat = df[top_null_cols].isnull().astype(int)\n"
            "    fig, ax = plt.subplots(figsize=(14, 6))\n"
            "    sns.heatmap(null_mat.T, ax=ax, cbar=False, cmap='Reds',\n"
            "                yticklabels=top_null_cols, xticklabels=False)\n"
            "    ax.set_title('Null Heatmap — Top 30 Most-Null Feature Columns (rows = columns, columns = series)')\n"
            "    ax.set_xlabel('Series (all seasons)')\n"
            "    plt.tight_layout()\n"
            "    plt.show()\n"
            "else:\n"
            "    print('No null values found in feature columns — clean dataset!')"
        ),

        nbformat.v4.new_markdown_cell("## 6. Verify `seed_diff` is non-null (v1 bug fix)"),

        nbformat.v4.new_code_cell(
            "if 'seed_diff' in df.columns:\n"
            "    n_null = df['seed_diff'].isnull().sum()\n"
            "    print(f'seed_diff null count: {n_null}')\n"
            "    print(f'seed_diff sample values: {df[\"seed_diff\"].dropna().head(10).tolist()}')\n"
            "    assert n_null == 0, f'FAIL: seed_diff has {n_null} nulls — v1 bug still present!'\n"
            "    print('PASS: seed_diff is fully populated (v1 bug fixed)')\n"
            "else:\n"
            "    print('seed_diff column not found in dataset')"
        ),
    ]
    return write_nb("00_data_audit.ipynb", cells)


# ===========================================================================
# 01_feature_validation.ipynb
# ===========================================================================
def build_01():
    cells = [
        nbformat.v4.new_markdown_cell("# 01 — Feature Validation\n\nDistributions, correlations with target, leakage checks, and era-normalization verification."),

        nbformat.v4.new_code_cell(
            "import sys, warnings\n"
            "sys.path.insert(0, '../src')\n"
            "warnings.filterwarnings('ignore')\n"
            "\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "from scipy.stats import pointbiserialr\n"
            "\n"
            "sns.set_theme(style='whitegrid', font_scale=1.1)\n"
            "\n"
            "df = pd.read_parquet('../data/processed/series_dataset.parquet')\n"
            "print(f'Dataset: {df.shape[0]} series × {df.shape[1]} columns')\n"
            "print(f'Seasons: {df[\"season\"].min()} – {df[\"season\"].max()}')"
        ),

        nbformat.v4.new_markdown_cell("## 1. Key matchup delta features — distributions"),

        nbformat.v4.new_code_cell(
            "key_deltas = [\n"
            "    'delta_NRtg', 'delta_ORtg', 'delta_DRtg',\n"
            "    'delta_eFG_pct', 'delta_TS_pct', 'delta_Win_pct',\n"
            "    'delta_SRS', 'delta_MOV', 'delta_VORP',\n"
            "    'delta_BPM', 'delta_L10_NRtg', 'delta_L10_Win_pct',\n"
            "]\n"
            "key_deltas = [c for c in key_deltas if c in df.columns]\n"
            "print('Key delta features present:', key_deltas)\n"
            "\n"
            "n_cols = 3\n"
            "n_rows = int(np.ceil(len(key_deltas) / n_cols))\n"
            "fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 3))\n"
            "axes = axes.flatten()\n"
            "\n"
            "wins = df[df['higher_seed_wins'] == 1]\n"
            "upsets = df[df['higher_seed_wins'] == 0]\n"
            "\n"
            "for i, col in enumerate(key_deltas):\n"
            "    ax = axes[i]\n"
            "    clean = df[col].dropna()\n"
            "    lo, hi = clean.quantile(0.01), clean.quantile(0.99)\n"
            "    bins = np.linspace(lo, hi, 30)\n"
            "    ax.hist(wins[col].dropna().clip(lo, hi), bins=bins, alpha=0.6,\n"
            "            label='Higher seed wins', density=True, color='steelblue')\n"
            "    ax.hist(upsets[col].dropna().clip(lo, hi), bins=bins, alpha=0.6,\n"
            "            label='Upset', density=True, color='tomato')\n"
            "    ax.set_title(col, fontsize=10)\n"
            "    ax.set_xlabel('')\n"
            "    if i == 0:\n"
            "        ax.legend(fontsize=8)\n"
            "\n"
            "for j in range(i + 1, len(axes)):\n"
            "    axes[j].set_visible(False)\n"
            "\n"
            "fig.suptitle('Key Delta Feature Distributions by Outcome', fontsize=14, y=1.01)\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),

        nbformat.v4.new_markdown_cell("## 2. Point-biserial correlation with `higher_seed_wins`"),

        nbformat.v4.new_code_cell(
            "target = 'higher_seed_wins'\n"
            "numeric_cols = df.select_dtypes(include='number').columns.tolist()\n"
            "exclude = [target, 'season', 'series_length', 'higher_seed', 'lower_seed', 'series_round']\n"
            "feat_cols = [c for c in numeric_cols if c not in exclude]\n"
            "\n"
            "corr_rows = []\n"
            "for col in feat_cols:\n"
            "    valid = df[[col, target]].dropna()\n"
            "    if len(valid) < 20 or valid[col].nunique() < 2:\n"
            "        continue\n"
            "    r, p = pointbiserialr(valid[target], valid[col])\n"
            "    corr_rows.append({'feature': col, 'corr': r, 'abs_corr': abs(r), 'p_value': p, 'n': len(valid)})\n"
            "\n"
            "corr_df = pd.DataFrame(corr_rows).sort_values('abs_corr', ascending=False).reset_index(drop=True)\n"
            "print('Top 15 features by |point-biserial correlation| with higher_seed_wins:')\n"
            "display(corr_df.head(15)[['feature', 'corr', 'abs_corr', 'p_value', 'n']].round(4))"
        ),

        nbformat.v4.new_code_cell(
            "top15 = corr_df.head(15)\n"
            "colors = ['steelblue' if c > 0 else 'tomato' for c in top15['corr']]\n"
            "\n"
            "fig, ax = plt.subplots(figsize=(10, 6))\n"
            "bars = ax.barh(top15['feature'][::-1], top15['corr'][::-1], color=colors[::-1])\n"
            "ax.axvline(0, color='black', linewidth=0.8)\n"
            "ax.set_xlabel('Point-Biserial Correlation with higher_seed_wins')\n"
            "ax.set_title('Top 15 Features by Absolute Correlation')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),

        nbformat.v4.new_markdown_cell("## 3. Leakage check — season alignment"),

        nbformat.v4.new_code_cell(
            "# Verify no future-season data in past-season rows.\n"
            "# Expectation: each row's 'season' should be the year the series was played.\n"
            "# The dataset row index should monotonically align with season.\n"
            "print('Season value counts (spot check):')\n"
            "print(df['season'].value_counts().sort_index().head(20).to_string())\n"
            "\n"
            "# Check that row ordering by index doesn't have future seasons embedded in past rows\n"
            "season_sorted = df['season'].values\n"
            "is_monotone = all(season_sorted[i] <= season_sorted[i+1]\n"
            "                  for i in range(len(season_sorted)-1))\n"
            "print(f'\\nSeason column is monotonically non-decreasing: {is_monotone}')\n"
            "\n"
            "# Check min/max per group looks reasonable\n"
            "print('\\nSeason range sanity:')\n"
            "print(f'  Min season: {df[\"season\"].min()}')\n"
            "print(f'  Max season: {df[\"season\"].max()}')\n"
            "print(f'  Unique seasons: {sorted(df[\"season\"].unique())}')"
        ),

        nbformat.v4.new_markdown_cell("## 4. H2H win-pct null rate by season era"),

        nbformat.v4.new_code_cell(
            "if 'H2H_win_pct' in df.columns:\n"
            "    h2h_null = df.groupby('season')['H2H_win_pct'].apply(lambda x: x.isnull().mean())\n"
            "    print('H2H_win_pct null rate by season (first 15):')\n"
            "    print(h2h_null.head(15).to_string())\n"
            "\n"
            "    # Expectation: null only before 1996\n"
            "    pre96_null = h2h_null[h2h_null.index < 1996].mean()\n"
            "    post96_null = h2h_null[h2h_null.index >= 1996].mean()\n"
            "    print(f'\\nPre-1996 avg null rate: {pre96_null:.2f}')\n"
            "    print(f'Post-1996 avg null rate: {post96_null:.2f}')\n"
            "\n"
            "    fig, ax = plt.subplots(figsize=(12, 4))\n"
            "    ax.bar(h2h_null.index, h2h_null.values, color='steelblue')\n"
            "    ax.axvline(1996, color='red', linestyle='--', label='1996 (nba.com API start)')\n"
            "    ax.set_title('H2H_win_pct Null Rate by Season')\n"
            "    ax.set_ylabel('Null fraction')\n"
            "    ax.set_xlabel('Season')\n"
            "    ax.legend()\n"
            "    plt.tight_layout()\n"
            "    plt.show()\n"
            "else:\n"
            "    print('H2H_win_pct not in dataset — skipping')"
        ),

        nbformat.v4.new_markdown_cell("## 5. Era normalization check — `delta_NRtg` by era"),

        nbformat.v4.new_code_cell(
            "if 'delta_NRtg' in df.columns and '_era_label' not in df.columns:\n"
            "    era_cols_present = [c for c in df.columns if c.startswith('era_')]\n"
            "    era_map = {\n"
            "        'era_showtime': 'Showtime/Physical',\n"
            "        'era_defensive': 'Defensive Era',\n"
            "        'era_transition': 'Transition Era',\n"
            "        'era_analytics': 'Analytics/3-and-D',\n"
            "    }\n"
            "    def get_era(row):\n"
            "        for c in era_cols_present:\n"
            "            if row.get(c, 0) == 1:\n"
            "                return era_map.get(c, c)\n"
            "        return 'Unknown'\n"
            "    df['_era_label'] = df.apply(get_era, axis=1)\n"
            "\n"
            "if 'delta_NRtg' in df.columns:\n"
            "    era_nrtg = df.groupby('_era_label', observed=True)['delta_NRtg'].describe()[['mean', 'std', '50%']]\n"
            "    print('delta_NRtg summary by era (era normalization check):')\n"
            "    display(era_nrtg.round(3))\n"
            "\n"
            "    fig, ax = plt.subplots(figsize=(10, 4))\n"
            "    groups = [df[df['_era_label'] == era]['delta_NRtg'].dropna()\n"
            "              for era in df['_era_label'].unique()]\n"
            "    labels = list(df['_era_label'].unique())\n"
            "    ax.boxplot(groups, labels=labels, patch_artist=True,\n"
            "               boxprops=dict(facecolor='steelblue', alpha=0.5))\n"
            "    ax.axhline(0, color='red', linestyle='--', label='Zero (equal teams)')\n"
            "    ax.set_title('delta_NRtg Distribution by Era (Era Normalization Check)')\n"
            "    ax.set_ylabel('delta_NRtg')\n"
            "    plt.xticks(rotation=20, ha='right')\n"
            "    ax.legend()\n"
            "    plt.tight_layout()\n"
            "    plt.show()\n"
            "else:\n"
            "    print('delta_NRtg not found')"
        ),
    ]
    return write_nb("01_feature_validation.ipynb", cells)


# ===========================================================================
# 02_model_comparison.ipynb
# ===========================================================================
def build_02():
    cells = [
        nbformat.v4.new_markdown_cell("# 02 — Model Comparison\n\nCompare 7 ablation models (A–G) across accuracy, pool expected points, and upset recall/precision."),

        nbformat.v4.new_code_cell(
            "import sys, warnings\n"
            "sys.path.insert(0, '../src')\n"
            "warnings.filterwarnings('ignore')\n"
            "\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "import matplotlib.patches as mpatches\n"
            "import seaborn as sns\n"
            "\n"
            "sns.set_theme(style='whitegrid', font_scale=1.1)\n"
            "\n"
            "abl = pd.read_csv('../reports/model_ablation.csv')\n"
            "print(f'Ablation results: {abl.shape[0]} rows × {abl.shape[1]} cols')\n"
            "print(f'Models: {sorted(abl[\"model\"].unique())}')\n"
            "print(f'Folds: {abl[\"fold\"].nunique()}')"
        ),

        nbformat.v4.new_markdown_cell("## 1. Summary statistics per model"),

        nbformat.v4.new_code_cell(
            "summary = abl.groupby('model').agg(\n"
            "    accuracy_mean=('accuracy', 'mean'),\n"
            "    accuracy_std=('accuracy', 'std'),\n"
            "    naive_accuracy_mean=('naive_accuracy', 'mean'),\n"
            "    accuracy_vs_naive_mean=('accuracy_vs_naive', 'mean'),\n"
            "    log_loss_mean=('log_loss', 'mean'),\n"
            "    brier_mean=('brier_score', 'mean'),\n"
            "    ece_mean=('ece', 'mean'),\n"
            "    upset_recall_mean=('upset_recall', 'mean'),\n"
            "    upset_precision_mean=('upset_precision', 'mean'),\n"
            "    pool_pts_mean=('pool_expected_points', 'mean'),\n"
            "    pool_pts_std=('pool_expected_points', 'std'),\n"
            ").round(4)\n"
            "print('Model summary (mean across all folds):')\n"
            "display(summary)"
        ),

        nbformat.v4.new_markdown_cell("## 2. Bar chart — mean accuracy vs naive"),

        nbformat.v4.new_code_cell(
            "model_order = sorted(abl['model'].unique())\n"
            "colors = ['gold' if m == 'D_lgbm' else 'steelblue' for m in model_order]\n"
            "\n"
            "acc_means = summary.loc[model_order, 'accuracy_mean']\n"
            "naive_mean = summary.loc[model_order, 'naive_accuracy_mean']\n"
            "\n"
            "x = np.arange(len(model_order))\n"
            "width = 0.35\n"
            "\n"
            "fig, ax = plt.subplots(figsize=(12, 5))\n"
            "bars1 = ax.bar(x - width/2, acc_means.values, width, label='Model accuracy',\n"
            "               color=colors, edgecolor='black', linewidth=0.5)\n"
            "bars2 = ax.bar(x + width/2, naive_mean.values, width, label='Naive accuracy',\n"
            "               color='lightgray', edgecolor='black', linewidth=0.5)\n"
            "ax.bar_label(bars1, fmt='%.3f', padding=2, fontsize=8)\n"
            "ax.bar_label(bars2, fmt='%.3f', padding=2, fontsize=8)\n"
            "ax.set_xticks(x)\n"
            "ax.set_xticklabels(model_order, rotation=15)\n"
            "ax.set_ylabel('Accuracy')\n"
            "ax.set_title('Mean Accuracy vs Naive Baseline by Model (D_lgbm = gold)')\n"
            "ax.legend()\n"
            "ax.set_ylim(0.5, 0.95)\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),

        nbformat.v4.new_markdown_cell("## 3. Bar chart — mean pool expected points"),

        nbformat.v4.new_code_cell(
            "pool_means = summary.loc[model_order, 'pool_pts_mean']\n"
            "\n"
            "fig, ax = plt.subplots(figsize=(10, 5))\n"
            "bars = ax.bar(model_order, pool_means.values, color=colors, edgecolor='black', linewidth=0.5)\n"
            "ax.bar_label(bars, fmt='%.1f', padding=2)\n"
            "ax.set_ylabel('Mean Pool Expected Points')\n"
            "ax.set_title('Mean Pool Expected Points by Model (D_lgbm = gold)')\n"
            "plt.xticks(rotation=15)\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),

        nbformat.v4.new_markdown_cell("## 4. Scatter — upset recall vs upset precision"),

        nbformat.v4.new_code_cell(
            "ur = summary.loc[model_order, 'upset_recall_mean']\n"
            "up = summary.loc[model_order, 'upset_precision_mean']\n"
            "\n"
            "fig, ax = plt.subplots(figsize=(8, 6))\n"
            "for m, rec, prec, c in zip(model_order, ur.values, up.values, colors):\n"
            "    ax.scatter(rec, prec, s=180, c=c, edgecolors='black', linewidth=0.8, zorder=3)\n"
            "    ax.annotate(m, (rec, prec), textcoords='offset points', xytext=(6, 4), fontsize=9)\n"
            "\n"
            "ax.set_xlabel('Upset Recall (fraction of upsets correctly predicted)')\n"
            "ax.set_ylabel('Upset Precision (of upset predictions, fraction correct)')\n"
            "ax.set_title('Upset Recall vs Precision per Model\\n(D_lgbm = gold)')\n"
            "ax.set_xlim(-0.05, 1.05)\n"
            "ax.set_ylim(-0.05, 1.05)\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),

        nbformat.v4.new_markdown_cell("## 5. D_lgbm fold-by-fold accuracy variance"),

        nbformat.v4.new_code_cell(
            "d_folds = abl[abl['model'] == 'D_lgbm'].sort_values('fold')\n"
            "\n"
            "fig, ax = plt.subplots(figsize=(12, 4))\n"
            "ax.plot(d_folds['test_season'], d_folds['accuracy'], 'o-', label='D_lgbm accuracy',\n"
            "        color='gold', markeredgecolor='black', markersize=8)\n"
            "ax.plot(d_folds['test_season'], d_folds['naive_accuracy'], 's--', label='Naive accuracy',\n"
            "        color='gray', markersize=7)\n"
            "ax.fill_between(d_folds['test_season'],\n"
            "                d_folds['accuracy'] - 0.02, d_folds['accuracy'] + 0.02,\n"
            "                alpha=0.15, color='gold')\n"
            "ax.set_xlabel('Test Season')\n"
            "ax.set_ylabel('Accuracy')\n"
            "ax.set_title('D_lgbm Fold-by-Fold Accuracy (walk-forward CV)')\n"
            "ax.legend()\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
            "\n"
            "print('D_lgbm accuracy statistics:')\n"
            "print(d_folds[['test_season', 'accuracy', 'naive_accuracy', 'accuracy_vs_naive',\n"
            "                'upset_recall', 'upset_precision', 'pool_expected_points']].to_string(index=False))"
        ),
    ]
    return write_nb("02_model_comparison.ipynb", cells)


# ===========================================================================
# 03_calibration_analysis.ipynb
# ===========================================================================
def build_03():
    cells = [
        nbformat.v4.new_markdown_cell("# 03 — Calibration Analysis\n\nReliability diagrams, ECE before/after temperature scaling, and temperature distribution across CV folds for D_lgbm."),

        nbformat.v4.new_code_cell(
            "import sys, warnings\n"
            "sys.path.insert(0, '../src')\n"
            "warnings.filterwarnings('ignore')\n"
            "\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "\n"
            "from nba_predictor_v2.config import cfg\n"
            "from nba_predictor_v2.models.lgbm_winner import LGBMWinnerModel\n"
            "from nba_predictor_v2.models.calibration import compute_ece, apply_temperature, fit_temperature\n"
            "from nba_predictor_v2.evaluation.cv_strategy import playoff_season_cv_splits\n"
            "\n"
            "sns.set_theme(style='whitegrid', font_scale=1.1)\n"
            "\n"
            "df = pd.read_parquet('../data/processed/series_dataset.parquet')\n"
            "print(f'Dataset: {df.shape}')"
        ),

        nbformat.v4.new_markdown_cell("## 1. Walk-forward CV — collect y_true, y_prob, temperature per fold"),

        nbformat.v4.new_code_cell(
            "min_train = cfg['modeling'].get('min_train_seasons', 10)\n"
            "splits = playoff_season_cv_splits(df, min_train_seasons=min_train)\n"
            "print(f'Number of CV folds: {len(splits)}')\n"
            "\n"
            "all_y_true, all_y_prob_cal, all_y_prob_raw = [], [], []\n"
            "temperatures = []\n"
            "fold_seasons = []\n"
            "\n"
            "for fold_idx, (train_idx, test_idx) in enumerate(splits):\n"
            "    train_df = df.loc[train_idx]\n"
            "    test_df = df.loc[test_idx]\n"
            "    test_season = int(test_df['season'].iloc[0])\n"
            "\n"
            "    model = LGBMWinnerModel(cfg)\n"
            "    model.fit(train_df)\n"
            "\n"
            "    y_true = test_df['higher_seed_wins'].values\n"
            "    y_prob_cal = model.predict_proba(test_df)[:, 1]  # calibrated\n"
            "\n"
            "    # Raw (uncalibrated) probs from the base LGB model\n"
            "    X_test = test_df[model.feature_cols].fillna(model._train_median)\n"
            "    y_prob_raw = model.model.predict_proba(X_test)[:, 1]\n"
            "\n"
            "    all_y_true.extend(y_true.tolist())\n"
            "    all_y_prob_cal.extend(y_prob_cal.tolist())\n"
            "    all_y_prob_raw.extend(y_prob_raw.tolist())\n"
            "    temperatures.append(model.temperature)\n"
            "    fold_seasons.append(test_season)\n"
            "    print(f'  Fold {fold_idx} (season={test_season}): T={model.temperature:.3f}, '\n"
            "          f'ECE_cal={compute_ece(y_true, y_prob_cal):.3f}')\n"
            "\n"
            "all_y_true = np.array(all_y_true)\n"
            "all_y_prob_cal = np.array(all_y_prob_cal)\n"
            "all_y_prob_raw = np.array(all_y_prob_raw)\n"
            "print(f'\\nTotal test samples pooled: {len(all_y_true)}')"
        ),

        nbformat.v4.new_markdown_cell("## 2. Reliability diagram (calibration curve)"),

        nbformat.v4.new_code_cell(
            "def reliability_diagram(y_true, y_prob, n_bins=10, label='model', color='steelblue', ax=None):\n"
            "    if ax is None:\n"
            "        _, ax = plt.subplots(figsize=(7, 6))\n"
            "    bins = np.linspace(0, 1, n_bins + 1)\n"
            "    mean_pred, frac_pos, bin_counts = [], [], []\n"
            "    for lo, hi in zip(bins[:-1], bins[1:]):\n"
            "        mask = (y_prob >= lo) & (y_prob < hi) if hi < 1.0 else (y_prob >= lo) & (y_prob <= hi)\n"
            "        if mask.sum() == 0:\n"
            "            continue\n"
            "        mean_pred.append(y_prob[mask].mean())\n"
            "        frac_pos.append(y_true[mask].mean())\n"
            "        bin_counts.append(mask.sum())\n"
            "    ax.plot(mean_pred, frac_pos, 'o-', label=label, color=color, markersize=8)\n"
            "    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect calibration')\n"
            "    return ax\n"
            "\n"
            "fig, ax = plt.subplots(figsize=(8, 7))\n"
            "reliability_diagram(all_y_true, all_y_prob_raw, label='D_lgbm raw (uncalibrated)',\n"
            "                    color='tomato', ax=ax)\n"
            "reliability_diagram(all_y_true, all_y_prob_cal, label='D_lgbm calibrated',\n"
            "                    color='steelblue', ax=ax)\n"
            "\n"
            "# Naive 0.75 reference line\n"
            "ax.axvline(0.75, color='green', linestyle=':', alpha=0.6, label='Naive p=0.75')\n"
            "\n"
            "ax.set_xlabel('Mean Predicted Probability')\n"
            "ax.set_ylabel('Fraction of Positives (actual win rate)')\n"
            "ax.set_title('Reliability Diagram — D_lgbm (pooled OOF across all CV folds)')\n"
            "ax.legend()\n"
            "ax.set_xlim(-0.02, 1.02)\n"
            "ax.set_ylim(-0.02, 1.02)\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),

        nbformat.v4.new_markdown_cell("## 3. ECE before vs after temperature scaling"),

        nbformat.v4.new_code_cell(
            "ece_raw = compute_ece(all_y_true, all_y_prob_raw)\n"
            "ece_cal = compute_ece(all_y_true, all_y_prob_cal)\n"
            "\n"
            "print(f'ECE (raw, no temperature scaling): {ece_raw:.4f}')\n"
            "print(f'ECE (calibrated, with temperature): {ece_cal:.4f}')\n"
            "print(f'ECE improvement: {ece_raw - ece_cal:.4f} ({(ece_raw - ece_cal)/ece_raw*100:.1f}% reduction)')\n"
            "\n"
            "# Naive comparison: always predict 0.75\n"
            "naive_probs = np.full(len(all_y_true), 0.75)\n"
            "ece_naive = compute_ece(all_y_true, naive_probs)\n"
            "print(f'ECE (naive p=0.75 reference): {ece_naive:.4f}')\n"
            "\n"
            "fig, ax = plt.subplots(figsize=(7, 4))\n"
            "labels = ['Raw (no temp)', 'Calibrated (temp)', 'Naive p=0.75']\n"
            "values = [ece_raw, ece_cal, ece_naive]\n"
            "colors = ['tomato', 'steelblue', 'gray']\n"
            "bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=0.6)\n"
            "ax.bar_label(bars, fmt='%.4f', padding=3)\n"
            "ax.set_ylabel('Expected Calibration Error (lower is better)')\n"
            "ax.set_title('ECE Comparison: Raw vs Calibrated vs Naive')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),

        nbformat.v4.new_markdown_cell("## 4. Temperature T distribution across folds"),

        nbformat.v4.new_code_cell(
            "temps = np.array(temperatures)\n"
            "seasons_arr = np.array(fold_seasons)\n"
            "\n"
            "print(f'Temperature across folds:')\n"
            "print(f'  Mean: {temps.mean():.3f}')\n"
            "print(f'  Std: {temps.std():.3f}')\n"
            "print(f'  Min: {temps.min():.3f}')\n"
            "print(f'  Max: {temps.max():.3f}')\n"
            "\n"
            "fig, axes = plt.subplots(1, 2, figsize=(13, 4))\n"
            "\n"
            "# Histogram\n"
            "axes[0].hist(temps, bins=10, color='steelblue', edgecolor='black')\n"
            "axes[0].axvline(1.0, color='red', linestyle='--', label='T=1 (no scaling)')\n"
            "axes[0].axvline(temps.mean(), color='green', linestyle=':', label=f'Mean={temps.mean():.2f}')\n"
            "axes[0].set_xlabel('Temperature T')\n"
            "axes[0].set_ylabel('Count')\n"
            "axes[0].set_title('Temperature Distribution Across CV Folds')\n"
            "axes[0].legend()\n"
            "\n"
            "# T over time\n"
            "axes[1].plot(seasons_arr, temps, 'o-', color='steelblue', markersize=7)\n"
            "axes[1].axhline(1.0, color='red', linestyle='--', label='T=1')\n"
            "axes[1].set_xlabel('Test Season')\n"
            "axes[1].set_ylabel('Temperature T')\n"
            "axes[1].set_title('Temperature T by Test Season')\n"
            "axes[1].legend()\n"
            "\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
    ]
    return write_nb("03_calibration_analysis.ipynb", cells)


# ===========================================================================
# 04_upset_analysis.ipynb
# ===========================================================================
def build_04():
    cells = [
        nbformat.v4.new_markdown_cell("# 04 — Upset Analysis\n\nHistorical upset rates by seed matchup, feature correlates of upsets, correct upset predictions by D_lgbm, and operating point tradeoffs."),

        nbformat.v4.new_code_cell(
            "import sys, warnings\n"
            "sys.path.insert(0, '../src')\n"
            "warnings.filterwarnings('ignore')\n"
            "\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "\n"
            "from nba_predictor_v2.config import cfg\n"
            "from nba_predictor_v2.models.lgbm_winner import LGBMWinnerModel\n"
            "from nba_predictor_v2.evaluation.cv_strategy import playoff_season_cv_splits\n"
            "\n"
            "sns.set_theme(style='whitegrid', font_scale=1.1)\n"
            "\n"
            "df = pd.read_parquet('../data/processed/series_dataset.parquet')\n"
            "print(f'Dataset: {df.shape}')"
        ),

        nbformat.v4.new_markdown_cell("## 1. Upset rate by seed matchup"),

        nbformat.v4.new_code_cell(
            "upset_col = 'upset'  # derive if not present\n"
            "df['_upset'] = (df['higher_seed_wins'] == 0).astype(int)\n"
            "\n"
            "if 'seed_matchup' in df.columns:\n"
            "    matchup_col = 'seed_matchup'\n"
            "elif 'higher_seed' in df.columns and 'lower_seed' in df.columns:\n"
            "    df['_matchup'] = df['higher_seed'].astype(str) + 'v' + df['lower_seed'].astype(str)\n"
            "    matchup_col = '_matchup'\n"
            "else:\n"
            "    matchup_col = None\n"
            "\n"
            "if matchup_col:\n"
            "    matchup_upsets = df.groupby(matchup_col)['_upset'].agg(['mean', 'sum', 'count'])\n"
            "    matchup_upsets.columns = ['upset_rate', 'n_upsets', 'n_series']\n"
            "    matchup_upsets = matchup_upsets.sort_values('upset_rate', ascending=False)\n"
            "    print('Upset rate by seed matchup (sorted highest to lowest):')\n"
            "    display(matchup_upsets.round(3))\n"
            "\n"
            "    fig, ax = plt.subplots(figsize=(10, 4))\n"
            "    colors = sns.color_palette('Reds_r', len(matchup_upsets))\n"
            "    bars = ax.bar(matchup_upsets.index.astype(str), matchup_upsets['upset_rate'], color=colors)\n"
            "    ax.bar_label(bars, fmt='%.2f', padding=2, fontsize=9)\n"
            "    ax.set_title('Historical Upset Rate by Seed Matchup')\n"
            "    ax.set_ylabel('Upset Rate (1 - higher_seed_wins)')\n"
            "    ax.set_xlabel('Seed Matchup')\n"
            "    ax.set_ylim(0, 0.6)\n"
            "    plt.tight_layout()\n"
            "    plt.show()\n"
            "else:\n"
            "    overall_upset = df['_upset'].mean()\n"
            "    print(f'No matchup column found. Overall upset rate: {overall_upset:.3f}')"
        ),

        nbformat.v4.new_markdown_cell("## 2. Feature correlations with upsets"),

        nbformat.v4.new_code_cell(
            "from scipy.stats import pointbiserialr\n"
            "\n"
            "numeric_cols = df.select_dtypes(include='number').columns.tolist()\n"
            "exclude = ['higher_seed_wins', '_upset', 'season', 'series_length',\n"
            "           'higher_seed', 'lower_seed', 'series_round']\n"
            "feat_cols = [c for c in numeric_cols if c not in exclude]\n"
            "\n"
            "upset_corr = []\n"
            "for col in feat_cols:\n"
            "    valid = df[[col, '_upset']].dropna()\n"
            "    if len(valid) < 20 or valid[col].nunique() < 2:\n"
            "        continue\n"
            "    r, p = pointbiserialr(valid['_upset'], valid[col])\n"
            "    upset_corr.append({'feature': col, 'corr_with_upset': r,\n"
            "                       'abs_corr': abs(r), 'p_value': p})\n"
            "\n"
            "upset_corr_df = pd.DataFrame(upset_corr).sort_values('abs_corr', ascending=False).reset_index(drop=True)\n"
            "print('Top 15 features by |correlation| with upsets:')\n"
            "display(upset_corr_df.head(15)[['feature', 'corr_with_upset', 'abs_corr', 'p_value']].round(4))\n"
            "\n"
            "top15 = upset_corr_df.head(15)\n"
            "colors = ['tomato' if c > 0 else 'steelblue' for c in top15['corr_with_upset']]\n"
            "\n"
            "fig, ax = plt.subplots(figsize=(10, 6))\n"
            "ax.barh(top15['feature'][::-1], top15['corr_with_upset'][::-1], color=colors[::-1])\n"
            "ax.axvline(0, color='black', linewidth=0.8)\n"
            "ax.set_xlabel('Point-Biserial Correlation with Upset (=1)')\n"
            "ax.set_title('Top 15 Features Correlating with Upsets')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),

        nbformat.v4.new_markdown_cell("## 3. D_lgbm correctly predicted upsets — key features"),

        nbformat.v4.new_code_cell(
            "min_train = cfg['modeling'].get('min_train_seasons', 10)\n"
            "splits = playoff_season_cv_splits(df, min_train_seasons=min_train)\n"
            "\n"
            "correct_upset_rows = []\n"
            "wrong_upset_rows = []\n"
            "all_rows_with_pred = []\n"
            "\n"
            "for fold_idx, (train_idx, test_idx) in enumerate(splits):\n"
            "    train_df = df.loc[train_idx]\n"
            "    test_df = df.loc[test_idx].copy()\n"
            "\n"
            "    model = LGBMWinnerModel(cfg)\n"
            "    model.fit(train_df)\n"
            "\n"
            "    test_df['_y_pred'] = model.predict(test_df)\n"
            "    test_df['_y_prob'] = model.predict_proba(test_df)[:, 1]\n"
            "    test_df['_fold'] = fold_idx\n"
            "\n"
            "    # Correctly predicted upsets: model said 0 AND actual was 0\n"
            "    correct_mask = (test_df['_y_pred'] == 0) & (test_df['higher_seed_wins'] == 0)\n"
            "    wrong_mask = (test_df['_y_pred'] == 1) & (test_df['higher_seed_wins'] == 0)\n"
            "\n"
            "    correct_upset_rows.append(test_df[correct_mask])\n"
            "    wrong_upset_rows.append(test_df[wrong_mask])\n"
            "    all_rows_with_pred.append(test_df)\n"
            "\n"
            "correct_upsets = pd.concat(correct_upset_rows, ignore_index=True)\n"
            "wrong_upsets = pd.concat(wrong_upset_rows, ignore_index=True)\n"
            "all_preds = pd.concat(all_rows_with_pred, ignore_index=True)\n"
            "\n"
            "print(f'Total test series across all folds: {len(all_preds)}')\n"
            "print(f'Total actual upsets: {(all_preds[\"higher_seed_wins\"] == 0).sum()}')\n"
            "print(f'Correctly predicted upsets: {len(correct_upsets)}')\n"
            "print(f'Missed upsets (predicted higher seed wins): {len(wrong_upsets)}')"
        ),

        nbformat.v4.new_code_cell(
            "# Compare feature values for correctly predicted vs missed upsets\n"
            "key_features = [\n"
            "    c for c in ['delta_NRtg', 'delta_Win_pct', 'delta_VORP', 'delta_BPM',\n"
            "                 'delta_SRS', 'delta_MOV', 'delta_L10_NRtg', 'delta_L10_Win_pct']\n"
            "    if c in all_preds.columns\n"
            "]\n"
            "\n"
            "if len(correct_upsets) > 0 and len(key_features) > 0:\n"
            "    compare = pd.DataFrame({\n"
            "        'Correctly predicted upsets (n=' + str(len(correct_upsets)) + ')': correct_upsets[key_features].mean(),\n"
            "        'Missed upsets (n=' + str(len(wrong_upsets)) + ')': wrong_upsets[key_features].mean() if len(wrong_upsets) > 0 else np.nan,\n"
            "    })\n"
            "    print('Mean feature values for correctly predicted vs missed upsets:')\n"
            "    display(compare.round(4))\n"
            "\n"
            "    if len(correct_upsets) >= 2 and len(wrong_upsets) >= 2:\n"
            "        n_cols = 2\n"
            "        n_rows = int(np.ceil(len(key_features) / n_cols))\n"
            "        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, n_rows * 3))\n"
            "        axes = axes.flatten()\n"
            "        for i, feat in enumerate(key_features):\n"
            "            ax = axes[i]\n"
            "            ax.hist(correct_upsets[feat].dropna(), alpha=0.6, label='Correct upset pred', color='green', density=True)\n"
            "            ax.hist(wrong_upsets[feat].dropna(), alpha=0.6, label='Missed upset', color='red', density=True)\n"
            "            ax.set_title(feat, fontsize=9)\n"
            "            if i == 0:\n"
            "                ax.legend(fontsize=8)\n"
            "        for j in range(i + 1, len(axes)):\n"
            "            axes[j].set_visible(False)\n"
            "        fig.suptitle('Feature Distributions: Correctly Predicted vs Missed Upsets', fontsize=13)\n"
            "        plt.tight_layout()\n"
            "        plt.show()\n"
            "else:\n"
            "    print('Not enough correctly predicted upsets for comparison')"
        ),

        nbformat.v4.new_markdown_cell("## 4. Operating point tradeoff — upset recall vs accuracy"),

        nbformat.v4.new_code_cell(
            "op_grid = pd.read_csv('../reports/operating_point_grid.csv')\n"
            "print(f'Operating point grid: {op_grid.shape}')\n"
            "display(op_grid.head(10).round(4))"
        ),

        nbformat.v4.new_code_cell(
            "temps_in_grid = sorted(op_grid['prob_temperature'].unique())\n"
            "palette = sns.color_palette('tab10', len(temps_in_grid))\n"
            "temp_colors = {t: c for t, c in zip(temps_in_grid, palette)}\n"
            "\n"
            "fig, ax = plt.subplots(figsize=(10, 6))\n"
            "for temp in temps_in_grid:\n"
            "    sub = op_grid[op_grid['prob_temperature'] == temp].sort_values('upset_recall')\n"
            "    ax.plot(sub['upset_recall'], sub['accuracy'], 'o-',\n"
            "            color=temp_colors[temp], label=f'T={temp}', markersize=8)\n"
            "    for _, row in sub.iterrows():\n"
            "        ax.annotate(f\"thr={row['upset_threshold']:.2f}\",\n"
            "                    (row['upset_recall'], row['accuracy']),\n"
            "                    textcoords='offset points', xytext=(4, 3), fontsize=7, alpha=0.8)\n"
            "\n"
            "# Mark the best point (highest pool_expected_points)\n"
            "best_row = op_grid.loc[op_grid['pool_expected_points'].idxmax()]\n"
            "ax.scatter(best_row['upset_recall'], best_row['accuracy'],\n"
            "           s=250, marker='*', c='gold', edgecolors='black', zorder=5,\n"
            "           label=f'Best pool pts (T={best_row[\"prob_temperature\"]}, thr={best_row[\"upset_threshold\"]})')\n"
            "\n"
            "ax.set_xlabel('Upset Recall')\n"
            "ax.set_ylabel('Accuracy')\n"
            "ax.set_title('Upset Recall vs Accuracy Across Operating Points\\n(star = best pool expected points)')\n"
            "ax.legend(loc='upper right', fontsize=9)\n"
            "plt.tight_layout()\n"
            "plt.show()\n"
            "\n"
            "print(f'\\nBest operating point:')\n"
            "print(best_row[['upset_threshold', 'prob_temperature', 'accuracy',\n"
            "                'upset_recall', 'upset_precision', 'pool_expected_points']].to_string())"
        ),
    ]
    return write_nb("04_upset_analysis.ipynb", cells)


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    print("Building notebooks 00–04 ...")
    build_00()
    build_01()
    build_02()
    build_03()
    build_04()
    print("\nAll notebooks written successfully.")
