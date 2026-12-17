import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

folds = [f"../output/fold_{i}.tsv" for i in range(1, 6)]
out_dir = "../output/"

# ---- Same style as the other thesis plots (plot_style.py) ----
sns.set_theme(style='whitegrid')
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'Liberation Serif',
                   'Nimbus Roman', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'axes.titlesize': 20,
    'axes.titlepad': 18,
    'axes.labelsize': 17,
    'axes.labelpad': 10,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'axes.edgecolor': '0.8',
    'grid.color': '0.88',
    'grid.linestyle': ':',
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})
# Blues without the near-white start
BLUES = LinearSegmentedColormap.from_list(
    'Blues_trunc', plt.get_cmap('Blues')(np.linspace(0.30, 0.95, 256)))

# 'std' is the pandas sample standard deviation (ddof=1, divides by n-1),
# not the population one of np.std (ddof=0, divides by n)
STATS = ['max', 'min', 'mean', 'median', 'std']

rows = []
ddg_frames = []
ala_frames = []

for i in range(5):
    label = f"Fold {i + 1}"
    df = pd.read_csv(folds[i], sep='\t')
    ala = df[df['PDB_mut'].str[-1] == 'A']

    row = {'Fold': i + 1,
           'Destabilizing': (df.DDG_avg < 0).sum(),
           'Stabilizing': (df.DDG_avg >= 0).sum(),
           'Destabilizing_A': (ala.DDG_avg < 0).sum(),
           'Stabilizing_A': (ala.DDG_avg >= 0).sum()}
    # DDG_max, DDG_min, ... for all mutations, DDG_max_A, ... for X -> Ala
    for stat in STATS:
        row[f'DDG_{stat}'] = df['DDG_avg'].agg(stat)
    for stat in STATS:
        row[f'DDG_{stat}_A'] = ala['DDG_avg'].agg(stat)
    rows.append(row)

    ddg_frames.append(pd.DataFrame({'Fold': label, 'DDG': df['DDG_avg']}))
    ala_frames.append(pd.DataFrame({'Fold': label, 'DDG': ala['DDG_avg']}))

pd.DataFrame(rows).round(3).to_csv(out_dir + 'ddg_info_counts.tsv',
                                   sep='\t', index=False)

# ---- Violin plots: one figure for all mutations, one for X -> Ala ----
order = [f"Fold {i}" for i in range(1, 6)]

# Same y limits for both plots: absolute min/max of the whole dataset
all_ddg = pd.concat(ddg_frames)['DDG']
ylim = (all_ddg.min() - 0.5, all_ddg.max() + 0.5)

plots = [(ddg_frames, 'ΔΔG distrubution per fold', 'ddg.png'),
         (ala_frames, 'ΔΔG distrubution per fold (mutations to alanine)', 'ddg_ala.png')]

for frames, title, fname in plots:
    data = pd.concat(frames, ignore_index=True).dropna()

    # Color intensity proportional to the number of SRVs in each fold
    # (min-max scaled within this plot: largest fold = darkest blue)
    n_srv = data['Fold'].value_counts().reindex(order)
    span = n_srv.max() - n_srv.min()
    scaled = (n_srv - n_srv.min()) / span if span > 0 else n_srv * 0 + 1
    palette = {f: BLUES(scaled[f]) for f in order}

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.violinplot(data=data, x='Fold', y='DDG', hue='Fold', order=order,
                   hue_order=order, palette=palette, legend=False,
                   cut=0, saturation=1, linewidth=0.8, ax=ax)
    ax.axhline(0, color='0.6', linewidth=0.8, linestyle='--', zorder=0)
    ax.set_ylim(ylim)
    ax.grid(axis='x', visible=False)

    # Tick labels: fold name and, below it, its ΔΔG range (min to max)
    ranges = data.groupby('Fold')['DDG'].agg(['min', 'max'])
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{f}\n({ranges.loc[f, 'min']:.2f} to "
                        f"{ranges.loc[f, 'max']:.2f})\n[kcal/mol]"
                        for f in order])

    # Legend: colored square, fold name, number of SRVs
    handles = [Patch(facecolor=palette[f], edgecolor='0.2', linewidth=0.8,
                     label=f"{f}: {n_srv[f]} SRVs") for f in order]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1),
              frameon=False, fontsize=13)

    ax.set_title(title)
    ax.set_xlabel('')
    ax.set_ylabel('ΔΔG\n[kcal/mol]')

    fig.savefig(out_dir + fname)
    plt.close(fig)