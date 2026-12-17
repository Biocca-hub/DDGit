import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


# ------------------------------------------------------------------
# stile
# ------------------------------------------------------------------
sns.set_theme(style="whitegrid",
              rc={
                  "grid.color": "lightblue",
                  "grid.linestyle": ":",
                  "grid.linewidth": 0.5,
                  "axes.grid": True
              },
              palette="viridis")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 20,
    "axes.labelsize": 25,
    "axes.titlesize": 25,
    "xtick.labelsize": 25,
    "ytick.labelsize": 25,
    "legend.fontsize": 20
})


# ------------------------------------------------------------------
# confusion matrix (orientata come lo scatter: x = Target, y = Prediction)
#
#                 Target < 0   Target >= 0
#   Pred >= 0        FP            TP
#   Pred <  0        TN            FN
# ------------------------------------------------------------------
def single_confusion(ax, df, title):

    true_pos = df.target >= 0
    pred_pos = df.prediction >= 0

    tp = int(( true_pos &  pred_pos).sum())
    fp = int((~true_pos &  pred_pos).sum())
    tn = int((~true_pos & ~pred_pos).sum())
    fn = int(( true_pos & ~pred_pos).sum())

    cm = np.array([[fp, tp],
                   [tn, fn]])
    names = np.array([["FP", "TP"],
                      ["TN", "FN"]])

    total = cm.sum()
    annot = np.array([[f"{names[i, j]}\n{cm[i, j]}\n({cm[i, j] / total:.1%})"
                       for j in range(2)] for i in range(2)])

    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else 0.0

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        square=True,
        linewidths=1,
        linecolor="white",
        annot_kws={"size": 25},
        xticklabels=["Destabilizing\n(ΔΔG < 0)", "Stabilizing\n(ΔΔG ≥ 0)"],
        yticklabels=["Destabilizing\n(ΔΔG < 0)", "Stabilizing\n(ΔΔG ≥ 0)"],
        ax=ax
    )

    ax.grid(False)
    ax.set_xlabel("Target")
    ax.set_ylabel("Prediction")
    ax.tick_params(axis="y", rotation=0)
    ax.set_title(f"{title}\nMCC = {mcc:.3f}\n")

    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "mcc": mcc}


# ------------------------------------------------------------------
# scatter
# ------------------------------------------------------------------
def single_scatter(ax, df, title):

    sns.scatterplot(
        data=df,
        x="target",
        y="prediction",
        color="cornflowerblue",
        s=20,
        edgecolor="navy",
        linewidth=0.1,
        alpha=0.5,
        ax=ax)

    min_val = -12.352
    max_val = 12.352
    pad = 0.05 * (max_val - min_val)

    ax.set_xlim(min_val - pad, max_val + pad)
    ax.set_ylim(min_val - pad, max_val + pad)

    # y = x
    ax.plot([min_val - pad, max_val + pad],
            [min_val - pad, max_val + pad],
            color="orangered", linestyle="--", linewidth=1.5)

    # x = 0 e y = 0
    ax.axvline(0, color="orangered", linestyle=":", linewidth=1)
    ax.axhline(0, color="orangered", linestyle=":", linewidth=1)

    # punto medio (media target, media predizione)
    ax.scatter(df["target"].mean(),
               df["prediction"].mean(),
               marker="o", s=20, color="orangered", linewidth=1, zorder=10)

    pcc = np.corrcoef(df.target, df.prediction)[0, 1]

    ax.text(0.05, 0.95, f"PCC = {pcc:.3f}",
            transform=ax.transAxes,
            fontsize=25,
            verticalalignment="top",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="grey"))

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Target")
    ax.set_ylabel("Prediction")
    ax.set_title(title)

    return pcc


# ------------------------------------------------------------------
# figura: riga 1 = confusion matrix, riga 2 = scatter
# ------------------------------------------------------------------
splits = ["ddgit", "lobso", "loco", "stratified"]
split_names = ["Homology-aware", "LOBSO", "LOCO", "Stratified"]

fig, axes = plt.subplots(2, 4, figsize=(40, 20))

for col, (split, name) in enumerate(zip(splits, split_names)):

    df = pd.read_csv(f"../output/predictions_s8338_{split}.tsv", sep="\t")

    single_confusion(axes[0, col], df, f"{name} split")
    single_scatter(axes[1, col], df, f"{name} split\n")

fig.suptitle("Classification (ΔΔG sign) and regression performance per split\n",
             fontsize=30)

plt.tight_layout()
plt.savefig("../output/cm_scatter_all_s8338.png", dpi=600, bbox_inches="tight")
plt.close()