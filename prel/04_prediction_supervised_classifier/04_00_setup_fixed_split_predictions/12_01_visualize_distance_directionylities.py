"""Visualisation of 12_00 (AD effects vs aging effects - voxel-level directionality).

Needs: COMPARISON_DIR/directionality_voxel_effects.csv.gz (written by 12_00, with N_NULL_REF > 0).

Rows: feature type (OCSVM distance, GMV_mean); columns: configuration.
One dot per hotspot: x = aging effect in CN (z per decade, adj. sex),
y = AD effect (z, adj. age and sex). Grey: voxels of the null voxelsets of the same
configuration and feature type. Lower-left quadrant = AD and aging in the same direction.

Output: COMPARISON_DIR/plots/directionality_AD_vs_aging_voxellevel.pdf
"""
# %%
import matplotlib.pyplot as plt
import pandas as pd

from agingad.fixed_split_predictions import FIXEDSPLIT_DIR

COMPARISON_DIR = FIXEDSPLIT_DIR / "featureset_performance_comparison"
PLOT_DIR = COMPARISON_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

eff = pd.read_csv(COMPARISON_DIR / "directionality_voxel_effects.csv.gz",
                  dtype={"split": str, "mindist": str}, keep_default_na=False)
features = [("distances", "OCSVM distance", "#780000"), ("averageGM", "GMV_mean", "#283618")]
configs = [("50", "14"), ("50", "5"), ("35", "14"), ("35", "5")]

fig, axes = plt.subplots(2, 4, figsize=(20, 9), sharex="row", sharey="row")
for i, (feat, label, color) in enumerate(features):
    for j, (split, md) in enumerate(configs):
        ax = axes[i, j]
        d = eff[(eff.feature == feat) & (eff.split == split) & (eff.mindist == md)]
        n, h = d[d.set == "null"], d[d.set == "hotspot"]
        ax.scatter(n.aging_effect, n.AD_effect, s=3, color="grey", alpha=0.25, rasterized=True,
                label="null voxelsets")
        ax.scatter(h.aging_effect, h.AD_effect, s=14, color=color, alpha=0.8, label="age-outlier hotspots")
        ax.axhline(0, color="black", lw=0.8)
        ax.axvline(0, color="black", lw=0.8)
        conc = (((h.aging_effect < 0) == (h.AD_effect < 0)).mean() * 100)
        ax.text(0.97, 0.97, f"concordant: {conc:.0f}%", transform=ax.transAxes, ha="right", va="top")
        if i == 0:
            ax.set_title(f"Split-{split} | {md}mm", weight="bold")
        if j == 0:
            ax.set_ylabel(f"{label}\nAD effect (z, adj. age & sex)")
            ax.legend(frameon=False, loc="lower left", fontsize=8)
        if i == 1:
            ax.set_xlabel("Aging effect in CN (z per decade)")
plt.tight_layout()
fig.savefig(PLOT_DIR / "directionality_AD_vs_aging_voxellevel.pdf", bbox_inches="tight")
print(f"Saved {PLOT_DIR / 'directionality_AD_vs_aging_voxellevel.pdf'}")
