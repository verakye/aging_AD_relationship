"""Evaluate the (in-)dependence of the split-50 and split-35 OCSVM results.

Spatial correlations between the split-50 and the split-35 OCSVM results for all
voxels and the selected age outlier voxels.
"""


# %%
# imports

import pandas as pd
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr
import matplotlib.pyplot as plt

from agingad.logging_vn import configure_logging, logger
configure_logging()

# %%
# parameters

dataset_name = "SALD"
splits = ["35", "50"]
vox_sel_suff = "All-voxels"
top_fractions = [0.01, 0.05, 0.10]
 
# %%
# directories

project_dir = Path(__file__).resolve().parents[2]
ocsvm_results_dir = project_dir / "results" / "02_OCSVM"
# preproc_dir = results_dir / "01_preproc_derivatives"
pred_dir = ocsvm_results_dir / dataset_name
out_dir = ocsvm_results_dir / "Spatial_correlation_splits" / dataset_name
out_dir.mkdir(parents=True, exist_ok=True)

# %%
# 1) Spatial correlation of split-50 and split-35 OCSVM results for all voxels
# %%
# load stats of both splits

def load_stats(split):
    """Voxel-wise OOS stats (old vs young outlier counts) for one split."""
    split_suffix = f"split-{split}"
    fname = (
        pred_dir / vox_sel_suff / split_suffix / "merged_voxel_results"
        / f"OOS_stats_comparisons_{vox_sel_suff}_{split_suffix}.csv"
    )
    stats = pd.read_csv(fname, index_col=0)
    logger.info(f"Loaded {fname} ({len(stats)} voxels)")
    return stats

stats = {s: load_stats(s) for s in splits}

# %%
# aggregate relevant columns for correlation analysis

stats_cols_agg = pd.DataFrame({
    # get Cramer's V column for both splits
    f"V_{s}": stats[s]["cramer_v"] for s in splits
}).join(pd.DataFrame({
    # Multiply Cramer's V by direction of prop_diff column to check whether
    # the direction of the old-young difference agrees between the two splits
    # positive = more outliers in teh older group
    f"Vsigned_{s}": stats[s]["cramer_v"] * np.sign(stats[s]["prop_diff"]) for s in splits
})).join(pd.DataFrame({
    # voxels significant (FDR) in at least one split -> Does agreement hold 
    # where the actual aging effects are?
    f"p_chi2_reject_bool_sig_{s}": stats[s]["p_chi2_reject"].astype(bool) for s in splits
}))

# check for nans
n_before = len(stats_cols_agg)
stats_cols_agg = stats_cols_agg.dropna()
logger.info(
    f"Voxels in both stats_cols_agg: {len(stats_cols_agg)} (dropped {n_before - len(stats_cols_agg)} with "
    "missing values)")

# %%
# Compute correlations

def correlations(x, y):
    return {
        "spearman_rho": spearmanr(x, y)[0], "pearson_r": pearsonr(x, y)[0],
        "n_voxels": len(x)}

sig_any = (
    stats_cols_agg[f"p_chi2_reject_bool_sig_{splits[0]}"] | 
    stats_cols_agg[f"p_chi2_reject_bool_sig_{splits[1]}"]
)

corr_rows = [
    # correlate Cramer's V between splits
    {"comparison": "Cramer's V, all voxels", **correlations(
        stats_cols_agg[f"V_{splits[0]}"], stats_cols_agg[f"V_{splits[1]}"])},
    # correlate signed Cramer's V between splits
    {"comparison": "Signed Cramer's V, all voxels", **correlations(
        stats_cols_agg[f"Vsigned_{splits[0]}"], stats_cols_agg[f"Vsigned_{splits[1]}"])},
    # correlate Cramer's V between splits for voxels significant (FDR) in either split
    {"comparison": "Cramer's V, voxels significant (FDR) in either split",
     **correlations(
        stats_cols_agg[f"V_{splits[0]}"][sig_any], stats_cols_agg[f"V_{splits[1]}"][sig_any])},
]

corr_df = pd.DataFrame(corr_rows)
logger.info(f"Correlations aggregated columns:\n{corr_df.round(3)}")

# %%
# descriptives per split

descr = pd.DataFrame({
    f"split-{s}": {
        "mean_V": stats_cols_agg[f"V_{s}"].mean(),
        "median_V": stats_cols_agg[f"V_{s}"].median(),
        "std_V": stats_cols_agg[f"V_{s}"].std(),
        "n_sig_fdr": int(stats_cols_agg[f"p_chi2_reject_bool_sig_{s}"].sum()),
        "mean_pct_more_outliers_in_old": 100 * (stats_cols_agg[f"Vsigned_{s}"] > 0).mean(),
    } for s in splits
}).T
logger.info(f"Descriptives aggregated columns:\n{descr.round(3)}")

# %%
# 2) overlap of top-ranked voxels

top_rows = []
for frac in top_fractions:
    k = int(round(frac * len(stats_cols_agg)))
    top35 = set(stats_cols_agg[f"V_{splits[0]}"].nlargest(k).index)
    top50 = set(stats_cols_agg[f"V_{splits[1]}"].nlargest(k).index)
    inter = len(top35 & top50)
    top_rows.append({
        "top_fraction": frac,
        "k_voxels": k,
        "n_shared": inter,
        "pct_shared": 100 * inter / k,
        "jaccard": inter / len(top35 | top50),
        "dice": 2 * inter / (len(top35) + len(top50)),
        "pct_shared_expected_by_chance": 100 * frac,
    })
top_df = pd.DataFrame(top_rows)
logger.info(f"Overlap of top-ranked voxels:\n{top_df.round(3)}")

# %%
# save tables from 1) and 2)

corr_df.to_csv(out_dir / "Correlations_aggregated_OOSstats_split35_vs_split50.csv", index=False)
descr.to_csv(out_dir / "Descriptives_aggregated_OOSstats_split35_vs_split50.csv")
top_df.to_csv(out_dir / "Overlap_top_voxels_splits35_split50.csv", index=False)

# %%
# Hexbin of the split-35 and split-50 Cramer's V values for all voxels

fig, ax = plt.subplots(figsize=(5, 4.5))
hb = ax.hexbin(
    stats_cols_agg[f"V_{splits[0]}"],
    stats_cols_agg[f"V_{splits[1]}"], gridsize=80, bins="log", cmap="viridis", mincnt=1)
lim = [0, max(
    stats_cols_agg[f"V_{splits[0]}"].max(),
    stats_cols_agg[f"V_{splits[1]}"].max()) * 1.02]
ax.plot(lim, lim, color="grey", ls="--", lw=1)
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_aspect("equal")
ax.set_xlabel(f"Cramér's V, split-{splits[0]}")
ax.set_ylabel(f"Cramér's V, split-{splits[1]}")
rho = corr_df.loc[0, "spearman_rho"]
ax.set_title(
    f"Voxel-wise aging effect sizes (n = {len(stats_cols_agg):,} voxels)\n"
    f"Spearman ρ = {rho:.2f}", fontsize=9)
# highlight 1% thresholds
# mark the top-1% thresholds and count voxels per quadrant
v35, v50 = stats_cols_agg[f"V_{splits[0]}"], stats_cols_agg[f"V_{splits[1]}"]
t35, t50 = v35.quantile(0.99), v50.quantile(0.99)
ax.axvline(t35, color="black", ls=":", lw=1)
ax.axhline(t50, color="black", ls=":", lw=1)
n_both = ((v35 >= t35) & (v50 >= t50)).sum()
n_only35 = ((v35 >= t35) & (v50 < t50)).sum()
n_only50 = ((v35 < t35) & (v50 >= t50)).sum()
ax.text(
    lim[1] * 0.98, lim[1] * 0.98, f"top 1% in both: {n_both}",
    ha="right", va="top", fontsize=7)
ax.text(
    lim[1] * 0.98, t50 * 0.97, f"top 1% in split-{splits[0]}: {n_only35}",
    ha="right", va="top", fontsize=7)
ax.text(
    t35 * 0.97, lim[1] * 0.98, f"top 1% in split-{splits[1]}: {n_only50}",
    ha="right", va="top", fontsize=7)

fig.colorbar(hb, ax=ax, label="Number of voxels (log)")
fig.tight_layout()

fig.savefig(out_dir / "Hexbin_correlation_CramerV_1prctTHR_split35_split50.pdf")
plt.close(fig)
logger.info(f"Saved results to {out_dir}")

# =============================================================================
# =============================================================================
# %%
# 3) overlap of the selected hotspot voxelsets (split-35 vs split-50)

from argparse import Namespace
from scipy.spatial import cKDTree

from agingad.data_selection_utils import select_voxels_supervised_classify
from agingad.data_selection_utils import get_coordinates

results_dir = project_dir / "results"
mind_dists = [14, 5]
radii_mm = 5.0
n_random = 1000
rng = np.random.default_rng(42)


def get_hotspots(split, mindist):
    """SALD-named age-outlier hotspot voxels of one configuration."""
    args = Namespace(
        mode="age_outlier",
        outsel_dataset_name=dataset_name,
        outsel_split_criteria=split,
        outsel_voxels_mind_dist=str(mindist),
        pred_dataset_name="ADNI_JD",
    )
    voxels, _ = select_voxels_supervised_classify(args, results_dir, print_dists=False)
    return list(voxels)


def nn_dist(src, ref):
    """Distance (mm) from each point in src to its nearest neighbour in ref."""
    return cKDTree(ref).query(src)[0]


mask_coords = get_coordinates(stats_cols_agg.index)  # all mask voxels, for the random baseline

overlap_rows = []
hotspot_sets = {}
hotspot_coords = {}
for mindist in mind_dists:
    sets = {s: get_hotspots(s, mindist) for s in splits}
    hotspot_sets[mindist] = sets
    coords = {s: get_coordinates(sets[s]) for s in splits}
    hotspot_coords[mindist] = coords
    a, b = splits
    n_a, n_b = len(sets[a]), len(sets[b])
    shared = len(set(sets[a]) & set(sets[b]))

    d_ab, d_ba = nn_dist(coords[a], coords[b]), nn_dist(coords[b], coords[a])

    # random baseline: split-a hotspots vs random sets of n_b mask voxels
    rand_d = np.array([
        nn_dist(coords[a], mask_coords[rng.choice(len(mask_coords), n_b, replace=False)])
        for _ in range(n_random)
    ])  # shape (n_random, n_a)

    row = {
        "mindist": mindist,
        f"n_split-{a}": n_a,
        f"n_split-{b}": n_b,
        "n_exact_shared": shared,
        "dice_exact": 2 * shared / (n_a + n_b),
        f"median_nn_dist_{a}_to_{b}_mm": np.median(d_ab),  # nn: nearest neighbor
        f"median_nn_dist_{b}_to_{a}_mm": np.median(d_ba),
        "median_nn_dist_random_mm": np.median(rand_d),
    }

    rand_pct = 100 * (rand_d <= radii_mm + 1e-6).mean(axis=1)  # per random set
    row.update({
        f"pct_{a}_within_{radii_mm:g}mm_of_{b}": 100 * (d_ab <= radii_mm + 1e-6).mean(),
        f"pct_{b}_within_{radii_mm:g}mm_of_{a}": 100 * (d_ba <= radii_mm + 1e-6).mean(),
        f"pct_within_{radii_mm:g}mm_random_mean": rand_pct.mean(),
        f"pct_within_{radii_mm:g}mm_random_95th": np.percentile(rand_pct, 95),
    })
    overlap_rows.append(row)

hotspot_overlap_df = pd.DataFrame(overlap_rows)
logger.info(f"Overlap of selected hotspots split-{splits[0]} vs split-{splits[1]}:\n"
            f"{hotspot_overlap_df.round(2).T}")
hotspot_overlap_df.to_csv(out_dir / "Overlap_selected_hotspots_split35_split50.csv", index=False)

# %%
# number of hotspos that would not have reached the selection threshold in the other split

for mindist in mind_dists:
    sets = hotspot_sets[mindist]
    vmin = {s: stats_cols_agg.loc[sets[s], f"V_{s}"].min() for s in splits}
    for a, b in [(splits[0], splits[1]), (splits[1], splits[0])]:
        below = (stats_cols_agg.loc[sets[a], f"V_{b}"] < vmin[b]).mean() * 100
        logger.info(f"mindist {mindist}: {below:.1f}% of split-{a} hotspots fall below "
                    f"the lowest selected Cramér's V of split-{b} ({vmin[b]:.2f})")
                    
# %%
# hexbin of all voxels with the selected hotspots of both splits on top
# (combines insights from caluclations 1) and 3) above)

v_a = stats_cols_agg[f"V_{splits[0]}"]
v_b = stats_cols_agg[f"V_{splits[1]}"]
lim = [0, max(v_a.max(), v_b.max()) * 1.02]
colors = {splits[0]: "#283618", splits[1]: "#780000"}

fig, axes = plt.subplots(1, len(mind_dists), figsize=(5 * len(mind_dists), 4.8), squeeze=False)
for ax, mindist in zip(axes[0], mind_dists):
    sets = hotspot_sets[mindist]
    ax.hexbin(v_a, v_b, gridsize=80, bins="log", cmap="Greys", mincnt=1, alpha=0.6)
    ax.plot(lim, lim, color="grey", ls="--", lw=1)

    # hotspots of each split
    for s in splits:
        ax.scatter(v_a.loc[sets[s]], v_b.loc[sets[s]], s=10, alpha=0.8, color=colors[s],
                   label=f"split-{s} hotspots (n={len(sets[s])})")
    # exactly shared voxels
    shared = sorted(set(sets[splits[0]]) & set(sets[splits[1]]))
    if shared:
        ax.scatter(v_a.loc[shared], v_b.loc[shared], s=40, facecolors="none",
                   edgecolors="black", lw=1, label=f"shared voxels (n={len(shared)})")

    # lowest selected Cramer's V per split
    vmin_a, vmin_b = v_a.loc[sets[splits[0]]].min(), v_b.loc[sets[splits[1]]].min()
    ax.axvline(vmin_a, color=colors[splits[0]], ls=":", lw=1)
    ax.axhline(vmin_b, color=colors[splits[1]], ls=":", lw=1)

    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel(f"Cramér's V, split-{splits[0]}")
    ax.set_ylabel(f"Cramér's V, split-{splits[1]}")
    ax.set_title(f"mindist {mindist}mm", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper left")

fig.suptitle(f"Voxel-wise aging effect sizes (all {len(stats_cols_agg):,} voxels, grey) "
             f"and selected hotspots; Spearman ρ = {corr_df.loc[0, 'spearman_rho']:.2f}", fontsize=9)
fig.tight_layout()
fig.savefig(out_dir / "Hexbin_CramerV_with_hotspots_split35_split50.pdf")
plt.close(fig)
