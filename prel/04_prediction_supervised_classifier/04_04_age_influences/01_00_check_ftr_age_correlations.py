# %%
# imports

from pathlib import Path
import pandas as pd
from argparse import ArgumentParser
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
import numpy as np

from agingad.io_utils import VOXELSETS, load_feature_matrix
from agingad.logging_vn import configure_logging, logger

configure_logging()

# %%
# args

parser = ArgumentParser()

parser.add_argument("--voxelset", choices=["power", "age_outlier"], required=True)
parser.add_argument("--perm_id", type=int, default=-1)
parser.add_argument("--pred_dataset_name", required=True)
parser.add_argument("--data_subcohort", default="full", choices=["full", "train", "test"])
parser.add_argument("--pred_split_criteria", required=True)
parser.add_argument("--outsel_dataset_name", required=True)
parser.add_argument("--outsel_split_criteria", required=True)
parser.add_argument("--outsel_voxels_mind_dist", required=True)
parser.add_argument("--confound", default="none", choices=["none", "age", "globalGM", "age+globalGM"])
parser.add_argument("--label_col", required=True)

args = parser.parse_args()
logger.info(f"Arguments: {args}")

# # for debugging
# debug_args = [
#     "--voxelset", "power",  # "power" "age_outlier"
#     "--perm_id", "-1",
#     "--pred_dataset_name", "ADNI_JD",
#     "--data_subcohort", "full",  # "full", "train" or "test" (fixed split)
#     "--pred_split_criteria", "AD",
#     "--outsel_dataset_name", "SALD",
#     "--outsel_split_criteria", "35",
#     "--outsel_voxels_mind_dist", "5",
#     "--confound", "none",
#     "--label_col", "diagnosis_sc",
# ]
# args = parser.parse_args(debug_args)

# %%
# directories

project_dir = Path(__file__).resolve().parents[3]
results_dir = project_dir / "results"
dist_ftr_dir = (
    results_dir / 
    "02_OCSVM" / 
    "cross_cohort_prediction" / 
    f"{args.outsel_dataset_name}_to_{args.pred_dataset_name}" /
    f"{args.voxelset}"
)

preproc_dir = results_dir / "01_preproc_derivatives"

# out dir for correlations
corr_dir = (
    results_dir / 
    "04_supervised_classification" /
    "04_04_age_influences" /
    "feature_age_correlations"
    )
corr_dir.mkdir(parents=True, exist_ok=True)
plot_dir = corr_dir / "plots"
plot_dir.mkdir(parents=True, exist_ok=True)

# %%
# load data - average GM 

# avr GM
spec = VOXELSETS[args.voxelset]
avr_gm_df = load_feature_matrix(
    spec,
    perm_id=args.perm_id,
    pred_dataset_name=args.pred_dataset_name,
    outsel_split_criteria=args.outsel_split_criteria,
    outsel_voxels_mind_dist=args.outsel_voxels_mind_dist,
    )

# %%
# load data - OCSVM decision distances

# make filenames depending on voxel selection mode
if args.voxelset == "age_outlier":
    dist_fname = (
        dist_ftr_dir / 
        f"Distances_{args.voxelset}-voxels_mind-dist-{args.outsel_voxels_mind_dist}_split-"
        f"{args.outsel_split_criteria}.csv.gz"
    )
elif args.voxelset == "power":
    dist_fname = (
        dist_ftr_dir / 
        f"Distances_{args.voxelset}-voxels_split-{args.outsel_split_criteria}.csv.gz"
    )

distances_df = pd.read_csv(dist_fname, index_col=0)
logger.info(f"Loaded distances from {dist_fname} with shape {distances_df.shape}")

# %%
# load demographics to get age

dem_df = pd.read_csv(
    preproc_dir / 
    f"{args.pred_dataset_name}_participants_info.tsv", index_col=0, sep="\t"
    )

# %%
# take subcohort if defined

# restrict to a part of the fixed train-test split (all classification analyses use this split)
if args.data_subcohort != "full":
    from agingad.fixed_split_predictions import load_fixed_split
    train_ids, test_ids = load_fixed_split()
    keep = set(train_ids if args.data_subcohort == "train" else test_ids)
    avr_gm_df = avr_gm_df[avr_gm_df.index.astype(str).isin(keep)]
    distances_df = distances_df[distances_df.index.astype(str).isin(keep)]
    logger.info(f"Restricted to {args.data_subcohort} set: {len(keep)} subjects in split, "
                f"{len(avr_gm_df)} with GMV_mean, {len(distances_df)} with OCSVM_dist")

# %%
# align subjects

# keep common subjects
common_subjects = (
    avr_gm_df.index
    .intersection(distances_df.index)
    .intersection(dem_df.index)
)

avr_gm_df = avr_gm_df.loc[common_subjects]
distances_df = distances_df.loc[common_subjects]
dem_df = dem_df.loc[common_subjects]

# %%
# split by diagnosis

cn_mask = dem_df[args.label_col] == "CN"
ad_mask = dem_df[args.label_col] == "AD"

age_cn = dem_df.loc[cn_mask, "age_bl"]
age_ad = dem_df.loc[ad_mask, "age_bl"]

# %%
# correlate features with age (per subject group)

def voxelwise_age_corr(feature_df, age, mask):
    corrs = {}
    for voxel in feature_df.columns:
        vals = feature_df.loc[mask, voxel]
        age_sub = age.loc[mask]

        # align + drop NaNs pairwise
        df_pair = pd.concat([vals, age_sub], axis=1).dropna()

        # need at least 3 points and non-zero variance
        if df_pair.shape[0] < 3:
            corrs[voxel] = np.nan
            continue

        if df_pair.iloc[:, 0].std() == 0 or df_pair.iloc[:, 1].std() == 0:
            corrs[voxel] = np.nan
            continue

        r, _ = spearmanr(df_pair.iloc[:, 0], df_pair.iloc[:, 1]) # use spearman b/c more robust to nonlinearity and outliers
        corrs[voxel] = r

    return pd.Series(corrs)

gm_corr_cn = voxelwise_age_corr(avr_gm_df, age_cn, cn_mask)
gm_corr_ad = voxelwise_age_corr(avr_gm_df, age_ad, ad_mask)

dist_corr_cn = voxelwise_age_corr(distances_df, age_cn, cn_mask)
dist_corr_ad = voxelwise_age_corr(distances_df, age_ad, ad_mask)

# combine in dataframes
gm_corr_df = pd.DataFrame({
    "voxel": gm_corr_cn.index,
    "feature_group": "avg_GM",
    "CN": gm_corr_cn.values,
    "AD": gm_corr_ad.values,
})

dist_corr_df = pd.DataFrame({
    "voxel": dist_corr_cn.index,
    "feature_group": "OCSVM_distance",
    "CN": dist_corr_cn.values,
    "AD": dist_corr_ad.values,
})

corr_df = pd.concat([gm_corr_df, dist_corr_df], ignore_index=True)

# %%
# save

corr_file = (
    corr_dir / 
    f"voxelwise_age_correlations_averageGM_and_OCSVMdist_"
    f"{args.voxelset}_{args.pred_dataset_name}_subcohort{args.data_subcohort}_"
    f"split-{args.outsel_split_criteria}_mindist-"
    f"{args.outsel_voxels_mind_dist}.csv"
)
corr_df.to_csv(corr_file, index=False)
logger.info(f"Saved voxel-wise age correlations to {corr_file}")

# %%
# convert to long format for plotting

corr_long = corr_df.melt(
    id_vars=["voxel", "feature_group"],
    value_vars=["CN", "AD"],
    var_name="diagnosis",
    value_name="age_corr",
)

# %%
# visualize (violinplots per disease group, feature groups next to each other, all datapoints shown)

# 1) feature correlations per disease group
import seaborn as sns

plt.figure(figsize=(8, 4))

sns.violinplot(
    data=corr_long,
    x="diagnosis",
    y="age_corr",
    hue="feature_group",
    # change hue color based on hex code
    palette={"avg_GM": "#003049", "OCSVM_distance": "#669bbc"},
    split=True,
    inner="quart",
    cut=0,
)

sns.stripplot(
    data=corr_long,
    x="diagnosis",
    y="age_corr",
    hue="feature_group",
    palette={"avg_GM": "#003049", "OCSVM_distance": "#669bbc"},
    dodge=True,
    alpha=0.4,
    size=3,
    linewidth=0.4,
    edgecolor="white",
    legend=False,
)

plt.axhline(0, color="black", linestyle="--", linewidth=1)

# adjust min max of y-axis
ymin = -1
ymax = 1
plt.ylim(ymin, ymax)
plt.xlabel("Diagnosis")

plt.ylabel("Spearman correlation of feature value with age per voxel")
plt.title(
    f"Voxel-wise age correlation\n"
    f"{args.voxelset} voxels - split-{args.outsel_split_criteria} - mindist-{args.outsel_voxels_mind_dist}"
)

plt.legend(title="Feature", frameon=False)
plt.tight_layout()
# save figure
fig_fname = (
    plot_dir / 
    f"voxelwise_age_correlation_violinplot_averageGM_and_OCSVMdist_"
    f"{args.voxelset}_{args.pred_dataset_name}_legend_subcohort{args.data_subcohort}"
    f"split-{args.outsel_split_criteria}_mindist-"
    f"{args.outsel_voxels_mind_dist}.pdf"
)
plt.savefig(fig_fname)
logger.info(f"Saved age correlation violinplot to {fig_fname}")
plt.close()
# plt.show()

# %%
# 2) scatter: age versus feature value with aggregated features per subject
# correlate age <-> mean(feature across voxels) per subject
# answers: Is age globally encoded in the features at the subject level?

import seaborn as sns

# aggregate DF to subject level means
agg_df = pd.DataFrame({
    "age": dem_df["age_bl"],
    "diagnosis": dem_df[args.label_col],
    "avg_GM_mean": avr_gm_df.mean(axis=1),
    "OCSVM_distance_mean": distances_df.mean(axis=1),
})

# calculate spearman correlations per diagnosis group
def spearman_by_group(df, x, y, group_col, min_n=5):
    """
    Robust Spearman correlation per group:
    - pairwise NaN removal
    - minimum sample size
    - non-zero variance check
    """
    stats = {}

    for g in df[group_col].unique():
        sub = df[df[group_col] == g][[x, y]].dropna()

        # not enough data
        if sub.shape[0] < min_n:
            stats[g] = (np.nan, np.nan)
            continue

        # zero variance check
        if sub[x].std() == 0 or sub[y].std() == 0:
            stats[g] = (np.nan, np.nan)
            continue

        r, p = spearmanr(sub[x].values, sub[y].values)
        stats[g] = (r, p)

    return stats

# correlations for each feature
corrs_avgGM = spearman_by_group(
    agg_df, "age", "avg_GM_mean", "diagnosis"
)
corrs_dist = spearman_by_group(
    agg_df, "age", "OCSVM_distance_mean", "diagnosis"
)

# drop other diagnosis groups than CN, AD
agg_df = agg_df[agg_df["diagnosis"].isin(["CN", "AD"])]
assert set(agg_df["diagnosis"].unique()) <= {"CN", "AD"}, "Unexpected diagnosis groups found in data."
corrs_avgGM = {k: v for k, v in corrs_avgGM.items() if k in ["CN", "AD"]}
corrs_dist = {k: v for k, v in corrs_dist.items() if k in ["CN", "AD"]}
assert set(corrs_avgGM.keys()) <= {"CN", "AD"}, "Unexpected diagnosis groups found in avg_GM correlations."
assert set(corrs_dist.keys()) <= {"CN", "AD"}, "Unexpected diagnosis groups found in OCSVM_distance correlations."

# plot
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
for ax, feature in zip(
    axes,
    ["avg_GM_mean", "OCSVM_distance_mean"]
):
    sns.scatterplot(
        data=agg_df,
        x="age",
        y=feature,
        hue="diagnosis",
        palette={"CN": "#2a9d8f",  "AD": "#e76f51"},
        alpha=0.6,
        s=30,
        ax=ax,
    )

    # regression per diagnosis
    for diag, color in zip(
        ["CN", "AD"],
        ["#2a9d8f", "#e76f51"]
    ):
        sns.regplot(
            data=agg_df[agg_df["diagnosis"] == diag],
            x="age",
            y=feature,
            x_ci="std",
            scatter=False,
            color=color,
            lowess=False,
            ax=ax,
        )

    # add annotations with spearman correlation
    corrs = corrs_avgGM if feature == "avg_GM_mean" else corrs_dist
    ymax = agg_df[feature].max()
    ymin = agg_df[feature].min()
    yrange = ymax - ymin

    for i, (diag, (r, p)) in enumerate(corrs.items()):
        if np.isnan(r):
            continue
        ax.text(
            0.02,
            0.95 - i * 0.08,
            f"{diag}: ρ={r:.2f}, p={p:.1e}",
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="top",
            color={
                "CN": "#2a9d8f",
                "AD": "#e76f51",
            }[diag],
        )

    if feature == "avg_GM_mean":
        ax.set_title("GMV_mean features")
    else:
        ax.set_title("OCSVM_dist features")
    ax.set_xlabel("Age")
    ax.set_ylabel("Mean feature value (across voxels)")

plt.tight_layout()

fig_fname = (
    plot_dir /
    f"subject-wise_age_vs_feature_scatter_meanFeatures_{args.voxelset}_"
    f"{args.pred_dataset_name}_cistd_annot_subcohort{args.data_subcohort}_noMCI"
    f"_split-{args.outsel_split_criteria}_mindist-{args.outsel_voxels_mind_dist}.pdf"
)
plt.savefig(fig_fname)
plt.close()
logger.info(f"Saved age vs feature scatter plot to {fig_fname}")

# %%
# make long dataframe for scatter plots 

# convert to long while keeping subject + voxel
gm_long = (
    avr_gm_df
    .assign(subject=avr_gm_df.index)
    .melt(id_vars="subject", var_name="voxel", value_name="avg_GM")
)

dist_long = (
    distances_df
    .assign(subject=distances_df.index)
    .melt(id_vars="subject", var_name="voxel", value_name="OCSVM_distance")
)

long_df = (
    gm_long
    .merge(dist_long, on=["subject", "voxel"])
    .merge(
        dem_df[[args.label_col, "age_bl"]],
        left_on="subject",
        right_index=True,
    )
    .rename(columns={args.label_col: "diagnosis"})
)

# drop other diagnosis groups than CN, MCI, AD
long_df = long_df[long_df["diagnosis"].isin(["CN", "MCI", "AD"])]
assert set(long_df["diagnosis"].unique()) <= {"CN", "MCI", "AD"}, "Unexpected diagnosis groups found in data."

logger.info(f"Long DF shape: {long_df.shape}")

# %%
# 2) scatter of age versus feature value with correlation line and colour coded by disease group

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)

for ax, feature in zip(axes, ["avg_GM", "OCSVM_distance"]):
    sns.scatterplot(
        data=long_df,
        x="age_bl",
        y=feature,
        hue="diagnosis",
        palette={"CN": "#2a9d8f", "MCI": "#e9c46a", "AD": "#e76f51"},
        alpha=0.08,          
        s=6,                 
        linewidth=0,
        ax=ax,
    )

    # global LOWESS trend (robust)
    sns.regplot(
        data=long_df,
        x="age_bl",
        y=feature,
        scatter=False,
        lowess=True,
        color="black",
        ax=ax,
    )

    ax.set_title(feature.replace("_", " "))
    ax.set_xlabel("Age")
    ax.set_ylabel("Feature value")

plt.tight_layout()
plt.savefig(
    plot_dir / f"age_vs_feature_all_subjects_all_voxels_{args.voxelset}_{args.pred_dataset_name}_subcohort{args.data_subcohort}.pdf"
)
plt.close()
