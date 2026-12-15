"""Compare outlier rate between ADNI CN cross-cohort prediction and older SALD.

Goal: Ensure outlier predictions in ADNI are not only due to cross-site effects.
Compares outlier rate and mean OCSVM distance at the
selected voxels between out-of-sample SALD subjects and ADNI CN subjects in the
overlapping age range.
"""
# %%
# imports

from pathlib import Path
import pandas as pd
import time
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from agingad.data_selection_utils import age_split_data, load_zarr_metadata
from agingad.io_utils import load_vox_xarray_to_df
from agingad.dataset_utils import build_output_name
from agingad.logging_vn import configure_logging, logger
configure_logging()

# %%
# input arguments

outsel_voxels_mind_dist = 5
outsel_split_criteria = "35"

# fixed
outsel_dataset_name = "SALD"
pred_dataset_name = "ADNI_JD"
mode = "age_outlier"

sex_col_cc = "sex"
sex_col_wc = "Sex"

n_check_voxels = 5  # voxels used to verify the subject mapping

# %%
# define directories and fnames

# general
results_dir = (Path(__file__).resolve().parents[3] / "results")
preproc_dir = results_dir / "01_preproc_derivatives"

# cross cohort predictions ADNI
pred_cc_dir = (
    results_dir / "02_OCSVM" / "cross_cohort_prediction" /
    f"{outsel_dataset_name}_to_{pred_dataset_name}" / mode
    )

cfg_suffix = f"mind-dist-{outsel_voxels_mind_dist}_split-{outsel_split_criteria}"
pred_cc_fname = pred_cc_dir / f"Predictions_{mode}-voxels_{cfg_suffix}.csv.gz"
dist_cc_fname = pred_cc_dir / f"Distances_{mode}-voxels_{cfg_suffix}.csv.gz"

# SALD predictions
vox_selection_out_dir = (
    results_dir / "02_OCSVM" / f"{outsel_dataset_name}" /
    "All-voxels" / f"split-{outsel_split_criteria}"
)
merged_vox_dir = vox_selection_out_dir / "merged_voxel_results"
single_vox_dir = vox_selection_out_dir / "single_voxel_results"

pred_wc_fname = merged_vox_dir / f"Predictions_OOS_All-voxels_split-{outsel_split_criteria}.csv"

# cached subset of the 11 GB SALD predictions all voxels file (only the age outlier voxels of this configuration)
pred_wc_subset_fname = (
    vox_selection_out_dir.parent.parent / f"{mode}_voxels" / f"Predictions_OOS_{mode}-voxels_{cfg_suffix}.parquet"
)
if not pred_wc_subset_fname.parent.exists():
    pred_wc_subset_fname.parent.mkdir(parents=True, exist_ok=True)

# demographics
dem_cc_fname = preproc_dir / f"{pred_dataset_name}_participants_info.tsv"
dem_wc_fname = preproc_dir / f"{outsel_dataset_name}_participants_info.tsv"

# output
out_dir = results_dir / "02_OCSVM" / "Comparison_within_cross_cohort_outlier_rate" / f"{outsel_dataset_name}_to_{pred_dataset_name}"
out_dir.mkdir(parents=True, exist_ok=True)

# check file existances
for f in [pred_cc_fname, dist_cc_fname, dem_cc_fname, dem_wc_fname]:
    if not f.exists():
        raise FileNotFoundError(f)

# %%
# Load ADNI cross cohort predictions for age outliers
# (saved in 04_03/OCSVM_decision_distance/01_02_crosscohort_predictions.py)

cc_predictions_df = pd.read_csv(pred_cc_fname, compression='gzip', index_col=0)
cc_distances_df = pd.read_csv(dist_cc_fname, compression='gzip', index_col=0)
logger.info(f"Loaded predictions and distances from {pred_cc_fname} and {dist_cc_fname}")

# %%
# assure ADNI predictions and distances match -> only distances can be used

# outlier flag from distances must match the stored predictions
if not ((cc_predictions_df == -1) == (cc_distances_df < 0)).all().all():
    raise ValueError("ADNI predictions and distances (< 0) disagree.")

# %%
# # get the list of age outlier voxels from the cross-cohort predictions

# selected_voxels_names = cc_predictions_df.columns.to_list()
# selected_voxels_names = ["_".join(v.split("_")[2:]) for v in selected_voxels_names]
# selected_voxels_names = ["SALD_" + v for v in selected_voxels_names]


# get list with voxel names and convert to SALD names (same replacement as in prediction script)
selected_voxels_names = cc_distances_df.columns.str.replace(
    f"{pred_dataset_name}_", f"{outsel_dataset_name}_", n=1, regex=False).to_list()
# selected_voxels_names = cc_distances_df.columns.to_list()
logger.info(f"Number of selected voxels: {len(selected_voxels_names)}")

# %%
# Load SALD predictions for All voxels in chunks and only keep age outliers

if pred_wc_subset_fname.exists():
    wc_oos_predictions_df = pd.read_parquet(pred_wc_subset_fname)
    logger.info(f"Loaded cached SALD OOS predictions for age outliers: {pred_wc_subset_fname}")
else:
    dtypes = {
        "voxel": "string",
        "subject": "int32",
        "prediction": "int8",
        "distance": "float32",
        "cohort_label": "category",
        "is_outlier": "bool",
    }

    chunk_start = time.time()
    chunks_wc = pd.read_csv(pred_wc_fname, dtype=dtypes, chunksize=5_000_000)
    wc_oos_predictions_df = pd.concat(c[c["voxel"].isin(set(selected_voxels_names))] for c in chunks_wc)
    wc_oos_predictions_df.to_parquet(pred_wc_subset_fname, index=False)
    logger.info(
        "Loaded within-cohort OOS predictions for age outliers: "
        f"{pred_wc_fname} in {time.time() - chunk_start:.2f} seconds and "
        f"saved to {pred_wc_subset_fname}")

# assure all age outlier voxels are present
n_found = wc_oos_predictions_df["voxel"].nunique()
if n_found != len(selected_voxels_names):
    raise ValueError(
        f"Only {n_found} of {len(selected_voxels_names)} voxels found in SALD file.")

# %%
# get SALD demographic data 

# get subjects to reproduce train-test split as in OCSVM script
gm_meta, _, subjects_all = load_zarr_metadata(
    preproc_dir,
    build_output_name(outsel_dataset_name, kind="locality", file_extension="zarr"),
    "GM_Locality", lazy=True,
)

# load
dem_wc_all = pd.read_csv(dem_wc_fname, sep="\t", index_col=0)
dem_wc_all = dem_wc_all[dem_wc_all.index.isin(subjects_all)]

# reproduce the train-test split
train_idx, test_idx = age_split_data(
    subjects_all, dem_wc_all, int(outsel_split_criteria), age_column="Age")
test_idx = np.asarray(test_idx)

# keep only test (OOS) subjects in the demographics data
dem_wc_df = dem_wc_all.loc[test_idx]
logger.info(f"Loaded SALD demographics: {dem_wc_fname} with {len(dem_wc_df)} OOS subjects")

# %%
# match for SALD: int-subject-index (predictions) with  actual sub idx (demographics)

wc_oos_predictions_old_df = wc_oos_predictions_df[wc_oos_predictions_df["cohort_label"] == "old"].copy()

# check 1: row counts per voxel match the list lengths
sizes = wc_oos_predictions_old_df.groupby("voxel").size()
if sizes.nunique() != 1 or sizes.iloc[0] != len(test_idx):
    raise ValueError(
        f"Rows per voxel ({sizes.unique()}) do not match len(test_idx)={len(test_idx)}.")

# check 2: run some test models to check matching of subject indices between predictions and demographics
for check_voxel in wc_oos_predictions_old_df["voxel"].unique()[:n_check_voxels]:
    # check_voxel = wc_oos_predictions_old_df["voxel"].iloc[0]
    with open(single_vox_dir / f"{check_voxel}_final_estimator(retrain).pkl", "rb") as f:
        check_est = pickle.load(f)
    gm = load_vox_xarray_to_df(gm_meta, check_voxel, drop_empty=True)
    recomputed = check_est.decision_function(gm.loc[test_idx])
    stored = wc_oos_predictions_old_df[wc_oos_predictions_old_df["voxel"] == check_voxel].sort_values("subject")["distance"].to_numpy()
    if not np.allclose(recomputed, stored, atol=1e-5):
        raise ValueError(f"Subject mapping check failed for voxel {check_voxel}.")
logger.info(f"Subject mapping verified on {n_check_voxels} voxels.")

# mapping: position -> subject ID
wc_oos_predictions_old_df = wc_oos_predictions_old_df.assign(
    subject_id=np.asarray(test_idx)[wc_oos_predictions_old_df["subject"].to_numpy()])

# %%
# get ADNI demographic data to only keep subjects in overlapping age range between cohorts

# ADNI
dem_cc_df = pd.read_csv(dem_cc_fname, sep="\t", index_col=0)
# keep oly CN subjects
dem_cc_df = dem_cc_df[dem_cc_df["diagnosis_sc"] == "CN"]
logger.info(f"Loaded cross-cohort demographics: {dem_cc_fname}")

# keep full distributions for plotting (before restricting to the overlapping range)
dem_cc_full = dem_cc_df.copy()                 # ADNI CN, all ages
dem_wc_full = dem_wc_all.copy()                # SALD, all subjects (young + old)

# %%
# get overlapping age range between SALD OOS (old) and ADNI CN
age_min = max(dem_cc_df["age_bl"].min(), dem_wc_df["Age"].min())
age_max = min(dem_cc_df["age_bl"].max(), dem_wc_df["Age"].max())
logger.info(f"Overlapping age range between cohorts: {age_min} - {age_max} years")
dem_cc_df = dem_cc_df[(dem_cc_df["age_bl"] >= age_min) & (dem_cc_df["age_bl"] <= age_max)]
dem_wc_df = dem_wc_df[(dem_wc_df["Age"] >= age_min) & (dem_wc_df["Age"] <= age_max)]

# %%
# visualize the age distributions in both cohorts in entire age range and overlapping age range
# same for all 4 configurations

def plot_age_hist(ax, ages, bins, title):
    """Overlaid age histograms with n, mean and SD per cohort in the legend."""
    for (label, a), color in zip(ages.items(), ["#283618", "#780000"]):
        ax.hist(a, bins=bins, alpha=0.5, color=color,
                label=f"{label}: n={len(a)}, {a.mean():.1f} ± {a.std():.1f} y")
        # ax.hist(a, bins=bins, density=True, histtype="step", lw=2, color=color,
        #         label=f"{label}: n={len(a)}, {a.mean():.1f} ± {a.std():.1f} y")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Number of subjects")
    # ax.set_ylabel("Density")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)


fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# full distributions: SALD (all) and ADNI CN (all)
full_ages = {"SALD (all)": dem_wc_full["Age"], "ADNI CN (all)": dem_cc_full["age_bl"]}
plot_age_hist(axes[0], full_ages, bins=np.arange(15, 95, 2.5), title="Full samples")
axes[0].axvspan(age_min, age_max, color="grey", alpha=0.15, label="Overlapping range")
# with split parameter
# axes[0].axvline(int(outsel_split_criteria), color="black", ls="--", lw=1)
# axes[0].text(int(outsel_split_criteria), axes[0].get_ylim()[1] * 0.95,
#              f" split-{outsel_split_criteria}", fontsize=8, va="top")
# split-35
axes[0].axvline(35, color="black", ls="--", lw=1)
axes[0].text(35, axes[0].get_ylim()[1] * 0.95, " split-35", fontsize=8, va="top")
# split-50
axes[0].axvline(50, color="black", ls="--", lw=1)
axes[0].text(50, axes[0].get_ylim()[1] * 0.95, " split-50", fontsize=8, va="top")
axes[0].legend(frameon=False, fontsize=8, loc="center left")

# matched range: SALD out-of-sample (old) and ADNI CN within [age_min, age_max]
matched_ages = {"SALD (old, OOS)": dem_wc_df["Age"], "ADNI CN": dem_cc_df["age_bl"]}
plot_age_hist(axes[1], matched_ages, bins=np.arange(age_min, age_max + 2.5, 2.5),
              title=f"Overlapping age range ({age_min:.0f}–{age_max:.0f} years)")

fig.tight_layout()
# fig.savefig(out_dir / f"age_distributions_mindist-{outsel_voxels_mind_dist}_split-{outsel_split_criteria}.pdf") # not depending on mindist but for consistency
fig.savefig(out_dir / "age_distributions_fullsamples_overlapping-age-range.pdf")
plt.close(fig)

# table for the supplement
age_table = pd.DataFrame({
    label: {"n": len(a), "mean": a.mean(), "sd": a.std(), "min": a.min(), "max": a.max()}
    for label, a in {**full_ages, **matched_ages}.items()
}).T
logger.info(f"Age distributions:\n{age_table.round(2)}")
age_table.to_csv(out_dir / f"age_distributions_mindist-{outsel_voxels_mind_dist}_split-{outsel_split_criteria}.csv")

# %%
# Merge distances with the demographics data (Long format for both cohorts with shared columns)

# SALD
wc_predictions_dem = wc_oos_predictions_old_df[wc_oos_predictions_old_df["subject_id"].isin(dem_wc_df.index)]
wc_predictions_dem = wc_predictions_dem[["subject_id", "voxel", "distance", "is_outlier"]].copy()
wc_predictions_dem["age"] = wc_predictions_dem["subject_id"].map(dem_wc_df["Age"])
wc_predictions_dem["sex"] = (
    wc_predictions_dem["subject_id"].map(dem_wc_df[sex_col_wc]) if sex_col_wc else np.nan)
wc_predictions_dem["cohort"] = "SALD"

# ADNI
wide = cc_distances_df.loc[cc_distances_df.index.intersection(dem_cc_df.index)]
cc_predictions_dem = (
    wide.rename_axis(index="subject_id", columns="voxel")
    .stack().rename("distance").reset_index()
)
cc_predictions_dem["is_outlier"] = cc_predictions_dem["distance"] < 0
cc_predictions_dem["age"] = cc_predictions_dem["subject_id"].map(dem_cc_df["age_bl"])
cc_predictions_dem["sex"] = (
    cc_predictions_dem["subject_id"].map(dem_cc_df[sex_col_cc]) if sex_col_cc else np.nan)
cc_predictions_dem["cohort"] = "ADNI"

wc_cc_predictions_dem_df = pd.concat([wc_predictions_dem, cc_predictions_dem], ignore_index=True)

# make voxel names independent of cohort
wc_cc_predictions_dem_df["voxel"] = wc_cc_predictions_dem_df["voxel"].str.replace(
    f"{pred_dataset_name}_", "", n=1, regex=False)
wc_cc_predictions_dem_df["voxel"] = wc_cc_predictions_dem_df["voxel"].str.replace(
    f"{outsel_dataset_name}_", "", n=1, regex=False)

# make sure there are no typos in the sex entries
wc_cc_predictions_dem_df["sex"] = wc_cc_predictions_dem_df["sex"].astype(str).str.strip()

# %%
# per-voxel outlier rate: SALD vs ADNI

# Calculations
vox_rates = wc_cc_predictions_dem_df.groupby(["voxel", "cohort"])["is_outlier"].mean().unstack("cohort")
vox_rates["diff_ADNI_minus_SALD"] = vox_rates["ADNI"] - vox_rates["SALD"]
vox_rates.to_csv(out_dir / f"voxel_outlier_rates_{mode}_{cfg_suffix}.csv")

n_higher = (vox_rates["diff_ADNI_minus_SALD"] > 0).sum()
med_diff = vox_rates["diff_ADNI_minus_SALD"].median()
logger.info(
    f"Voxels with higher outlier rate in ADNI: {n_higher}/{len(vox_rates)}, "
    f"median difference (ADNI - SALD): {med_diff:.3f}")

# Quantify whether the voxel ranking is preserved across cohorts
rho, rho_p = spearmanr(vox_rates["SALD"], vox_rates["ADNI"])
logger.info(f"Spearman correlation of voxel outlier rates SALD vs ADNI: rho={rho:.2f}, p={rho_p:.2g}")
logger.info(f"ADNI voxel outlier rates:\n{vox_rates['ADNI'].describe()}")   # ceiling check

# visualization
fig, ax = plt.subplots(figsize=(4.5, 4.5))
ax.scatter(vox_rates["SALD"], vox_rates["ADNI"], s=12, alpha=0.6, color="#14213d")
lim = [0, max(vox_rates[["SALD", "ADNI"]].max().max() * 1.05, 0.05)]
ax.plot(lim, lim, color="grey", ls="--", lw=1)          # identity line
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_aspect("equal")
ax.set_xlabel("Outlier rate SALD (old, OOS)")
ax.set_ylabel("Outlier rate ADNI CN")
ax.set_title(
    f"{mode}, {cfg_suffix}\n{n_higher}/{len(vox_rates)} voxels above diagonal, "
    f"\nmedian diff = {med_diff:+.3f}, rho={rho:.2f}", fontsize=9)
fig.tight_layout()
fig.savefig(out_dir / f"voxel_outlier_rates_scatter_{mode}_{cfg_suffix}.pdf")
plt.close(fig)

# %%
# per-subject outlier rate and mean distance

rates = (
    wc_cc_predictions_dem_df.groupby(["cohort", "subject_id"])
    .agg(
        outlier_rate=("is_outlier", "mean"),
        mean_distance=("distance", "mean"),
        age=("age", "first"),
        sex=("sex", "first"),
    )
    .reset_index()
)
rates.to_csv(out_dir / f"subject_outlier_rates_overlapping_age_{mode}_{cfg_suffix}.csv", index=False)

# %%
# age-adjusted cohort comparison
# age centred: cohort coefficient = ADNI - SALD difference at the pooled mean age;
# interaction = difference in age slopes between cohorts

rates["age_c"] = rates["age"] - rates["age"].mean()
cohort_term = "C(cohort, Treatment('SALD'))[T.ADNI]" # SALD as reference and ADNI as comparison group -> Coefficient: ADNI - SALD
inter_term = f"{cohort_term}:age_c"

summary = {
    "config": cfg_suffix,
    "n_SALD": (rates["cohort"] == "SALD").sum(),
    "n_ADNI": (rates["cohort"] == "ADNI").sum(),
    "n_vox_higher_ADNI": int(n_higher),
    "n_vox": len(vox_rates),
    "spearman_rho_voxels": rho,
}

with open(out_dir / f"models_{mode}_{cfg_suffix}.txt", "w") as f:
    for outcome in ["outlier_rate", "mean_distance"]:
        means = rates.groupby("cohort")[outcome].mean()
        fit = smf.ols(
            f"{outcome} ~ C(cohort, Treatment('SALD')) * age_c + C(sex)", data=rates
        ).fit(cov_type="HC3")
        ci = fit.conf_int().loc[cohort_term]
        sex_term = "C(sex)[T.M]"
        summary.update({
            f"{outcome}_SALD_mean": means["SALD"],
            f"{outcome}_ADNI_mean": means["ADNI"],
            f"{outcome}_raw_diff": means["ADNI"] - means["SALD"],
            f"{outcome}_adj_diff": fit.params[cohort_term],
            f"{outcome}_adj_diff_ci_low": ci[0],
            f"{outcome}_adj_diff_ci_high": ci[1],
            f"{outcome}_adj_diff_p": fit.pvalues[cohort_term],
            f"{outcome}_age_slope_SALD": fit.params["age_c"],
            f"{outcome}_slope_diff_ADNI": fit.params[inter_term],
            f"{outcome}_slope_diff_p": fit.pvalues[inter_term],
            f"{outcome}_sex_M_diff": fit.params[sex_term],
            f"{outcome}_sex_M_ci_low": fit.conf_int().loc[sex_term, 0],
            f"{outcome}_sex_M_ci_high": fit.conf_int().loc[sex_term, 1],
            f"{outcome}_sex_M_p": fit.pvalues[sex_term],
        })
        logger.info(f"\n{outcome}:\n{fit.summary().tables[1]}")
        f.write(f"{outcome}\n{fit.summary()}\n\n")

pd.DataFrame([summary]).to_csv(out_dir / f"summary_age-adj_cohort_comp_outlier_rates_{mode}_{cfg_suffix}.csv", index=False)
logger.info(f"Summary:\n{pd.Series(summary)}")

# %%
# Visualize outlier rate and mean distance vs age by cohort

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, outcome, label in zip(
    axes, ["outlier_rate", "mean_distance"], ["Outlier rate", "Mean OCSVM distance"]
):
    for cohort, color in [("SALD", "#283618"), ("ADNI", "#780000")]:
        d = rates[rates["cohort"] == cohort]
        ax.scatter(d["age"], d[outcome], s=10, alpha=0.4, color=color,
                   label=f"{cohort} (n={len(d)})")
        slope, intercept = np.polyfit(d["age"], d[outcome], 1)
        xs = np.linspace(d["age"].min(), d["age"].max(), 50)
        ax.plot(xs, intercept + slope * xs, color=color, lw=2)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel(label)
axes[1].axhline(0, color="grey", ls="--", lw=1)
axes[0].legend(frameon=False)
fig.suptitle(f"{mode}, {cfg_suffix}", fontsize=10)
fig.tight_layout()
fig.savefig(out_dir / f"outlier_rate_vs_age_{mode}_{cfg_suffix}.pdf")
plt.close(fig)

# %%
# load summaries for all 4 configurations and combine (after running per configuration)

# load
summary_all = pd.concat(pd.read_csv(f) for f in sorted(out_dir.glob("summary_age-adj_cohort_*.csv")))
# save
summary_all.to_csv(out_dir / f"summary_age-adj_cohort_comp_outlier_rates_{mode}_all_configs.csv", index=False)

# %%
# # %%
# site effect within ADNI CN (outlier rate and mean distance)

cn = rates[rates["cohort"] == "ADNI"].copy()
cn["site"] = cn["subject_id"].map(dem_cc_df["site"]).astype(str)
site_n = cn["site"].value_counts()
cn["site"] = cn["site"].where(cn["site"].map(site_n) >= 5, "other")   # merge small sites
logger.info(f"ADNI CN: {cn['site'].nunique()} site groups (sites with n<5 merged)")

site_results = []
for outcome in ["outlier_rate", "mean_distance"]:
    base = smf.ols(f"{outcome} ~ age + C(sex)", data=cn).fit()
    full = smf.ols(f"{outcome} ~ age + C(sex) + C(site)", data=cn).fit()
    test = anova_lm(base, full)                           # F-test: does site add anything?
    mixed = smf.mixedlm(f"{outcome} ~ age + C(sex)", data=cn, groups=cn["site"]).fit(reml=True)
    var_site = mixed.cov_re.iloc[0, 0]
    site_results.append({
        "config": cfg_suffix,
        "outcome": outcome,
        "n_sites": cn["site"].nunique(),
        "F": test["F"].iloc[1],
        "p": test["Pr(>F)"].iloc[1],
        "delta_R2_site": full.rsquared - base.rsquared,   # extra variance explained by site
        "ICC_site": var_site / (var_site + mixed.scale),  # share of variance between sites
    })
site_df = pd.DataFrame(site_results)
logger.info(f"Site effects within ADNI CN:\n{site_df}")
site_df.to_csv(out_dir / f"site_effects_ADNI_CN_{mode}_{cfg_suffix}.csv", index=False)