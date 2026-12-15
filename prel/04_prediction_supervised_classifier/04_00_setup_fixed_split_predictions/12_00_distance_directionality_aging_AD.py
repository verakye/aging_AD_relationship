"""Direction of AD effects relative to aging effects.

Independent of the classification; uses the age-outlier voxelsets of all 4 configurations.

A) SALD (definition cohort): direction and FDR summary of the voxel-wise chi-square tests
   - number of voxels surviving FDR (BH, q < 0.05) per split
   - proportion of selected hotspots with MORE outliers in the older group (log OR > 0)

B) ADNI subject level (all CN + AD of the fixed split):
   mean signed OCSVM distance and outlier rate across the 264 hotspots,
   OLS  outcome ~ AD + age + sex (HC3), AD effect also expressed in years of aging
   (AD coefficient / age coefficient). Run for the age-outlier AND the Power 
   voxelset to determine if the stronger AD deviation hotspot-specific.

C) ADNI voxel level, per feature type (OCSVM distance, GMV_mean):
   aging effect  = slope of the z-scored feature on age in CN (adjusted for sex)
   AD effect     = AD - CN difference of the z-scored feature (adjusted for age, sex)
   concordance   = proportion of voxels where AD effect and aging effect have the same sign,
                   Spearman correlation of aging and AD effects across voxels.
   Reference: the same statistics for N_NULL_REF null voxelsets of the same configuration.

Sign convention of the OCSVM distance: decision_function of the SALD-trained OCSVM,
used signed: > 0 inside, < 0 outside the boundary of the young reference.

Outputs (COMPARISON_DIR): directionality_SALD_hotspots.csv, directionality_subject_level.csv,
                        directionality_voxel_level.csv, directionality_voxel_effects.csv.gz
"""
# %%
import itertools
import re

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from agingad.fixed_split_predictions import (AGE_COL, DIST_DIR, FIXEDSPLIT_DIR, LABEL_COL,
                                             MINDISTS, NULL_MODE, OUTSEL_SPLITS, PRED_DATASET,
                                             PREPROC_DIR, RESULTS_DIR, SEX_COL, load_features,
                                             load_fixed_split)
from agingad.logging_vn import configure_logging, logger

configure_logging()

COMPARISON_DIR = FIXEDSPLIT_DIR / "featureset_performance_comparison"
COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
N_NULL_REF = 100 # null voxelsets per configuration as reference for C (0 = skip)
K_NEAREST = 20 # D: candidate null voxels per hotspot (closest aging effect)
N_MATCH = 100  # D: number of matched pseudo-voxelsets
FEATURES = {"distances": "OCSVM distance", "averageGM": "GMV_mean"}


def coords(name):
    m = re.search(r"x(-?[\d.]+)_y(-?[\d.]+)_z(-?[\d.]+)", name)
    return tuple(float(v) for v in m.groups()) if m else None


# %%
# subjects and covariates (fixed split = all CN + AD with complete covariates)

dem = pd.read_csv(PREPROC_DIR / f"{PRED_DATASET}_participants_info.tsv", index_col=0, sep="\t")
dem.index = dem.index.astype(str)
train_ids, test_ids = load_fixed_split()
dem = dem.loc[train_ids + test_ids]
cov = pd.DataFrame({"AD": (dem[LABEL_COL] == "AD").astype(int),
                    "age": dem[AGE_COL].astype(float),
                    "male": (dem[SEX_COL].astype(str).str.strip() == "M").astype(int)},
                   index=dem.index)
logger.info(f"n = {len(cov)} (CN {int((cov.AD == 0).sum())}, AD {int(cov.AD.sum())})")

# %%
# A) SALD: FDR survivors and direction of the selected hotspots

rows_A = []
for split in OUTSEL_SPLITS:
    f = (RESULTS_DIR / "02_OCSVM" / "SALD" / "All-voxels" / f"split-{split}" / "merged_voxel_results"
         / f"OOS_stats_comparisons_All-voxels_split-{split}.csv")
    st = pd.read_csv(f, index_col=0)
    st_c = st.copy()
    st_c.index = [coords(v) for v in st_c.index]
    sig = st["p_chi2_reject"].astype(bool)
    for md in MINDISTS:
        hot = [coords(c) for c in load_features("averageGM", "age_outlier", -1, split, md).columns]
        h = st_c.loc[hot]
        rows_A.append({
            "split": split, "mindist": md, "n_voxels_tested": len(st),
            "n_fdr_significant": int(sig.sum()), "pct_fdr_significant": sig.mean() * 100,
            "n_sig_more_outliers_old": int((sig & (st["log_odds_ratio"] > 0)).sum()),
            "hotspots_more_outliers_old": int((h["log_odds_ratio"] > 0).sum()),
            "hotspots_cramer_v_min": h["cramer_v"].min(), "hotspots_cramer_v_max": h["cramer_v"].max(),
            "hotspots_p_fdr_max": h["p_chi2_fdr"].max(),
        })
res_A = pd.DataFrame(rows_A)
res_A.to_csv(COMPARISON_DIR / "directionality_SALD_hotspots.csv", index=False)
print(res_A.round(4).to_string(index=False))

# %%
# B) subject level: mean distance and outlier rate ~ AD + age + sex

def predictions_file(vox, split, md):
    if vox == "age_outlier":
        return DIST_DIR / vox / f"Predictions_{vox}-voxels_mind-dist-{md}_split-{split}.csv.gz"
    return DIST_DIR / vox / f"Predictions_{vox}-voxels_split-{split}.csv.gz"


rows_B = []
for vox, split, md in itertools.product(("age_outlier", "power"), OUTSEL_SPLITS, MINDISTS):
    if vox == "power" and md == "5":
        continue  # Power does not depend on mindist (identical to 14 mm)
    dist = load_features("distances", vox, -1, split, md)
    pred = pd.read_csv(predictions_file(vox, split, md), index_col=0)
    pred.index = pred.index.astype(str)
    d = cov.join(pd.DataFrame({"mean_dist": dist.mean(axis=1),
                               "outlier_rate": (pred == -1).mean(axis=1) * 100}), how="inner")
    for outcome in ("mean_dist", "outlier_rate"):
        fit = smf.ols(f"{outcome} ~ AD + age + male", data=d).fit(cov_type="HC3")
        ci = fit.conf_int().loc["AD"]
        rows_B.append({
            "voxelset": vox, "split": split, "mindist": md if vox == "age_outlier" else "-",
            "outcome": outcome, "n": int(fit.nobs),
            "mean_CN": d.loc[d.AD == 0, outcome].mean(), "mean_AD": d.loc[d.AD == 1, outcome].mean(),
            "AD_effect": fit.params["AD"], "ci_low": ci[0], "ci_high": ci[1], "p": fit.pvalues["AD"],
            "AD_effect_sd": fit.params["AD"] / d[outcome].std(),
            "age_slope": fit.params["age"],
        })
res_B = pd.DataFrame(rows_B)
res_B.to_csv(COMPARISON_DIR / "directionality_subject_level.csv", index=False)
print(res_B.round(4).to_string(index=False))

# %%
# C) voxel level: concordance of aging and AD effects


def voxel_effects(X):
    """Aging slope (CN, per decade, z units, adj. sex) and AD effect (z units, adj. age, sex)."""
    Z = (X - X.mean()) / X.std(ddof=0)
    c = cov.loc[Z.index]
    cn = c.AD == 0
    A = np.column_stack([np.ones(cn.sum()), c.loc[cn, "age"] / 10, c.loc[cn, "male"]])
    b_age = np.linalg.lstsq(A, Z[cn].values, rcond=None)[0][1]
    B = np.column_stack([np.ones(len(c)), c["AD"], c["age"], c["male"]])
    b_ad = np.linalg.lstsq(B, Z.values, rcond=None)[0][1]
    return b_age, b_ad


def concordance(b_age, b_ad):
    return {"pct_concordant": np.mean(np.sign(b_age) == np.sign(b_ad)) * 100,
            "spearman_age_AD": stats.spearmanr(b_age, b_ad)[0],
            "pct_aging_negative": np.mean(b_age < 0) * 100,
            "pct_AD_negative": np.mean(b_ad < 0) * 100,
            "median_aging_effect": np.median(b_age), "median_AD_effect": np.median(b_ad)}


rows_C = []
voxel_store = {}   # (feat, split, md) -> hotspot and pooled null voxel effects (for 12_01)
for feat, split, md in itertools.product(FEATURES, OUTSEL_SPLITS, MINDISTS):
    X = load_features(feat, "age_outlier", -1, split, md)
    X = X.loc[X.index.intersection(cov.index)]
    b_age, b_ad = voxel_effects(X)
    obs = concordance(b_age, b_ad)
    row = {"feature": FEATURES[feat], "split": split, "mindist": md, "n_voxels": X.shape[1],
           **obs,}
    if N_NULL_REF:
        nulls, pool_age, pool_ad = [], [], []
        for i in range(N_NULL_REF):
            Xn = load_features(feat, NULL_MODE, i, split, md)
            Xn = Xn.loc[Xn.index.intersection(cov.index)]
            na, nd = voxel_effects(Xn)
            pool_age.append(na)
            pool_ad.append(nd)
            nulls.append(concordance(na, nd))
        nulls = pd.DataFrame(nulls)
        voxel_store[(feat, split, md)] = (b_age, b_ad, np.concatenate(pool_age), np.concatenate(pool_ad))
        for k in ("pct_concordant", "spearman_age_AD"):
            row[f"null_{k}_mean"] = nulls[k].mean()
            row[f"null_{k}_pct_below_obs"] = (nulls[k] < obs[k]).mean() * 100
    rows_C.append(row)
    logger.info(f"C: {feat} | split-{split} | {md}mm done")

res_C = pd.DataFrame(rows_C)
res_C.to_csv(COMPARISON_DIR / "directionality_voxel_level.csv", index=False)
print(res_C.round(3).to_string(index=False))

# save voxel-level effects for plotting (12_01)
pd.concat([pd.DataFrame({"feature": f, "split": sp, "mindist": m, "set": kind,
                         "aging_effect": a, "AD_effect": d})
           for (f, sp, m), (ha, hd, pa, pd_) in voxel_store.items()
           for kind, a, d in (("hotspot", ha, hd), ("null_voxel", pa, pd_))]
          ).to_csv(COMPARISON_DIR / "directionality_voxel_effects.csv.gz", index=False)
