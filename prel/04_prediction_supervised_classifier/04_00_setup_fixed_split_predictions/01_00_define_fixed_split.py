"""Define one fixed 80/20 train/test split for all CN vs AD classification settings.

Subjects: all CN and AD participants with complete age, sex, global GM and TIV,
present in every feature matrix (GMV_mean and OCSVM distances; age-outlier and
Power voxelsets of all configurations, plus a random sample of null voxelsets).
Stratified by diagnosis x sex, on sorted subject IDs, so the split is fully
reproducible and independent of the row order of any feature file.

Run once, BEFORE any CV/OOS job run. Output: SPLIT_FILE (see agingad.fixed_split_predictions).
"""
# %%
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from agingad.io_utils import VOXELSETS, load_feature_matrix
from agingad.logging_vn import configure_logging, logger

from agingad.fixed_split_predictions import (AGE_COL, LABEL_COL, N_PERM_TOTAL, PRED_DATASET,
                                             PREPROC_DIR, RESULTS_DIR, SEX_COL, SPLIT_FILE,
                                             SPLIT_SEED)

configure_logging()

splits = ["50", "35"]
mindists = ["14", "5"]
n_null_sample = 50  # null voxelsets checked per configuration and feature type
dist_dir = RESULTS_DIR / "02_OCSVM" / "cross_cohort_prediction" / f"SALD_to_{PRED_DATASET}"

# %%
# 1) demographics + global confounds, complete cases only

dem = pd.read_csv(PREPROC_DIR / f"{PRED_DATASET}_participants_info.tsv", index_col=0, sep="\t")
glob = pd.read_csv(PREPROC_DIR / f"{PRED_DATASET}_global_confounds.csv", index_col=0)
dem = dem.join(glob, how="inner")
dem.index = dem.index.astype(str)
dem = dem[dem[LABEL_COL].isin(["CN", "AD"])]
n0 = len(dem)
dem = dem.dropna(subset=[AGE_COL, SEX_COL, "VGM_ml", "TIV_ml"])
dem[SEX_COL] = dem[SEX_COL].astype(str).str.strip()
logger.info(f"CN/AD with complete age, sex, VGM, TIV: {len(dem)} (dropped {n0 - len(dem)})")
subjects = set(dem.index)

# %%
# 2) intersect with all feature matrices


def idx(df):
    return set(df.index.astype(str))


def gmv(voxelset, split, md, perm=-1):
    return idx(load_feature_matrix(VOXELSETS[voxelset], perm_id=perm, pred_dataset_name=PRED_DATASET,
                                   outsel_split_criteria=split, outsel_voxels_mind_dist=md))


def dist_file(mode, split, md, perm=-1):
    if mode == "age_outlier":
        f = dist_dir / mode / f"Distances_{mode}-voxels_mind-dist-{md}_split-{split}.csv.gz"
    elif mode == "power":
        f = dist_dir / mode / f"Distances_{mode}-voxels_split-{split}.csv.gz"
    else:
        f = (dist_dir / mode /
             f"Distances_{mode}-perm-{perm:04d}_mind-dist-{md}_split-{split}.csv.gz")
    return set(pd.read_csv(f, index_col=0, usecols=[0]).index.astype(str))


rng = np.random.default_rng(0)
log = []
for split in splits:
    for md in mindists:
        sets = {
            "GMV age_outlier": gmv("age_outlier", split, md),
            "GMV power": gmv("power", split, md),
            "Dist age_outlier": dist_file("age_outlier", split, md),
            "Dist power": dist_file("power", split, md),
        }
        for perm in rng.choice(N_PERM_TOTAL, n_null_sample, replace=False):
            sets[f"GMV null {perm}"] = gmv("null_perm5000", split, md, int(perm))
            sets[f"Dist null {perm}"] = dist_file("null_perm5000", split, md, int(perm))
        for name, s in sets.items():
            lost = len(subjects - s)
            if lost:
                log.append((split, md, name, lost))
            subjects &= s
        logger.info(f"split-{split} | {md}mm: {len(subjects)} subjects remaining")

if log:
    print("Subjects lost per feature matrix:")
    print(pd.DataFrame(log, columns=["split", "mindist", "matrix", "n_lost"]).to_string(index=False))

# %%
# 3) stratified split on sorted IDs (diagnosis x sex)

ids = sorted(subjects)
d = dem.loc[ids]
strata = d[LABEL_COL] + "_" + d[SEX_COL]
train_ids, test_ids = train_test_split(
    ids, test_size=0.2, stratify=strata, random_state=SPLIT_SEED)

out = pd.DataFrame({
    "subject": sorted(train_ids) + sorted(test_ids),
    "set": ["train"] * len(train_ids) + ["test"] * len(test_ids),
})
out = out.merge(d[[LABEL_COL, SEX_COL, AGE_COL]], left_on="subject", right_index=True)
out.to_csv(SPLIT_FILE, index=False)
logger.info(f"Saved fixed split to {SPLIT_FILE}")

# %%
# 4) overview

print(pd.crosstab([out["set"], out[LABEL_COL]], out[SEX_COL], margins=True))
print(out.groupby(["set", LABEL_COL])[AGE_COL].agg(["mean", "std"]).round(1))
