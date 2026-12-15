"""OOS performance by sex and field strength.

CONFIG_MODE:
    "significant"  age-outlier settings with OOS p < 0.05 (from 07_00_CV_OOS_null_comparison.py)
    "all"          all 32 age-outlier settings per feature type (64 in total)
Balanced accuracy, sensitivity (AD) and specificity (CN) per group, 95% bootstrap CIs
(resampling within diagnosis), and the CI of the group difference.

Output (COMPARISON_DIR): stratified_performance_sex_fieldstrength_<CONFIG_MODE>.csv
"""
# %%
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score

from agingad.fixed_split_predictions import (CONFOUNDERS, FEATURE_DIRS, FIXEDSPLIT_DIR, MINDISTS,
                                             N_PERM_USE, OUTSEL_SPLITS, PRED_DATASET, PREPROC_DIR,
                                             output_dir)
from agingad.logging_vn import configure_logging, logger

configure_logging()

CONFIG_MODE = "all" 
N_BOOT = 2000
OOS_TAG = "hpall"    
TAG_SFX = f"_{OOS_TAG}" if OOS_TAG else ""
COMPARISON_DIR = FIXEDSPLIT_DIR / "featureset_performance_comparison"
rng = np.random.default_rng(42)

# %%
# settings to analyse

if CONFIG_MODE == "significant":
    nc = pd.read_csv(COMPARISON_DIR / f"null_comparison_OOS_nperm{N_PERM_USE}{TAG_SFX}.csv",
                    dtype={"split": str, "mindist": str})
    nc = nc[(nc["metric"] == "balanced_accuracy") & (nc["age_p"] < 0.05)]
    configs = list(nc[["feature", "split", "mindist", "confounder"]].itertuples(index=False, name=None))
else:
    configs = list(itertools.product(FEATURE_DIRS, OUTSEL_SPLITS, MINDISTS, CONFOUNDERS))
logger.info(f"{len(configs)} settings ({CONFIG_MODE})")

acq = pd.read_csv(PREPROC_DIR / f"{PRED_DATASET}_acquisition_info.tsv", sep="\t", index_col=0)
acq.index = acq.index.astype(str)

# %%


def metrics(y_true, y_pred):
    return {"balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "sensitivity": recall_score(y_true, y_pred, pos_label=1),
            "specificity": recall_score(y_true, y_pred, pos_label=0)}


def stratified(df, col, levels):
    rows, boot = [], {lvl: [] for lvl in levels}
    for lvl in levels:
        d = df[df[col] == lvl]
        point = metrics(d["y_true"], d["y_pred"])
        idx_c = [np.where(d["y_true"].values == c)[0] for c in (0, 1)]
        for _ in range(N_BOOT):
            idx = np.concatenate([rng.choice(ic, len(ic), replace=True) for ic in idx_c])
            boot[lvl].append(metrics(d["y_true"].iloc[idx], d["y_pred"].iloc[idx]))
        row = {"group": f"{col}={lvl}", "n_CN": int((d["y_true"] == 0).sum()),
               "n_AD": int((d["y_true"] == 1).sum())}
        for m, v in point.items():
            vals = [b[m] for b in boot[lvl]]
            row[m] = v
            row[f"{m}_ci"] = f"[{np.percentile(vals, 2.5):.3f}, {np.percentile(vals, 97.5):.3f}]"
        rows.append(row)
    diff = {"group": f"diff {levels[1]} - {levels[0]}"}
    for m in boot[levels[0]][0]:
        dd = np.array([b1[m] - b0[m] for b0, b1 in zip(boot[levels[0]], boot[levels[1]])])
        diff[m] = rows[1][m] - rows[0][m]
        diff[f"{m}_ci"] = f"[{np.percentile(dd, 2.5):.3f}, {np.percentile(dd, 97.5):.3f}]"
        diff[f"{m}_ci_excludes_0"] = (np.percentile(dd, 2.5) > 0) or (np.percentile(dd, 97.5) < 0)
    rows.append(diff)
    return pd.DataFrame(rows)


results = []
for feat, split, md, conf in configs:
    f = output_dir(feat, "OOS", split, md, "age_outlier", conf, tag=OOS_TAG) / "oos_predictions.csv"
    if not f.exists():
        logger.warning(f"missing: {f}")
        continue
    pred = pd.read_csv(f, index_col=0)
    pred.index = pred.index.astype(str)
    df = pred[["y_true", "y_pred"]].join(acq[["sex", "field_strength_T"]])
    df["sex"] = df["sex"].astype(str).str.strip()
    label = f"{feat} | split-{split} | {md}mm | {conf}"
    overall = pd.DataFrame([{"group": "all", "n_CN": int((df.y_true == 0).sum()),
                             "n_AD": int((df.y_true == 1).sum()), **metrics(df.y_true, df.y_pred)}])
    out = pd.concat([overall, stratified(df, "sex", ["F", "M"]),
                     stratified(df.dropna(subset=["field_strength_T"]), "field_strength_T", [1.5, 3.0])])
    results.append(out.assign(setting=label))
    logger.info(f"{label} done")

perf = pd.concat(results, ignore_index=True).set_index("setting")
perf.to_csv(COMPARISON_DIR / f"stratified_performance_sex_fieldstrength_{CONFIG_MODE}{TAG_SFX}.csv")
print(perf.round(3).to_string())
diffs = perf[perf["group"].str.startswith("diff")]
print("\nGroup differences with 95% CI excluding 0:")
print(diffs[[c for c in diffs.columns if c.endswith("excludes_0")] + ["group"]].sum(numeric_only=True))
