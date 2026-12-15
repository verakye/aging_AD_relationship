"""compare observed voxelsets against null, for all settings, CV and OOS.

Compare for every setting (feature x split x mindist x confounder)
and both stages the age-outlier and Power voxelsets with the first N_PERM_USE
null voxelsets:
    p          = proportion of nulls performing at least as well (one-sided)
    percentile = proportion of nulls performing worse x 100
Scores: OOS = balanced accuracy on the fixed 20% test set (all OOS metrics are kept);
        CV  = mean outer-CV balanced accuracy on the fixed 80% training set.

Outputs (ANALYSIS_DIR = <FIXEDSPLIT_DIR>/analysis):
    null_scores/<stage>/<feature>_split-X_mindist-Y_confound-C.csv
    null_comparison_<stage>_nperm<N>.csv
"""
# %%
import itertools
import json

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from agingad.fixed_split_predictions import (CONFOUNDERS, FEATURE_DIRS, FIXEDSPLIT_DIR,
                                             MINDISTS, N_PERM_USE, NULL_MODE, OUTSEL_SPLITS,
                                             output_dir, perm_suffix)
from agingad.logging_vn import configure_logging, logger

configure_logging()

COMPARISON_DIR = FIXEDSPLIT_DIR / "featureset_performance_comparison"
STAGES = ["OOS", "CV"]
OOS_METRICS = ["balanced_accuracy", "roc_auc", "f1", "precision", "recall"]
CV_METRICS = ["balanced_accuracy"]  # = SCORING_OUTER of the fixed-split CV
# OOS results to compare: None = OOS_predictions (median-BA rule),
# "hpall" = OOS_predictions_hpall (original rule: median rank across five metrics)
OOS_TAG = "hpall"
TAG_SFX = f"_{OOS_TAG}" if OOS_TAG else ""

# %%
# readers


def read_scores(stage, feat, split, md, vox, conf, perm_id=-1):
    """Dict metric -> score for one voxelset (None if the file does not exist)."""
    d = output_dir(feat, stage, split, md, vox, conf, tag=OOS_TAG if stage == "OOS" else None)
    sfx = perm_suffix(vox, perm_id)
    if stage == "OOS":
        f = d / f"oos_scores{sfx}.csv"
        if not f.exists():
            return None
        df = pd.read_csv(f, index_col=0).set_index("metric")
        return df["test"].to_dict()
    f = d / f"outer_cv_scores{sfx}.json"
    if not f.exists():
        return None
    res = json.loads(f.read_text())
    return {m: res[m]["mean"]["test"] for m in CV_METRICS if m in res}


def null_scores(stage, feat, split, md, conf):
    """Scores of the first N_PERM_USE nulls of one setting (cached)."""
    cache = (COMPARISON_DIR / "null_scores" / stage /
             f"{feat}_split-{split}_mindist-{md}_confound-{conf}_nperm{N_PERM_USE}"
             f"{TAG_SFX if stage == 'OOS' else ''}.csv")

    if cache.exists():
        return pd.read_csv(cache, index_col=0)
    rows = {}
    for i in range(N_PERM_USE):
        s = read_scores(stage, feat, split, md, NULL_MODE, conf, i)
        if s is not None:
            rows[i] = s
    df = pd.DataFrame.from_dict(rows, orient="index").rename_axis("perm_id")
    if len(df) == N_PERM_USE:   # cache only complete null distributions
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache)
    return df

# %%
# multiple comparison

def add_fdr(table, family_cols=("metric", "feature"), p_suffix="_p"):
    """BH-FDR per family (metric x feature) for every p-value column; one test per row."""
    out = table.copy()
    for col in [c for c in out.columns if c.endswith(p_suffix)]:
        out[f"{col}_fdr"] = np.nan
        out[f"{col}_n_family"] = 0
        for _, idx in out.groupby(list(family_cols)).groups.items():
            ok = out.loc[idx, col].notna()
            ids = out.loc[idx][ok].index
            out.loc[ids, f"{col}_fdr"] = multipletests(out.loc[ids, col], method="fdr_bh")[1]
            out.loc[ids, f"{col}_n_family"] = len(ids)
        cols = list(out.columns)
        for new in (f"{col}_n_family", f"{col}_fdr"):
            cols.remove(new)
            cols.insert(cols.index(col) + 1, new)
        out = out[cols]
    return out

# %%
# comparison

for stage in STAGES:
    metrics = OOS_METRICS if stage == "OOS" else CV_METRICS
    rows = []
    for feat, split, md, conf in itertools.product(FEATURE_DIRS, OUTSEL_SPLITS, MINDISTS, CONFOUNDERS):
        age = read_scores(stage, feat, split, md, "age_outlier", conf)
        power = read_scores(stage, feat, split, md, "power", conf)
        nulls = null_scores(stage, feat, split, md, conf)
        if age is None or power is None or nulls.empty:
            logger.warning(f"{stage} | {feat} | {split} | {md} | {conf}: results incomplete, skipped")
            continue
        if len(nulls) < N_PERM_USE:
            logger.warning(f"{stage} | {feat} | {split} | {md} | {conf}: only {len(nulls)} nulls")
        for m in metrics:
            nv = nulls[m].dropna().values
            a, p = age[m], power[m]
            rows.append({
                "stage": stage, "feature": feat, "split": split, "mindist": md,
                "confounder": conf, "metric": m,
                "age_outlier": a, "power": p,
                "null_mean": nv.mean(), "null_sd": nv.std(ddof=1),
                "null_p95": np.percentile(nv, 95),
                "age_p": (nv >= a).mean(), "power_p": (nv >= p).mean(),
                "age_percentile": (nv < a).mean() * 100,
                "power_percentile": (nv < p).mean() * 100,
                "n_null": len(nv),
            })
        logger.info(f"{stage} | {feat} | split-{split} | {md}mm | {conf} done")

    out = pd.DataFrame(rows)
    # add FDR correction
    out = add_fdr(out, family_cols=("metric", "feature"), p_suffix="_p")
    # save
    f = COMPARISON_DIR / f"null_comparison_{stage}_nperm{N_PERM_USE}{TAG_SFX if stage == 'OOS' else ''}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(f, index=False)
    logger.info(f"Saved {f} ({len(out)} rows)")

    # Sanity check after running: each age-outlier family should have n_family == 32,
    # each Power family n_family == 16:
    print(out.groupby(["metric", "feature"])[["age_p_n_family", "power_p_n_family"]].max())

    ba = out[out["metric"] == "balanced_accuracy"]
    print(f"\n===== {stage}: balanced accuracy =====")
    print(ba[["feature", "split", "mindist", "confounder", "age_outlier", "age_p", "age_p_fdr", "age_percentile",
              "power", "power_percentile", "null_mean"]].round(3).to_string(index=False))
    # before FDR correction: significant age-outlier settings (p < 0.05) and how many have age-percentile > power-percentile
    print(f"\nSignificant age-outlier settings (p < 0.05): {(ba['age_p'] < 0.05).sum()} / {len(ba)}")
    print(ba.groupby("feature").apply(
        lambda d: pd.Series({"sig": (d["age_p"] < 0.05).sum(),
                             "age>power": (d["age_percentile"] > d["power_percentile"]).sum(),
                             "n": len(d)})).to_string())
    # after FDR correction: significant age-outlier settings (p_fdr < 0.05)
    print(f"\nSignificant age-outlier settings (p_fdr < 0.05): {(ba['age_p_fdr'] < 0.05).sum()} / {len(ba)}")

# %%
