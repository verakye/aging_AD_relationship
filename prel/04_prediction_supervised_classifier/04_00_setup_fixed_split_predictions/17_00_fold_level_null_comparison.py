"""How strongly does a single train/test split decide the null comparison?.

The nested CV of every voxelset (age-outlier, Power, Nulls) used the same 25 outer folds
(RepeatedStratifiedKFold, fixed seed, identical 806 training subjects). Each outer fold is
therefore one train/test split (~645 / ~161 subjects), comparable to the OOS split (806 / 202).
For each setting and each fold k:

    p_k          = share of the Nulls with fold-k BA >= observed fold-k BA   (one-sided)
    percentile_k = share of nulls with fold-k BA < observed fold-k BA x 100

Outputs (COMPARISON_DIR / "fold_level"):
    fold_level_null_comparison.csv
    fold_level_summary.csv
    plots/fold_level_percentiles_<feature>.pdf
"""
# %%
import itertools
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agingad.fixed_split_predictions import (CONFOUNDERS, FEATURE_DIRS, FIXEDSPLIT_DIR, MINDISTS,
                                             N_PERM_USE, NULL_MODE, OUTSEL_SPLITS, output_dir,
                                             perm_suffix)
from agingad.logging_vn import configure_logging, logger

configure_logging()

METRIC = "balanced_accuracy"
N_FOLDS = 25
COMPARISON_DIR = FIXEDSPLIT_DIR / "featureset_performance_comparison"
OUT_DIR = COMPARISON_DIR / "fold_level"
CACHE_DIR = OUT_DIR / "null_fold_scores"
PLOT_DIR = OUT_DIR / "plots"
for d in (OUT_DIR, CACHE_DIR, PLOT_DIR):
    d.mkdir(parents=True, exist_ok=True)


def fold_scores(feat, split, md, vox, conf, perm_id=-1):
    f = output_dir(feat, "CV", split, md, vox, conf) / f"outer_cv_scores{perm_suffix(vox, perm_id)}.json"
    if not f.exists():
        return None
    v = np.asarray(json.loads(f.read_text())[METRIC]["test"], dtype=float)
    if len(v) != N_FOLDS:
        raise ValueError(f"{f}: {len(v)} folds, expected {N_FOLDS}")
    return v


def null_fold_matrix(feat, split, md, conf):
    """(N_PERM_USE x 25) fold BAs of the nulls; cached only when complete."""
    cache = CACHE_DIR / f"{feat}_split-{split}_mindist-{md}_confound-{conf}_nperm{N_PERM_USE}.npy"
    if cache.exists():
        return np.load(cache)
    rows = [fold_scores(feat, split, md, NULL_MODE, conf, i) for i in range(N_PERM_USE)]
    rows = [r for r in rows if r is not None]
    m = np.vstack(rows) if rows else np.empty((0, N_FOLDS))
    if len(m) == N_PERM_USE:
        np.save(cache, m)
    else:
        logger.warning(f"{feat} {split} {md} {conf}: only {len(m)} nulls")
    return m


# %%
fold_rows, summ_rows = [], []
for feat, split, md, conf in itertools.product(FEATURE_DIRS, OUTSEL_SPLITS, MINDISTS, CONFOUNDERS):
    nulls = null_fold_matrix(feat, split, md, conf)
    if len(nulls) == 0:
        continue
    for vox in ("age_outlier", "power"):
        obs = fold_scores(feat, split, md, vox, conf)
        if obs is None:
            logger.warning(f"missing {vox}: {feat} {split} {md} {conf}")
            continue
        p_k = (nulls >= obs[None, :]).mean(axis=0)
        pct_k = (nulls < obs[None, :]).mean(axis=0) * 100
        for k in range(N_FOLDS):
            fold_rows.append({"feature": feat, "split": split, "mindist": md, "confounder": conf,
                              "voxelset": vox, "fold": k, "repeat": k // 5, "BA": obs[k],
                              "null_mean": nulls[:, k].mean(), "p": p_k[k], "percentile": pct_k[k]})
        null_means = nulls.mean(axis=1)
        summ_rows.append({
            "feature": feat, "split": split, "mindist": md, "confounder": conf, "voxelset": vox,
            "n_null": len(nulls),
            "n_folds_p_lt_05": int((p_k < 0.05).sum()), "n_folds": N_FOLDS,
            "pct_folds_p_lt_05": 100 * (p_k < 0.05).mean(),
            "n_folds_above_null_median": int((pct_k > 50).sum()),
            "percentile_median": np.median(pct_k), "percentile_min": pct_k.min(),
            "percentile_max": pct_k.max(),
            "p_mean_of_folds": (null_means >= obs.mean()).mean(),   # = 07_00 CV p
        })
    logger.info(f"{feat} | split-{split} | {md}mm | {conf} done")

folds = pd.DataFrame(fold_rows)
summary = pd.DataFrame(summ_rows)
folds.to_csv(OUT_DIR / "fold_level_null_comparison.csv", index=False)
summary.to_csv(OUT_DIR / "fold_level_summary.csv", index=False)
pd.set_option("display.width", 220)
print(summary[summary.voxelset == "age_outlier"].drop(columns=["voxelset", "n_null", "n_folds"])
      .round(3).to_string(index=False))
print("\nAge-outlier, share of single splits with p < 0.05 (median across settings) per feature:")
print(summary[summary.voxelset == "age_outlier"].groupby("feature")["pct_folds_p_lt_05"]
      .describe()[["min", "50%", "max"]].round(1).to_string())

# %%
# plot: fold-wise percentiles per setting (age-outlier), one panel per split x mindist

for feat in FEATURE_DIRS:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
    for ax, (split, md) in zip(axes.flat, [(s, m) for s in OUTSEL_SPLITS for m in MINDISTS]):
        d = folds[(folds.feature == feat) & (folds.split == split) & (folds.mindist == md)
                  & (folds.voxelset == "age_outlier")]
        if d.empty:
            ax.set_axis_off()
            continue
        for i, conf in enumerate(CONFOUNDERS):
            v = d.loc[d.confounder == conf, "percentile"].values
            ax.scatter(i + np.random.default_rng(i).uniform(-0.18, 0.18, len(v)), v, s=14,
                       color="#780000", alpha=0.6, linewidths=0)
            ax.hlines(np.median(v), i - 0.3, i + 0.3, color="black", lw=2)
            s_row = summary[(summary.feature == feat) & (summary.split == split)
                            & (summary.mindist == md) & (summary.confounder == conf)
                            & (summary.voxelset == "age_outlier")]
            if not s_row.empty:
                ax.text(i, 101, f"{int(s_row.n_folds_p_lt_05.iloc[0])}/25", ha="center",
                        va="bottom", fontsize=8)
        ax.axhline(95, color="#780000", ls=":", lw=1)
        ax.axhline(50, color="grey", ls="--", lw=0.8)
        ax.set_xticks(range(len(CONFOUNDERS)))
        ax.set_xticklabels(CONFOUNDERS, rotation=45, ha="right", fontsize=9)
        ax.set_ylim(0, 108)
        ax.set_title(f"split-{split} | {md} mm", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("Percentile of age-outlier BA within 1000 nulls\n(per outer fold = single split)")
    fig.suptitle(f"{feat}: null comparison per single train/test split (25 outer folds); "
                 "numbers = splits with p < 0.05", fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"fold_level_percentiles_{feat}.pdf")
    plt.close(fig)
logger.info(f"Saved to {OUT_DIR}")
