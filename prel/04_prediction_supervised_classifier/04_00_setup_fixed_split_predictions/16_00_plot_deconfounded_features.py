"""Deconfounded classifier input features in the OOS test set: CN vs AD, age-outlier vs Power.

Descriptive supplementary figure: what the classifier receives after scaling and confound
removal (pipeline fitted on the fixed training set, applied to the fixed test set; saved by
04_00_OOS_classify_AD.py). Per test subject, the features are averaged across the 264 voxels
(-> one value per subject and voxelset). Note: this shows group shifts of the mean, not the
multivariate pattern the classifiers use.

Selection: all four split x mindist configurations, without confounders
("none") and with all confounders ("full"), both feature types.

Outputs (COMPARISON_DIR / "deconfounded_features"):
    deconfounded_features_confound-<c>.pdf
    deconfounded_features_subject_means.csv
    deconfounded_features_cohens_d.csv
    deconfounded_features_stats.csv

Statistics (per setting = feature x split x mindist x confounder):
    m_s      = mean over the 264 voxels of the deconfounded, z-scored feature of subject s
    d        = (mean(m | AD) - mean(m | CN)) / s_pooled,
               s_pooled = sqrt(((n_AD - 1) var_AD + (n_CN - 1) var_CN) / (n_AD + n_CN - 2)),
               variances with ddof = 1 (Cohen's d of Student's two-sample t-test)
    test     = Welch t-test of m between AD and CN (scipy.stats.ttest_ind, equal_var=False)
    d CI     = 2000 bootstrap resamples of subjects within diagnosis, percentile 95% CI
    delta_d  = d(age-outlier) - d(Power); the same subjects enter both voxelsets, so both d are
               computed on the SAME bootstrap resample (paired); two-sided bootstrap p =
               2 * min(P(delta_d* <= 0), P(delta_d* >= 0)). Negative delta_d = larger AD shift
               at the age-outlier hotspots.
"""
# %%
import itertools
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from agingad.fixed_split_predictions import (FIXEDSPLIT_DIR, LABEL_COL, MINDISTS, OUTSEL_SPLITS,
                                             PRED_DATASET, PREPROC_DIR, output_dir)
from agingad.logging_vn import configure_logging, logger

configure_logging()

FEATURES = {"averageGM": "GMV$_{mean}$", "distances": "OCSVM$_{dist}$"}
CONFOUNDERS_PLOT = ["none", "full"]
VOXELSETS = {"age_outlier": "Age-outlier", "power": "Power"}
COLORS = {("age_outlier", "CN"): "#C98A84", ("age_outlier", "AD"): "#780000",
          ("power", "CN"): "#FFD18A", ("power", "AD"): "#FCA311"}
RNG = np.random.default_rng(42)
N_BOOT = 2000

COMPARISON_DIR = FIXEDSPLIT_DIR / "featureset_performance_comparison"
OUT_DIR = COMPARISON_DIR / "deconfounded_features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SET = sys.argv[1] if len(sys.argv) > 1 else "test"
assert SET in ("test", "train")
SFX = "" if SET == "test" else "_train"

dem = pd.read_csv(PREPROC_DIR / f"{PRED_DATASET}_participants_info.tsv", index_col=0, sep="\t")
dem.index = dem.index.astype(str)


def features_file(feat, split, md, vox, conf):
    d = output_dir(feat, "OOS", split, md, vox, conf)
    return d / f"deconfounded_features_OOS_{SET}_split-{split}_mindist-{md}_confounder-{conf}.csv.gz"


def load_subject_means(feat, split, md, vox, conf):
    f = features_file(feat, split, md, vox, conf)
    if not f.exists() and vox == "power":
        # Power does not depend on mindist; use the file of the other mindist if needed
        for md_alt in MINDISTS:
            if features_file(feat, split, md_alt, vox, conf).exists():
                f = features_file(feat, split, md_alt, vox, conf)
                break
    if not f.exists():
        logger.warning(f"missing: {f}")
        return None
    X = pd.read_csv(f, index_col=0)
    X.index = X.index.astype(str)
    if X.shape[1] != 264:
        raise ValueError(f"{f}: expected 264 voxel columns, got {X.shape[1]}")
    out = pd.DataFrame({"value": X.mean(axis=1)})
    out["diagnosis"] = dem.loc[out.index, LABEL_COL].values
    if not set(out["diagnosis"]) <= {"CN", "AD"}:
        raise ValueError(f"{f}: unexpected diagnoses {set(out['diagnosis'])}")
    return out


def cohens_d(ad, cn):
    na, nc = len(ad), len(cn)
    sp = np.sqrt(((na - 1) * ad.var(ddof=1) + (nc - 1) * cn.var(ddof=1)) / (na + nc - 2))
    return (ad.mean() - cn.mean()) / sp


# %%
# collect

rows = []
for feat, split, md, conf, vox in itertools.product(FEATURES, OUTSEL_SPLITS, MINDISTS,
                                                    CONFOUNDERS_PLOT, VOXELSETS):
    m = load_subject_means(feat, split, md, vox, conf)
    if m is None:
        continue
    rows.append(m.assign(feature=feat, split=split, mindist=md, confounder=conf, voxelset=vox)
                 .rename_axis("subject").reset_index())
means = pd.concat(rows, ignore_index=True)
means.to_csv(OUT_DIR / f"deconfounded_features_subject_means{SFX}.csv", index=False)

d_rows = []
for key, g in means.groupby(["feature", "split", "mindist", "confounder", "voxelset"]):
    ad, cn = g.loc[g.diagnosis == "AD", "value"], g.loc[g.diagnosis == "CN", "value"]
    d_rows.append(dict(zip(["feature", "split", "mindist", "confounder", "voxelset"], key),
                       n_CN=len(cn), n_AD=len(ad), mean_CN=cn.mean(), mean_AD=ad.mean(),
                       cohens_d_AD_minus_CN=cohens_d(ad, cn)))
d_table = pd.DataFrame(d_rows)
d_table.to_csv(OUT_DIR / f"deconfounded_features_cohens_d{SFX}.csv", index=False)
print(d_table.round(3).to_string(index=False))

# %%
# statistics: Welch t-test per voxelset, bootstrap CI of d, paired bootstrap of d difference

boot_rng = np.random.default_rng(1)
st_rows = []
for key, g in means.groupby(["feature", "split", "mindist", "confounder"]):
    wide = g.pivot(index="subject", columns="voxelset", values="value")
    if not set(VOXELSETS) <= set(wide.columns):
        continue
    dxs = g.drop_duplicates("subject").set_index("subject").loc[wide.index, "diagnosis"]
    wide = wide.dropna()
    dxs = dxs.loc[wide.index]
    idx_ad, idx_cn = np.where(dxs.values == "AD")[0], np.where(dxs.values == "CN")[0]
    row = dict(zip(["feature", "split", "mindist", "confounder"], key),
               n_AD=len(idx_ad), n_CN=len(idx_cn))
    boot = {v: np.empty(N_BOOT) for v in VOXELSETS}
    for b in range(N_BOOT):
        ia = boot_rng.choice(idx_ad, len(idx_ad), replace=True)
        ic = boot_rng.choice(idx_cn, len(idx_cn), replace=True)
        for v in VOXELSETS:
            x = wide[v].values
            boot[v][b] = cohens_d(pd.Series(x[ia]), pd.Series(x[ic]))
    for v in VOXELSETS:
        x = wide[v].values
        t, p = stats.ttest_ind(x[idx_ad], x[idx_cn], equal_var=False)
        row.update({f"d_{v}": cohens_d(pd.Series(x[idx_ad]), pd.Series(x[idx_cn])),
                    f"d_{v}_ci_low": np.percentile(boot[v], 2.5),
                    f"d_{v}_ci_high": np.percentile(boot[v], 97.5),
                    f"welch_t_{v}": t, f"welch_p_{v}": p})
    delta = boot["age_outlier"] - boot["power"]
    row.update({"delta_d_age_minus_power": row["d_age_outlier"] - row["d_power"],
                "delta_d_ci_low": np.percentile(delta, 2.5),
                "delta_d_ci_high": np.percentile(delta, 97.5),
                "delta_d_p_boot": min(1.0, 2 * min((delta <= 0).mean(), (delta >= 0).mean()))})
    st_rows.append(row)
stats_table = pd.DataFrame(st_rows)
stats_table.to_csv(OUT_DIR / f"deconfounded_features_stats{SFX}.csv", index=False)
print(stats_table[["feature", "split", "mindist", "confounder", "d_age_outlier", "d_power",
                   "delta_d_age_minus_power", "delta_d_ci_low", "delta_d_ci_high",
                   "delta_d_p_boot"]].round(3).to_string(index=False))

# %%
# plot: one figure per confounder scenario

configs = [(s, md) for s in OUTSEL_SPLITS for md in MINDISTS]
groups = [(v, dx) for v in VOXELSETS for dx in ("CN", "AD")]
positions = [0, 1, 2.6, 3.6]

for conf in CONFOUNDERS_PLOT:
    fig, axes = plt.subplots(len(FEATURES), len(configs), figsize=(4.2 * len(configs), 4.2 * len(FEATURES)),
                             sharey="row", squeeze=False)
    for r, feat in enumerate(FEATURES):
        for c, (split, md) in enumerate(configs):
            ax = axes[r, c]
            sub = means[(means.feature == feat) & (means.split == split) & (means.mindist == md)
                        & (means.confounder == conf)]
            if sub.empty:
                ax.set_axis_off()
                continue
            for pos, (vox, dx) in zip(positions, groups):
                vals = sub.loc[(sub.voxelset == vox) & (sub.diagnosis == dx), "value"].values
                if len(vals) < 2:
                    continue
                parts = ax.violinplot(vals, positions=[pos], widths=0.8, showextrema=False)
                for body in parts["bodies"]:
                    body.set_facecolor(COLORS[(vox, dx)])
                    body.set_edgecolor("none")
                    body.set_alpha(0.85)
                ax.scatter(pos + RNG.uniform(-0.12, 0.12, len(vals)), vals, s=4, color="black",
                           alpha=0.25, linewidths=0)
                ax.hlines(np.median(vals), pos - 0.25, pos + 0.25, color="black", lw=1.5)
            # Cohen's d per voxelset
            for vox, xpos in zip(VOXELSETS, (0.5, 3.1)):
                row = d_table[(d_table.feature == feat) & (d_table.split == split)
                              & (d_table.mindist == md) & (d_table.confounder == conf)
                              & (d_table.voxelset == vox)]
                if not row.empty:
                    ax.text(xpos, 1.0, f"d = {row.cohens_d_AD_minus_CN.iloc[0]:.2f}",
                            transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9)
            ax.axhline(0, color="grey", ls="--", lw=0.8)
            ax.set_xticks(positions)
            ax.set_xticklabels([f"{VOXELSETS[v]}\n{dx}" for v, dx in groups], fontsize=9)
            if r == 0:
                ax.set_title(f"split-{split} | {md} mm\n", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{FEATURES[feat]}\nmean across voxels (z, deconfounded)", fontsize=10)
    fig.suptitle(f"Classifier input features in the {SET} set (n = {means.subject.nunique()}), confounders: {conf}",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"deconfounded_features_confound-{conf}{SFX}.pdf")
    plt.close(fig)
    logger.info(f"Saved {OUT_DIR / f'deconfounded_features_confound-{conf}{SFX}.pdf'}")

