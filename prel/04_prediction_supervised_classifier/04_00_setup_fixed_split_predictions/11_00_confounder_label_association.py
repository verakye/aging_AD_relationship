"""CN vs AD difference in confoudners and sample description.

Comparison using the fixed split there with same training set (n=806) and test set (n=202)
for all settings.

Per sample (all CN+AD in the split, training set, test set):
    Welch t-tests AD vs CN for age, TIV, global GM (Cohen's d, AUC of the variable alone),
    chi-square for sex and field strength.
Plus a descriptive table (mean +- SD / n (%)) per sample and diagnosis for the
demographics supplementary table.

Outputs (COMPARISON_DIR):
    confounder_label_association_fixedsplit.csv
    sample_description_fixedsplit.csv
"""
# %%
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from agingad.fixed_split_predictions import (AGE_COL, FIXEDSPLIT_DIR, GLOBGM_COL, LABEL_COL,
                                             PRED_DATASET, PREPROC_DIR, SEX_COL, TIV_COL,
                                             load_fixed_split)

COMPARISON_DIR = FIXEDSPLIT_DIR / "featureset_performance_comparison"
COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
COVS = {"age": AGE_COL, "TIV": TIV_COL, "global_GM": GLOBGM_COL}

# %%
# data: demographics + global confounds + field strength, restricted to the split subjects

dem = pd.read_csv(PREPROC_DIR / f"{PRED_DATASET}_participants_info.tsv", index_col=0, sep="\t")
glob = pd.read_csv(PREPROC_DIR / f"{PRED_DATASET}_global_confounds.csv", index_col=0)
acq = pd.read_csv(PREPROC_DIR / f"{PRED_DATASET}_acquisition_info.tsv", sep="\t", index_col=0)
for df in (dem, glob, acq):
    df.index = df.index.astype(str)
dem = dem.join(glob, how="inner").join(acq[["field_strength_T"]], how="left")
dem[SEX_COL] = dem[SEX_COL].astype(str).str.strip()

train_ids, test_ids = load_fixed_split()
samples = {"all (split)": dem.loc[train_ids + test_ids],
           "train": dem.loc[train_ids],
           "test": dem.loc[test_ids]}

# %%
# association tests


def cohens_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp


def pct_level(d, col, level):
    ct = pd.crosstab(d[LABEL_COL], d[col])
    return ct, (ct[level] / ct.sum(axis=1) * 100) if level in ct.columns else None


rows = []
for name, d in samples.items():
    is_ad = d[LABEL_COL].eq("AD")
    for var, col in COVS.items():
        ad, cn = d.loc[is_ad, col].dropna(), d.loc[~is_ad, col].dropna()
        t, p = stats.ttest_ind(ad, cn, equal_var=False)
        valid = d[col].notna()
        rows.append({"sample": name, "variable": var, "n_CN": len(cn), "n_AD": len(ad),
                     "mean_CN": cn.mean(), "sd_CN": cn.std(), "mean_AD": ad.mean(), "sd_AD": ad.std(),
                     "statistic": t, "p": p, "cohens_d": cohens_d(ad, cn),
                     "AUC_alone": roc_auc_score(is_ad[valid], d.loc[valid, col])})
    for var, col, level in (("sex (% female)", SEX_COL, "F"),
                            ("field strength (% 3T)", "field_strength_T", 3.0)):
        dd = d.dropna(subset=[col])
        ct, pct = pct_level(dd, col, level)
        chi2, p, *_ = stats.chi2_contingency(ct)
        rows.append({"sample": name, "variable": var, "n_CN": int(ct.loc["CN"].sum()),
                     "n_AD": int(ct.loc["AD"].sum()), "mean_CN": pct["CN"], "mean_AD": pct["AD"],
                     "statistic": chi2, "p": p})

assoc = pd.DataFrame(rows)
assoc.to_csv(COMPARISON_DIR / "confounder_label_association_fixedsplit.csv", index=False)
pd.set_option("display.width", 220)
print(assoc.round(3).to_string(index=False))

# %%
# descriptive table (for the demographics supplementary table)

desc = []
for name, d in samples.items():
    for dx in ("CN", "AD"):
        g = d[d[LABEL_COL] == dx]
        r = {"sample": name, "diagnosis": dx, "n": len(g),
             "age": f"{g[AGE_COL].mean():.1f} ± {g[AGE_COL].std():.1f} "
                    f"({g[AGE_COL].min():.0f}–{g[AGE_COL].max():.0f})",
             "female, n (%)": f"{(g[SEX_COL] == 'F').sum()} ({(g[SEX_COL] == 'F').mean() * 100:.1f})",
             "TIV (ml)": f"{g[TIV_COL].mean():.0f} ± {g[TIV_COL].std():.0f}",
             "global GM (ml)": f"{g[GLOBGM_COL].mean():.0f} ± {g[GLOBGM_COL].std():.0f}",
             "1.5T / 3T, n": f"{(g['field_strength_T'] == 1.5).sum()} / {(g['field_strength_T'] == 3.0).sum()}"}
        desc.append(r)
desc = pd.DataFrame(desc)
desc.to_csv(COMPARISON_DIR / "sample_description_fixedsplit.csv", index=False)
print(desc.to_string(index=False))
