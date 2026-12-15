"""Test acquisition effects on OCSVM decision distances within ADNI CN.

Test within ADNI CN group whether OCSVMdist differs by field
strength, phase and site. For each age-outlier voxelset configuration, the
per-subject mean OCSVM distance and outlier rate
are tested against each acquisition factor separately, controlling for age
and sex (nested OLS models, F-test, adjusted delta R2, level-wise coefficients).

Notes
-----
- Field strength is fully determined by study phase in ADNI (ADNI1: 1.5T,
  ADNIGO/2/3: 3T), so its test equals the contrast ADNI1 vs later phases.
  Phase is additionally tested within 3T subjects only (protocol differences
  at equal field strength).
- ADNIGO and ADNI2 share the same MRI protocol and are merged.
"""

# %%
# imports
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests

from agingad.logging_vn import configure_logging, logger

configure_logging()

# %%
# settings

configs = [("50", 14), ("50", 5), ("35", 14), ("35", 5)]  # (split, mindist)
mode = "age_outlier"
outsel_dataset_name = "SALD"
pred_dataset_name = "ADNI_JD"

# columns in the acquisition table (from extract_adni_acquisition_metadata.py)
col_age = "age_bl"
col_sex = "sex"
col_site = "site"
col_phase = "ORIGPROT"
col_fs = "field_strength_T"
col_dx = "diagnosis_sc"

phase_merge = {"ADNIGO": "ADNIGO/2", "ADNI2": "ADNIGO/2"}  # same MRI protocol
min_site_n = 5  # sites with fewer CN subjects are merged into "other"
outcomes = {"mean_distance": "Mean OCSVM distance", "outlier_rate": "Outlier rate"}

level_order = {
    "phase": ["ADNI1", "ADNIGO/2", "ADNI3"],
    "field_strength": ["1.5T", "3.0T"],
}

# directories
results_dir = (Path(__file__).resolve().parents[3] / "results")
preproc_dir = results_dir / "01_preproc_derivatives"
acq_fname = preproc_dir / f"{pred_dataset_name}_acquisition_info.tsv"
pred_cc_dir = (
    results_dir / "02_OCSVM" / "cross_cohort_prediction"
    / f"{outsel_dataset_name}_to_{pred_dataset_name}" / mode
)
out_dir = (
    results_dir / "02_OCSVM" / "OCSVMdist_acquisition_effects_within_ADNI_CN"
    / f"{outsel_dataset_name}_to_{pred_dataset_name}"
)
out_dir.mkdir(parents=True, exist_ok=True)


# %%
# helpers

def icc_oneway(resid, groups):
    """ICC(1) from one-way ANOVA (unbalanced groups), truncated at 0."""
    d = pd.DataFrame({"r": np.asarray(resid), "g": np.asarray(groups)})
    n_total, k = len(d), d["g"].nunique()
    n_i = d["g"].value_counts()
    group_means = d.groupby("g")["r"].transform("mean")
    msb = ((d.groupby("g")["r"].mean() - d["r"].mean()) ** 2 * n_i).sum() / (k - 1)
    msw = ((d["r"] - group_means) ** 2).sum() / (n_total - k)
    n0 = (n_total - (n_i ** 2).sum() / n_total) / (k - 1)
    return max(0.0, (msb - msw) / (msb + (n0 - 1) * msw))


def test_factor(data, outcome, factor, reference):
    """Nested OLS test of one acquisition factor beyond age and sex.

    Returns a summary dict and a DataFrame of level-wise coefficients
    (difference to the reference level, adjusted for age and sex).
    """
    base = smf.ols(f"{outcome} ~ age + C(sex)", data=data).fit()
    term = f"C({factor}, Treatment({reference!r}))"
    full = smf.ols(f"{outcome} ~ age + C(sex) + {term}", data=data).fit()
    test = anova_lm(base, full)
    summary = {
        "n": int(full.nobs),
        "n_levels": data[factor].nunique(),
        "F": test["F"].iloc[1],
        "df_num": test["df_diff"].iloc[1],
        "df_den": test["df_resid"].iloc[1],
        "p": test["Pr(>F)"].iloc[1],
        "delta_R2_adj": full.rsquared_adj - base.rsquared_adj,
        "ICC": icc_oneway(base.resid, data.loc[base.resid.index, factor]),
    }
    ci = full.conf_int()
    coefs = pd.DataFrame({
        "level": [t.split("[T.")[1].rstrip("]") for t in full.params.index if t.startswith(term)],
        "coef": [full.params[t] for t in full.params.index if t.startswith(term)],
        "ci_low": [ci.loc[t, 0] for t in full.params.index if t.startswith(term)],
        "ci_high": [ci.loc[t, 1] for t in full.params.index if t.startswith(term)],
        "p": [full.pvalues[t] for t in full.params.index if t.startswith(term)],
    })
    coefs["reference"] = reference
    return summary, coefs


# %%
# load acquisition table and select ADNI CN

sep = "\t" if acq_fname.suffix == ".tsv" else ","
acq = pd.read_csv(acq_fname, sep=sep, index_col=0)
cn = acq[acq[col_dx] == "CN"].copy()

cn_info = pd.DataFrame({
    "age": cn[col_age],
    "sex": cn[col_sex].astype(str).str.strip(),
    "phase": cn[col_phase].replace(phase_merge),
    "field_strength": cn[col_fs].map(lambda v: f"{v:.1f}T" if pd.notna(v) else np.nan),
    "site": cn[col_site].astype(str),
}, index=cn.index)

# merge small sites
site_n = cn_info["site"].value_counts()
cn_info["site"] = cn_info["site"].where(cn_info["site"].map(site_n) >= min_site_n, "other")

n_before = len(cn_info)
cn_info = cn_info.dropna()
logger.info(f"ADNI CN: {n_before} subjects, {len(cn_info)} with complete covariates")

# descriptives of the acquisition factors
descr = {
    "phase": cn_info["phase"].value_counts(),
    "field_strength": cn_info["field_strength"].value_counts(),
    "n_site_groups": cn_info["site"].nunique(),
}
logger.info(f"Acquisition factors in ADNI CN:\n{descr}")
logger.info(f"Phase x field strength:\n{pd.crosstab(cn_info['phase'], cn_info['field_strength'])}")
cn_info.groupby(["phase", "field_strength"]).agg(
    n=("age", "size"), age_mean=("age", "mean"), age_sd=("age", "std"),
    pct_male=("sex", lambda s: 100 * (s == "M").mean()),
).to_csv(out_dir / "descriptives_acquisition_factors_ADNI_CN.csv")

# reference levels
ref_phase = "ADNI1"
ref_fs = "1.5T"
ref_site = cn_info["site"].value_counts().index[0]  # largest site as reference

# %%
# tests per configuration, outcome and factor

all_tests, all_coefs, resid_store = [], [], {}
for split, mindist in configs:
    cfg = f"mind-dist-{mindist}_split-{split}"
    dist_fname = pred_cc_dir / f"Distances_{mode}-voxels_{cfg}.csv.gz"
    distances = pd.read_csv(dist_fname, compression="gzip", index_col=0)

    common = cn_info.index.intersection(distances.index)
    data = cn_info.loc[common].copy()
    data["mean_distance"] = distances.loc[common].mean(axis=1)
    data["outlier_rate"] = (distances.loc[common] < 0).mean(axis=1)
    logger.info(f"{cfg}: {len(data)} ADNI CN subjects with distances")

    data_3t = data[data["field_strength"] == "3.0T"]
    factor_specs = [
        ("site", data, "site", ref_site),
        ("phase", data, "phase", ref_phase),
        ("field_strength", data, "field_strength", ref_fs),
        ("phase_within_3T", data_3t, "phase", data_3t["phase"].value_counts().index[0]),
    ]

    for outcome in outcomes:
        base = smf.ols(f"{outcome} ~ age + C(sex)", data=data).fit()
        resid_store[(cfg, outcome)] = data.assign(resid=base.resid)

        for label, d, factor, ref in factor_specs:
            if d[factor].nunique() < 2:
                logger.warning(f"{cfg} | {outcome} | {label}: <2 levels, skipped")
                continue
            summary, coefs = test_factor(d, outcome, factor, ref)
            all_tests.append(
                {"config": cfg, "outcome": outcome, "factor": label,
                "age_slope_base": base.params["age"], **summary}
                )
            all_coefs.append(coefs.assign(config=cfg, outcome=outcome, factor=label))

tests = pd.DataFrame(all_tests)
coefs = pd.concat(all_coefs, ignore_index=True)

# ICC is only meaningful for site (many groups); drop it elsewhere
tests.loc[tests["factor"] != "site", "ICC"] = np.nan

# multiple testing: Holm across all configurations x outcomes x factors
tests["p_holm"] = multipletests(tests["p"], method="holm")[1]
logger.info(f"Acquisition effects within ADNI CN:\n{tests.round(4)}")

tests.to_csv(out_dir / "OCSVMdist_acquisition_effects_tests_ADNI_CN.csv", index=False)
coefs.to_csv(out_dir / "OCSVMdist_acquisition_effects_coefficients_ADNI_CN.csv", index=False)

# %%
# distirbution of share of 1.5T subjects with CN or AD diagnosis

print(pd.crosstab(acq["diagnosis_sc"], acq["field_strength_T"], normalize="index"))

# %%
# figure: age- and sex-adjusted residuals by phase, field strength and site

def test_label(cfg, outcome, factor):
    """Short annotation from the tests table."""
    row = tests[(tests["config"] == cfg) & (tests["outcome"] == outcome) & (tests["factor"] == factor)].iloc[0]
    p = row["p_holm"]
    p_txt = "p$_{Holm}$ < 0.001" if p < 0.001 else f"p$_{{Holm}}$ = {p:.3f}"
    txt = f"{p_txt}, adj. ΔR² = {100 * row['delta_R2_adj']:.1f}%"
    if factor == "site":
        txt += f", ICC = {row['ICC']:.2f}"
    return txt


for outcome, label in outcomes.items():
    fig, axes = plt.subplots(len(configs), 3, figsize=(13, 3.2 * len(configs)), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 0.7, 1.6]})
    for row, (split, mindist) in enumerate(configs):
        cfg = f"mind-dist-{mindist}_split-{split}"
        d = resid_store[(cfg, outcome)]

        # phase and field strength: boxplots
        for col, factor in enumerate(["phase", "field_strength"]):
            ax = axes[row, col]
            levels = [lvl for lvl in level_order[factor] if lvl in d[factor].unique()]
            groups = [d.loc[d[factor] == lvl, "resid"] for lvl in levels]
            ax.boxplot(groups, showfliers=False)
            for i, g in enumerate(groups, start=1):
                ax.scatter(np.random.normal(i, 0.06, len(g)), g, s=4, alpha=0.3, color="#14213d")
            ax.set_xticks(range(1, len(levels) + 1))
            ax.set_xticklabels([f"{lvl}\n(n={len(g)})" for lvl, g in zip(levels, groups)], fontsize=8)
            ax.axhline(0, color="grey", ls="--", lw=1)
            ax.set_title(f"split-{split} | {mindist} mm: {factor.replace('_', ' ')}\n"
                         f"{test_label(cfg, outcome, factor)}", fontsize=8)
            if col == 0:
                ax.set_ylabel(f"{label}\n(residual: age, sex)", fontsize=8)

        # site: caterpillar plot of mean residual per site (95% CI), sorted
        ax = axes[row, 2]
        site_stats = d.groupby("site").agg(
            mean=("resid", "mean"), sd=("resid", "std"), n=("resid", "size"),
            share_15T=("field_strength", lambda s: (s == "1.5T").mean()),
        ).sort_values("mean")
        site_stats["ci"] = 1.96 * site_stats["sd"] / np.sqrt(site_stats["n"])
        x = np.arange(len(site_stats))
        colors = np.where(site_stats["share_15T"] > 0.5, "#780000", "#14213d")
        ax.errorbar(x, site_stats["mean"], yerr=site_stats["ci"], fmt="none",
                    ecolor="grey", elinewidth=0.8, alpha=0.6)
        ax.scatter(x, site_stats["mean"], s=8 + site_stats["n"], c=colors, zorder=3)
        ax.axhline(0, color="grey", ls="--", lw=1)
        ax.set_xticks([])
        ax.set_xlabel(f"Sites, sorted by mean (n = {len(site_stats)} site groups)", fontsize=8)
        ax.set_title(f"split-{split} | {mindist} mm: site\n{test_label(cfg, outcome, 'site')}", fontsize=8)
        if row == 0:
            ax.scatter([], [], c="#780000", s=20, label="mostly 1.5T")
            ax.scatter([], [], c="#14213d", s=20, label="mostly 3T")
            ax.legend(frameon=False, fontsize=7, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / f"OCSVMdist_acquisition_effects_{outcome}_ADNI_CN.pdf")
    plt.close(fig)