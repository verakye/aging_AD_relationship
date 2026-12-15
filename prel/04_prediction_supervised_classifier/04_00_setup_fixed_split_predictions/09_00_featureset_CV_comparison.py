"""Paired comparisons of outer-CV balanced accuracy for the fixed split.

All settings use the same 806 training subjects in the same order and
the same RepeatedStratifiedKFold seed so that the 25 outer folds are identical across feature
types and voxelsets and hence comparable.

Comparisons
    A) feature types: Distances - Average GM          (per voxelset, split, mindist, confounder)
    B) voxelsets:     age-outlier - Power             (per feature type, split, mindist, confounder)

Test: Nadeau-Bengio corrected resampled t-test, TEST variant:
    "repeated" (default): version for repeated k-fold CV (Bouckaert & Frank 2004)
        t = mean(d) / sqrt((1/(k*r) + n_test/n_train) * var(d)),  df = k*r - 1
    "conservative": variance factor 1/k and df = k - 1 (more conservative)
with k = 5 folds, r = 5 repeats, n_test/n_train = 1/(k-1) = 0.25.
Benjamini-Hochberg FDR correction within each comparison family (A: per voxelset; B: per feature),
reported next to the uncorrected p-values (p, p_fdr).

Outputs (COMPARISON_DIR):
    CV_paired_featuretype_<TEST>.csv, CV_paired_voxelset_<TEST>.csv
    plots/CV_paired_featuretype_<voxelset>_<TEST>.pdf, plots/CV_paired_voxelset_<feature>_<TEST>.pdf
"""
# %%
import itertools
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

from agingad.fixed_split_predictions import (CONFOUNDERS, FEATURE_DIRS, FIXEDSPLIT_DIR, MINDISTS,
                                             N_SPLITS_OUTER, OUTSEL_SPLITS, VOXELSETS_OBS, output_dir)
from agingad.logging_vn import configure_logging, logger

configure_logging()

TEST = "repeated"          # "repeated" (Bouckaert & Frank) or "conservative"
COMPARISON_DIR = FIXEDSPLIT_DIR / "featureset_performance_comparison"
PLOT_DIR = COMPARISON_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)
METRIC = "balanced_accuracy"
K = N_SPLITS_OUTER
TEST_TRAIN_RATIO = 1 / (K - 1)


def corrected_ttest(a, b):
    """Nadeau-Bengio corrected resampled t-test on paired fold scores (a - b)."""
    d = np.asarray(a) - np.asarray(b)
    J = len(d)                                   # k * r
    if TEST == "repeated":
        factor, df = 1 / J + TEST_TRAIN_RATIO, J - 1
    else:
        factor, df = 1 / K + TEST_TRAIN_RATIO, K - 1
    se = np.sqrt(factor * d.var(ddof=1))
    t = d.mean() / se
    return t, 2 * stats.t.sf(abs(t), df), d.mean(), se


def fold_scores(feat, split, md, vox, conf):
    f = output_dir(feat, "CV", split, md, vox, conf) / "outer_cv_scores.json"
    return json.loads(f.read_text())[METRIC]["test"] if f.exists() else None


def run(pairs, family_col, out_name):
    rows = []
    for key, (a, b) in pairs:
        if a is None or b is None:
            logger.warning(f"{key}: missing, skipped")
            continue
        t, p, diff, se = corrected_ttest(a, b)
        rows.append({**key, "BA_a": np.mean(a), "BA_b": np.mean(b), "diff_a_minus_b": diff,
                     "se": se, "t": t, "p": p, "n_folds": len(a)})
    out = pd.DataFrame(rows)
    out["p_fdr"] = np.nan
    for _, idx in out.groupby(family_col).groups.items():
        out.loc[idx, "p_fdr"] = multipletests(out.loc[idx, "p"], method="fdr_bh")[1]
    out["n_family"] = out.groupby(family_col)["p"].transform("size")
    out.to_csv(COMPARISON_DIR / f"{out_name}_{TEST}.csv", index=False)
    print(f"\n===== {out_name} ({TEST}) =====")
    print(out.round(3).to_string(index=False))
    return out


def heatmaps(out, family_col, out_name, title):
    for fam, d in out.groupby(family_col):
        d = d.assign(config="split-" + d["split"] + " | " + d["mindist"] + "mm")
        heat = d.pivot(index="config", columns="confounder", values="diff_a_minus_b")[CONFOUNDERS]
        sig = d.pivot(index="config", columns="confounder", values="p")[CONFOUNDERS] < 0.05
        annot = heat.round(3).astype(str) + np.where(sig, "*", "")
        fig, ax = plt.subplots(figsize=(12, 1 + 0.8 * len(heat)))
        sns.heatmap(heat, cmap="RdBu_r", center=0, vmin=-0.08, vmax=0.08, annot=annot, fmt="",
                    cbar_kws={"label": f"Mean BA difference ({title})"}, ax=ax)
        ax.set(title=f"{fam}: {title} (25 paired outer folds; * p<0.05)",
               xlabel="Confounder", ylabel="")
        plt.tight_layout()
        fig.savefig(PLOT_DIR / f"{out_name}_{fam}_{TEST}_uncorr.pdf")
        plt.close(fig)


# %%
# A) feature types: Distances - Average GM

pairs_A = []
for vox, split, md, conf in itertools.product(VOXELSETS_OBS, OUTSEL_SPLITS, MINDISTS, CONFOUNDERS):
    if vox == "power" and md == "5":
        continue  # Power does not depend on mindist
    key = {"voxelset": vox, "split": split, "mindist": md, "confounder": conf,
           "a": "distances", "b": "averageGM"}
    pairs_A.append((key, (fold_scores("distances", split, md, vox, conf),
                          fold_scores("averageGM", split, md, vox, conf))))
out_A = run(pairs_A, "voxelset", "CV_paired_featuretype")
heatmaps(out_A, "voxelset", "CV_paired_featuretype", "Distances - Average GM")

# %%
# B) voxelsets: age-outlier - Power

pairs_B = []
for feat, split, md, conf in itertools.product(FEATURE_DIRS, OUTSEL_SPLITS, MINDISTS, CONFOUNDERS):
    key = {"feature": feat, "split": split, "mindist": md, "confounder": conf,
           "a": "age_outlier", "b": "power"}
    pairs_B.append((key, (fold_scores(feat, split, md, "age_outlier", conf),
                          fold_scores(feat, split, md, "power", conf))))
out_B = run(pairs_B, "feature", "CV_paired_voxelset")
heatmaps(out_B, "feature", "CV_paired_voxelset", "age-outlier - Power")
print("\nage-outlier > Power (mean CV BA):",
      out_B.groupby("feature").apply(lambda d: f"{(d.diff_a_minus_b > 0).sum()}/{len(d)}, "
                                               f"uncorrected p<0.05: {(d.p < 0.05).sum()}").to_string())


# %%
# =============================================================================
# Fig. 3: CV results for all 64 settings (replaces the earlier heatmap section)
#   a) GMV_mean:   hotspots and Power within the null distribution (1000 random voxelsets)
#   b) OCSVM_dist: same
#   c) OCSVM_dist - GMV_mean, paired CV test (comparison A), per split;
#      hotspots 14 mm / 5 mm and Power in one panel
#   d) hotspots - Power, paired CV test (comparison B), per configuration
# columns = split x spacing configuration; y = confounder scenarios
# "*": p < 0.05 ; in c/d differences with p >= 0.05 are drawn faded
# Needs: out_A, out_B (above), null_comparison_CV_nperm<N>.csv and the nulls
# scores null_scores/CV/*.csv written by 07_00....
# =============================================================================
import matplotlib.gridspec as gridspec
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from agingad.fixed_split_predictions import N_PERM_USE

FS, FS_HEAD = 7, 9                 # smallest font / panel headings (pt at print size)
plt.rcParams.update({"font.size": FS, "font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "mathtext.bf": "Arial:bold"})
NULL_C, AGE_C, POW_C = "#8c9a80", "darkred", "orange"        # colours of the 08_00 rug plots
CONF_LABEL = {"none": "none", "age": "age", "globgm": "global GM", "age_globgm": "global GM & age",
              "tiv": "TIV", "globgm_tiv": "global GM & TIV", "age_tiv": "age & TIV",
              "full": "age & global GM & TIV"}
CONFIGS = [(s, m) for s in OUTSEL_SPLITS for m in MINDISTS]       # 50|14, 50|5, 35|14, 35|5
Y = {c: -(i + (0.5 if i >= 4 else 0)) for i, c in enumerate(CONFOUNDERS)}   # small gap before TIV scenarios
TCRIT = stats.t.ppf(0.975, int(out_B["n_folds"].iloc[0]) - 1)   # 95% CI, df = 25 outer folds - 1
NS_ALPHA = 0.3                     # faded: p >= 0.05
MS = 13                            # marker size (scatter, points^2)
LW_CI = 1.0

null_cv = pd.read_csv(COMPARISON_DIR / f"null_comparison_CV_nperm{N_PERM_USE}.csv",
                      dtype={"split": str, "mindist": str})
null_cv = null_cv[null_cv["metric"] == METRIC]


def null_ba(feat, split, md, conf):
    f = (COMPARISON_DIR / "null_scores" / "CV" /
         f"{feat}_split-{split}_mindist-{md}_confound-{conf}_nperm{N_PERM_USE}.csv")
    return pd.read_csv(f, index_col=0)[METRIC].to_numpy()


def row(df, **kw):
    d = df
    for k, v in kw.items():
        d = d[d[k].astype(str) == str(v)]
    return d.iloc[0] if len(d) else None


class VDotted(HandlerBase):
    """Legend handle: vertical dotted line (the threshold is vertical in the plot)."""
    def create_artists(self, legend, orig, x0, y0, w, h, fs, trans):
        return [Line2D([x0 + w / 2] * 2, [y0 - 0.2 * h, y0 + 1.2 * h], color=AGE_C, lw=1.1, ls=":",
                       transform=trans)]


class VTicks(HandlerBase):
    """Legend handle: a few null ticks on the range bar."""
    def create_artists(self, legend, orig, x0, y0, w, h, fs, trans):
        bar = Line2D([x0, x0 + w], [y0 + h / 2] * 2, color=NULL_C, lw=4.5, alpha=.5, transform=trans)
        ticks = [Line2D([x0 + w * f] * 2, [y0, y0 + h], color="0.2", lw=.4, alpha=.6, transform=trans)
                 for f in (.15, .3, .4, .5, .55, .65, .8)]
        return [bar] + ticks


class CIHandle(HandlerBase):
    """Legend handle: marker on a CI line, full colour or faded."""
    def __init__(self, marker, color, fill, alpha):
        super().__init__()
        self.m, self.c, self.f, self.a = marker, color, fill, alpha

    def create_artists(self, legend, orig, x0, y0, w, h, fs, trans):
        y = y0 + h / 2
        return [Line2D([x0, x0 + w], [y, y], color=self.c, lw=LW_CI, alpha=self.a, transform=trans),
                Line2D([x0 + w / 2], [y], marker=self.m, ms=4, mfc=self.c if self.f else "white",
                       mec=self.c, mew=0.9, alpha=self.a, transform=trans)]


def style(ax, first_col):
    ax.set_yticks(list(Y.values()))
    ax.set_yticklabels([CONF_LABEL[c] for c in CONFOUNDERS] if first_col else [], fontsize=FS)
    ax.set_ylim(min(Y.values()) - 0.6, 0.6)
    ax.tick_params(axis="y", length=0, pad=1)
    ax.tick_params(axis="x", labelsize=FS, length=2, pad=1.5, width=0.6)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.6)


def better_zone(ax, label):
    """Grey background where the first set beats the second (difference > 0)."""
    ax.axvspan(0, ax.get_xlim()[1], color="0.92", zorder=0)
    ax.axvline(0, color="k", lw=.6, zorder=1)
    ax.text(0.99, 1.0, label, transform=ax.transAxes, ha="right", va="bottom", fontsize=FS, color="0.35")


def star(ax, x, y, color):
    """significance asterisk drawn as a marker, so it is centred exactly on the row (a text "*" sits raised)"""
    ax.plot(x, y, marker=(6, 2, 0), ms=4.5, mew=0.8, color=color, ls="none", zorder=4, clip_on=False)


def diff_point(ax, r, y, color, marker, fill=True):
    if r is None:
        return
    sig = r["p"] < 0.05
    a = 1.0 if sig else NS_ALPHA
    d, ci = r["diff_a_minus_b"], TCRIT * r["se"]
    ax.plot([d - ci, d + ci], [y, y], color=color, lw=LW_CI * (1.25 if sig else 1), alpha=a, zorder=2)
    ax.scatter(d, y, s=MS, marker=marker, color=color if fill else "white", ec=color, lw=0.9, alpha=a, zorder=3)
    if sig:
        star(ax, d + ci + 0.004, y, color)


_lo = min(null_cv[["age_outlier", "power"]].min().min(), (null_cv.null_mean - 3.5 * null_cv.null_sd).min())
_hi = max(null_cv[["age_outlier", "power"]].max().max(), (null_cv.null_mean + 3.5 * null_cv.null_sd).max())
BA_LIM = (np.floor(_lo * 50) / 50, np.ceil(_hi * 50) / 50 + 0.01)   # room for "*"

# grid rows: title a, a, title b, b, legend a/b, title c, c, legend c, title d, d, legend d
fig = plt.figure(figsize=(7.09, 9.4))
gs = gridspec.GridSpec(11, 4, figure=fig, height_ratios=[.13, 1, .26, 1, .27, .13, 1, .24, .13, 1.12, .24],
                       hspace=0.06, wspace=0.07, left=0.15, right=0.995, top=0.985, bottom=0.0)
ROW = dict(a=1, b=3, leg_ab=4, c=6, leg_c=7, d=9, leg_d=10)
TITLES = []
XLAB = []                 # (axes of a panel row, shared x label)
LEG = dict(loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=FS, handlelength=2.2,
           columnspacing=1.6, handletextpad=0.5, borderaxespad=0)

# a, b) null distributions
for r_i, (feat, name) in enumerate([("averageGM", "a   GMV$_{mean}$: hotspots and Power nodes vs. 1000 random voxelsets"),
                                    ("distances", "b   OCSVM$_{dist}$: hotspots and Power nodes vs. 1000 random voxelsets")]):
    for c_i, (s, m) in enumerate(CONFIGS):
        ax = fig.add_subplot(gs[ROW["ab"[r_i]], c_i])
        for conf in CONFOUNDERS:
            y, nb, r = Y[conf], null_ba(feat, s, m, conf), row(null_cv, feature=feat, split=s, mindist=m, confounder=conf)
            ax.plot([nb.min(), nb.max()], [y, y], color=NULL_C, lw=4.5, alpha=.5, solid_capstyle="butt", zorder=1)
            ax.vlines(nb, y - .3, y + .3, color="0.2", lw=.2, alpha=.05, zorder=1)
            ax.plot([nb.mean()] * 2, [y - .36, y + .36], color="k", lw=0.9, zorder=2)
            ax.plot([np.percentile(nb, 95)] * 2, [y - .42, y + .42], color=AGE_C, lw=1.0, ls=":", zorder=2)
            ax.scatter(r["power"], y, s=MS, color=POW_C, ec="k", lw=.4, zorder=3)
            ax.scatter(r["age_outlier"], y, s=MS, color=AGE_C, ec="k", lw=.4, zorder=4)
            if r["age_p"] < 0.05:
                star(ax, max(r["age_outlier"], nb.max()) + .006, y, AGE_C)
        ax.set_xlim(*BA_LIM)
        style(ax, c_i == 0)
        ax.set_title(f"split-{s} | {m} mm", fontsize=FS, fontweight="bold", pad=2, loc="left")
        if c_i == 0:
            TITLES.append((ax, name))
        if r_i == 1:
            XLAB.append((ax, "Mean outer-CV balanced accuracy"))

_h = fig.add_subplot(gs[ROW["leg_ab"], :]); _h.axis("off")
_hs = [object(), Line2D([], [], color="k", lw=0.9, ls="", marker="|", ms=8, mew=0.9), object(),
       Line2D([], [], marker="o", ls="", mfc=AGE_C, mec="k", ms=4.5, mew=0.4),
       Line2D([], [], marker="o", ls="", mfc=POW_C, mec="k", ms=4.5, mew=0.4)]
_h.legend(_hs, ["null distribution and range", "null mean", "null 95th percentile (p = 0.05)",
                "age-outlier hotspots", "Power nodes"],
          handler_map={_hs[0]: VTicks(), _hs[2]: VDotted()}, ncol=5, **{**LEG, "columnspacing": 1.0, "handlelength": 1.8})

# c) hotspots - Power, per configuration
D_OFF = 0.2
for c_i, (s, m) in enumerate(CONFIGS):
    ax = fig.add_subplot(gs[ROW["c"], c_i])
    ax.set_xlim(-0.09, 0.115)
    better_zone(ax, "hotspots better")
    for conf in CONFOUNDERS:
        diff_point(ax, row(out_B, feature="averageGM", split=s, mindist=m, confounder=conf), Y[conf] + D_OFF, AGE_C, "s", fill=False)
        diff_point(ax, row(out_B, feature="distances", split=s, mindist=m, confounder=conf), Y[conf] - D_OFF, AGE_C, "D")
    style(ax, c_i == 0)
    ax.set_title(f"split-{s} | {m} mm", fontsize=FS, fontweight="bold", pad=2, loc="left")
    XLAB.append((ax, "ΔBA (hotspots − Power), 95% CI"))
    if c_i == 0:
        TITLES.append((ax, "c   Age-outlier hotspots vs. Power nodes"))

_c = [object(), object(), object()]
_lc = fig.add_subplot(gs[ROW["leg_c"], :]); _lc.axis("off")
_lc.legend(_c, ["GMV$_{mean}$", "OCSVM$_{dist}$", "faded: p ≥ 0.05;  *: p < 0.05"],
           handler_map={_c[0]: CIHandle("s", AGE_C, False, 1), _c[1]: CIHandle("D", AGE_C, True, 1),
                        _c[2]: CIHandle("o", "0.4", True, NS_ALPHA)}, ncol=3, **LEG)

# d) OCSVM_dist - GMV_mean, per split
C_OFF = 0.27
for c_i, s in enumerate(OUTSEL_SPLITS):
    ax = fig.add_subplot(gs[ROW["d"], 2 * c_i:2 * c_i + 2])
    ax.set_xlim(-0.11, 0.13)
    better_zone(ax, "OCSVM$_{dist}$ better")
    for conf in CONFOUNDERS:
        y = Y[conf]
        diff_point(ax, row(out_A, voxelset="age_outlier", split=s, mindist="14", confounder=conf), y + C_OFF, AGE_C, "o")
        diff_point(ax, row(out_A, voxelset="age_outlier", split=s, mindist="5", confounder=conf), y, AGE_C, "^")
        diff_point(ax, row(out_A, voxelset="power", split=s, mindist="14", confounder=conf), y - C_OFF, POW_C, "o")
    style(ax, c_i == 0)
    ax.set_title(f"split-{s}", fontsize=FS, fontweight="bold", pad=2, loc="left")
    XLAB.append((ax, "ΔBA (OCSVM$_{dist}$ − GMV$_{mean}$), 95% CI"))
    if c_i == 0:
        TITLES.append((ax, "d   OCSVM$_{dist}$ vs. GMV$_{mean}$ on the same voxelset"))

_d = [object(), object(), object(), object()]
_ld = fig.add_subplot(gs[ROW["leg_d"], :]); _ld.axis("off")
_ld.legend(_d, ["age-outlier hotspots, 14 mm", "age-outlier hotspots, 5 mm", "Power nodes",
                "faded: p ≥ 0.05;  *: p < 0.05"],
           handler_map={_d[0]: CIHandle("o", AGE_C, True, 1), _d[1]: CIHandle("^", AGE_C, True, 1),
                        _d[2]: CIHandle("o", POW_C, True, 1), _d[3]: CIHandle("o", "0.4", True, NS_ALPHA)},
           ncol=4, **LEG)

# one shared x label per panel row, centred under the row (avoids overlapping labels of neighbouring columns)
_rows = {}
for ax, lab in XLAB:
    _rows.setdefault(lab, []).append(ax)
for lab, axs in _rows.items():
    x0 = min(a.get_position().x0 for a in axs); x1 = max(a.get_position().x1 for a in axs)
    y0 = min(a.get_position().y0 for a in axs)
    fig.text((x0 + x1) / 2, y0 - 0.019, lab, ha="center", va="top", fontsize=FS)
for ax, t in TITLES:     # panel headings, left-aligned with the page, above the column titles
    fig.text(0.004, ax.get_position().y1 + 0.016, t, fontsize=FS_HEAD, fontweight="bold", va="bottom")
for ext in ("pdf", "png"):
    fig.savefig(PLOT_DIR / f"Fig4_CV_overview_{TEST}.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig)
