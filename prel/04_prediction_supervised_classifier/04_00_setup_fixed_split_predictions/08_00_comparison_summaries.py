"""Create percentile tables, CV vs OOS comparison and rug plots.

Needs the outputs of 07_00_CV_OOS_null_comparisons.py.

Outputs (COMPARISON_DIR):
    percentiles_<stage>_nperm<N>.csv
    percentile_ranges_<stage>_nperm<N>.csv
    cv_vs_oos_nperm<N>.csv
    plots/rug_<stage>_<confounder set>_nperm<N>.pdf
    plots/cv_vs_oos_percentiles_nperm<N>.pdf
"""
# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from agingad.fixed_split_predictions import FIXEDSPLIT_DIR, N_PERM_USE
from agingad.logging_vn import configure_logging, logger

configure_logging()

COMPARISON_DIR = FIXEDSPLIT_DIR / "featureset_performance_comparison"
PLOT_DIR = COMPARISON_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)
FEATURE_LABELS = {"averageGM": "Average GM", "distances": "Distances"}
KEYS = ["feature", "split", "mindist", "confounder"]
OOS_TAG = "hpall"
TAG_SFX = f"_{OOS_TAG}" if OOS_TAG else ""

def sfx(stage):
    """Suffix only for OOS files (CV does not depend on the hyperparameter rule)."""
    return TAG_SFX if stage == "OOS" else ""

# %%
# load null comparison results (BA only)

res = {}
for stage in ("OOS", "CV"):
    f = COMPARISON_DIR / f"null_comparison_{stage}_nperm{N_PERM_USE}{sfx(stage)}.csv"
    df = pd.read_csv(f, dtype={"split": str, "mindist": str})
    res[stage] = df[df["metric"] == "balanced_accuracy"].reset_index(drop=True)

# %%
# percentile tables and counts

for stage, df in res.items():
    tab = df[KEYS + ["age_outlier", "age_p", "age_percentile", "power", "power_p",
                     "power_percentile", "null_mean", "null_sd"]]
    tab.to_csv(COMPARISON_DIR / f"percentiles_{stage}_nperm{N_PERM_USE}{sfx(stage)}.csv", index=False)
    rng = df.groupby(["split", "mindist", "feature"])["age_percentile"].agg(["min", "median", "max"])
    rng.to_csv(COMPARISON_DIR / f"percentile_ranges_{stage}_nperm{N_PERM_USE}{sfx(stage)}.csv")
    print(f"\n===== {stage} =====")
    print(f"age-outlier significant (p<0.05): {(df['age_p'] < 0.05).sum()} / {len(df)}")
    print(f"Power significant (p<0.05):       {(df['power_p'] < 0.05).sum()} / {len(df)}")
    print(f"age-outlier > Power (percentile): {(df['age_percentile'] > df['power_percentile']).sum()} / {len(df)}")
    print(df.groupby("feature").apply(lambda d: pd.Series({
        "sig": (d["age_p"] < 0.05).sum(),
        "age>power": (d["age_percentile"] > d["power_percentile"]).sum(),
        "BA_min": d["age_outlier"].min(), "BA_max": d["age_outlier"].max()})).round(3).to_string())
    print(rng.round(1).to_string())
    print("\nSignificant settings:")
    print(tab[tab["age_p"] < 0.05].round(3).to_string(index=False))

# %%
# CV vs OOS

comp = res["OOS"][KEYS + ["age_outlier", "age_p", "age_percentile", "power_percentile"]].merge(
    res["CV"][KEYS + ["age_outlier", "age_p", "age_percentile", "power_percentile"]],
    on=KEYS, suffixes=("_OOS", "_CV"))
comp["sig_OOS"] = comp["age_p_OOS"] < 0.05
comp["sig_CV"] = comp["age_p_CV"] < 0.05
comp.to_csv(COMPARISON_DIR / f"cv_vs_oos_nperm{N_PERM_USE}{TAG_SFX}.csv", index=False)
r = comp[["age_percentile_OOS", "age_percentile_CV"]].corr(method="spearman").iloc[0, 1]
print(f"\nCV vs OOS: Spearman r of age-outlier percentiles = {r:.2f}; "
      f"agreement in significance {(comp['sig_OOS'] == comp['sig_CV']).sum()} / {len(comp)}")
print(comp.groupby("feature")[["sig_OOS", "sig_CV"]].sum().to_string())

fig, ax = plt.subplots(figsize=(6.5, 6))
colors = {"averageGM": "#780000", "distances": "#283618"}
markers = {"50": "o", "35": "s"}
for (feat, split), d in comp.groupby(["feature", "split"]):
    ax.scatter(d["age_percentile_OOS"], d["age_percentile_CV"], c=colors[feat], marker=markers[split],
               s=60, alpha=0.8, edgecolor="black", linewidth=0.4,
               label=f"{FEATURE_LABELS[feat]} | split-{split}")
ax.plot([0, 100], [0, 100], color="grey", lw=1, ls="--", zorder=0)
ax.axhline(95, color="#780000", lw=1, ls=":")
ax.axvline(95, color="#780000", lw=1, ls=":")
ax.set(xlim=(0, 101), ylim=(0, 101),
       xlabel="Percentile within null distribution (OOS, fixed 20% test set)",
       ylabel="Percentile within null distribution (nested CV, fixed 80%)",
       title=f"Age-outlier voxelsets: CV vs OOS (Spearman r = {r:.2f})")
ax.legend(frameon=False, fontsize=9, loc="lower right")
plt.tight_layout()
fig.savefig(PLOT_DIR / f"cv_vs_oos_percentiles_nperm{N_PERM_USE}{TAG_SFX}.pdf")
plt.close(fig)

# %%
# rug plots per stage and confounder set

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial"})
fontsize = 22
layout_map = {(0, 0): ("50", "14"), (0, 1): ("50", "5"), (1, 0): ("35", "14"), (1, 1): ("35", "5")}
confounder_sets = {
    "original": {"none": (0, 0), "age": (0, 1), "globgm": (1, 0), "age_globgm": (1, 1)},
    "inclTIV": {"tiv": (0, 0), "globgm_tiv": (0, 1), "age_tiv": (1, 0), "full": (1, 1)},
}
display = {"none": "none", "age": "age", "globgm": "global GM", "age_globgm": "global GM & age",
           "tiv": "TIV", "globgm_tiv": "global GM & TIV", "age_tiv": "age & TIV",
           "full": "age & global GM & TIV"}


def load_nulls(stage, feat, split, md, conf):
    f = (COMPARISON_DIR / "null_scores" / stage /
         f"{feat}_split-{split}_mindist-{md}_confound-{conf}_nperm{N_PERM_USE}{sfx(stage)}.csv")
    return pd.read_csv(f, index_col=0)["balanced_accuracy"].values if f.exists() else None


for stage, df in res.items():
    nulls = {(f, s, m, c): load_nulls(stage, f, s, m, c)
             for f, s, m, c in df[KEYS].itertuples(index=False)}
    vals = np.concatenate([v for v in nulls.values() if v is not None]
                          + [df["age_outlier"].values, df["power"].values])
    # x_lo, x_hi = np.floor(vals.min() * 20) / 20, np.ceil(vals.max() * 20) / 20
    x_lo = 0.60
    x_hi = 0.95
    ticks = np.round(np.arange(np.ceil(x_lo * 10) / 10, x_hi + 1e-9, 0.1), 2)

    for set_name, positions in confounder_sets.items():
        fig = plt.figure(figsize=(19, 15))
        subfigs = fig.subfigures(2, 2, hspace=-0.02, wspace=-0.13)
        for (r_, c_), (split, md) in layout_map.items():
            sf = subfigs[r_, c_]
            sf.suptitle(f"Split-{split} | {md}mm", weight="bold", fontsize=fontsize, y=0.98)
            axes = sf.subplots(4, 2, sharex=True, sharey=True)
            sf.subplots_adjust(hspace=0.45, wspace=0.08)
            for ax in axes.flat:
                ax.set_ylim(-0.17, 0.1)
                ax.set_yticks([])
                ax.set_xlim(x_lo, x_hi)
                ax.set_xticks(ticks)
                ax.set_xticklabels([f"{t:.1f}" for t in ticks])
                for side in ("left", "right", "top"):
                    ax.spines[side].set_visible(False)
                ax.tick_params(axis="x", labelsize=fontsize)
            for feat in FEATURE_LABELS:
                off = 0 if feat == "averageGM" else 2
                for conf, (pr, pc) in positions.items():
                    ax = axes[off + pr, pc]
                    ax.set_title(display[conf], fontsize=fontsize, pad=0)
                    st = df[(df.feature == feat) & (df.split == split) & (df.mindist == md)
                            & (df.confounder == conf)]
                    nv = nulls.get((feat, split, md, conf))
                    if st.empty or nv is None:
                        continue
                    st = st.iloc[0]
                    ax.vlines(nv, -0.05, 0.05, color="#283618", alpha=0.03, linewidth=0.4, zorder=1)
                    ax.plot([nv.min(), nv.max()], [0, 0], color="#283618", alpha=0.5, lw=10,
                            solid_capstyle="butt", zorder=2)
                    ax.axvline(np.percentile(nv, 95), color="#780000", ls=":", lw=4, zorder=3)
                    ax.plot(nv.mean(), 0, "|", color="black", markersize=28, mew=2.5, zorder=3)
                    ax.plot(st["age_outlier"], 0, "o", color="#780000", markersize=16,
                            markeredgecolor="black", markeredgewidth=0.5, zorder=4)
                    ax.plot(st["power"], 0, "o", color="#fca311", markersize=16,
                            markeredgecolor="black", markeredgewidth=0.5, zorder=5)
                    if st["age_p"] < 0.05 or st["power_p"] < 0.05:
                        ax.text(0.05, 1, "*", transform=ax.transAxes, fontsize=fontsize + 16,
                                weight="bold", ha="left", va="center")
                        ax.text(0.05, 0.18,
                                f"$p_{{\\mathregular{{age}}}}$: {st['age_p']:.3f}  |  "
                                f"$p_{{\\mathregular{{power}}}}$: {st['power_p']:.3f}",
                                transform=ax.transAxes, fontsize=fontsize - 5, ha="left", va="center",
                                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                                          edgecolor="none", alpha=.8))
            b0 = axes[0, 0].get_position()
            for y, lab in (((b0.y0 + axes[1, 0].get_position().y1) / 2, "Average GM"),
                           ((axes[2, 0].get_position().y0 + axes[3, 0].get_position().y1) / 2,
                            "Distances")):
                sf.text(b0.x0 - 0.02, y, lab, rotation=90, va="center", ha="right",
                        weight="bold", fontsize=fontsize)

        xlabel = ("Out-of-sample balanced accuracy (fixed test set, n=202)" if stage == "OOS"
                  else "Mean outer-CV balanced accuracy (fixed training set)")
        fig.supxlabel(xlabel, y=0, fontsize=fontsize, weight="bold")
        legend = [
            Line2D([0], [0], color="#283618", alpha=0.8, lw=3, linestyle="None", marker="|",
                   markersize=22, mew=3, label=f"Empirical null distribution (n={N_PERM_USE})"),
            Line2D([0], [0], color="#283618", alpha=0.5, lw=8, solid_capstyle="butt",
                   label="Distribution range"),
            Line2D([0], [0], marker="|", color="black", linestyle="None", markersize=22, mew=3,
                   label="Null average"),
            Line2D([0], [0], color="#780000", linestyle=":", lw=3,
                   label="Significance threshold (p=0.05)"),
            Line2D([0], [0], marker="o", color="#780000", linestyle="None", markersize=16,
                   markeredgecolor="black", label="Age-outlier performance"),
            Line2D([0], [0], marker="o", color="#fca311", linestyle="None", markersize=16,
                   markeredgecolor="black", label="Power performance"),
        ]
        fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, -.1), ncol=3,
                   frameon=True, fontsize=fontsize)
        f = PLOT_DIR / f"rug_{stage}_{set_name}_nperm{N_PERM_USE}{sfx(stage)}.pdf"
        plt.savefig(f, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved {f}")
