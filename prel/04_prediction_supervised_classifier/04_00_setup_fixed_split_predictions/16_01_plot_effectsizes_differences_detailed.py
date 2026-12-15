"""Effect-size figure: classifier input of the held-out test set on the original feature scale.

Usage:
  python <script_name.py> <subject_means.csv> <stats.csv> <out_fname>
         [--no-cn-dots] [--no-dots] [--example=<feature>,<split>,<mindist>,<confounder>]
"""
import sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

FS = 9                                                     # smallest font size (pt) at print size
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
                     "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
AGE_C, POW_C, CN_C, POW_TXT = "darkred", "orange", "0.45", "#a15c00"
CFGS = [(50, 14), (35, 14), (50, 5), (35, 5)]
FEATS = [("averageGM", "GMV$_{mean}$"), ("distances", "OCSVM$_{dist}$")]
CONFS = [("none", "no confound removal"), ("full", "age, global GM and TIV removed")]
VS = {"age_outlier": (AGE_C, +1), "power": (POW_C, -1)}
H, BR, STEP = 0.34, 0.40, 1.05                             # violin half-height, bracket offset, row spacing

FLAGS = [a for a in sys.argv[1:] if a.startswith("--")]
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
ex = next((f.split("=", 1)[1] for f in FLAGS if f.startswith("--example=")), "distances,35,5,none").split(",")
EXAMPLE = (ex[0], int(ex[1]), int(ex[2]), ex[3])
sm = pd.read_csv(ARGS[0]); st = pd.read_csv(ARGS[1])
rng = np.random.default_rng(1)

# x range per feature (shared by its two panels)
XR = {}
for feat, _ in FEATS:
    v = sm[sm.feature == feat].value
    lo, hi = np.percentile(v, [0.3, 99.7]); span = hi - lo
    XR[feat] = (lo - 0.02 * span, hi + 0.02 * span, hi + 0.21 * span)    # xmin, end of violins, delta-d column


def half_violin(ax, vals, y, sign, xg, **kw):
    kde = gaussian_kde(vals); scale = H / kde(xg).max()
    ax.fill_between(xg, y, y + sign * kde(xg) * scale, **kw)
    return lambda x: float(kde([x])[0] * scale)


def bracket(ax, x0, x1, yb, sign, text, color, tick=0.07, gap=0.03):
    """bracket between x0 and x1 at height yb; label left of the bracket, vertically centred on it"""
    ax.plot([x0, x0, x1, x1], [yb - sign * tick, yb, yb, yb - sign * tick], color=color, lw=0.9, zorder=6)
    ax.text(min(x0, x1) - gap, yb, text, ha="right", va="center", fontsize=FS, color=color, zorder=6,
            bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.7))


class BracketHandle(HandlerBase):
    def create_artists(self, legend, orig, x0, y0, w, h, fs, trans):
        return [Line2D([x0, x0, x0 + w, x0 + w], [y0, y0 + h * 0.8, y0 + h * 0.8, y0], color="0.25", lw=1.0,
                       transform=trans)]


fig, axes = plt.subplots(1, 2, figsize=(7.1, 7.7), sharey=True, gridspec_kw=dict(wspace=0.04))
GAP = 0.22                                                  # extra space between the two confound scenarios
yt_all, yl_all = [], []
for j, (feat, fname) in enumerate(FEATS):
    ax = axes[j]; xmin, xend, xcol = XR[feat]; xg = np.linspace(xmin, xend, 400)
    y = 0.0
    for i, (conf, clab) in enumerate(CONFS):
        ax.text(xmin, y + 0.62, clab, fontsize=FS, fontstyle="italic", color="0.4", va="center")
        ax.text(xcol, y + 0.62, "Δd", ha="right", va="center", fontsize=FS + 0.5, fontweight="bold")
        for k, (s, md) in enumerate(CFGS):
            r = st[(st.feature == feat) & (st.split == s) & (st.mindist == md) & (st.confounder == conf)].iloc[0]
            g = sm[(sm.feature == feat) & (sm.split == s) & (sm.mindist == md) & (sm.confounder == conf)]
            ad_means = {}
            for vs, (col, sign) in VS.items():
                gv = g[g.voxelset == vs]
                ad, cn = gv[gv.diagnosis == "AD"].value.to_numpy(), gv[gv.diagnosis == "CN"].value.to_numpy()
                h_cn = half_violin(ax, cn, y, sign, xg, facecolor="none", edgecolor=CN_C, lw=0.8, ls="--", zorder=2)
                h_ad = half_violin(ax, ad, y, sign, xg, color=col, alpha=0.25, lw=0, zorder=1)
                if "--no-cn-dots" not in FLAGS and "--no-dots" not in FLAGS:
                    ax.scatter(cn, y + sign * rng.uniform(0.03, 0.25, len(cn)), s=1.5, color="0.6", alpha=0.5, lw=0, zorder=3)
                if "--no-dots" not in FLAGS:
                    ax.scatter(ad, y + sign * rng.uniform(0.03, 0.25, len(ad)), s=2.5, color=col, alpha=0.8, lw=0, zorder=3)
                m_cn, m_ad = cn.mean(), ad.mean()
                ax.plot([m_cn] * 2, [y, y + sign * h_cn(m_cn)], color="k", lw=1.2, zorder=4)
                ax.plot([m_ad] * 2, [y, y + sign * h_ad(m_ad)], color=col, lw=2.0, zorder=4)
                yb = y + sign * BR
                ax.plot([m_cn] * 2, [y + sign * h_cn(m_cn), yb], color="k", lw=0.5, ls=":", zorder=4)
                ax.plot([m_ad] * 2, [y + sign * h_ad(m_ad), yb], color=col, lw=0.5, ls=":", zorder=4)
                dval = r.d_age_outlier if vs == "age_outlier" else r.d_power
                bracket(ax, m_ad, m_cn, yb, sign, f"d = {dval:.2f}".replace("-", "−"), AGE_C if vs == "age_outlier" else POW_TXT,
                        gap=0.015 * (xend - xmin))
                ad_means[vs] = m_ad
            is_ex = (feat, s, md, conf) == EXAMPLE
            if is_ex:
                yb2 = y - BR - 0.22
                xa, xp = ad_means["age_outlier"], ad_means["power"]
                ax.plot([xa, xa], [y, yb2], color=AGE_C, lw=0.5, ls=":", zorder=4)
                ax.plot([xp, xp], [y - BR, yb2], color=POW_TXT, lw=0.5, ls=":", zorder=4)
                bracket(ax, xa, xp, yb2, -1, "Δd", "k", gap=0.03 * (xend - xmin))
            sig = r.delta_d_p_boot < 0.05
            ax.text(xcol, y, f"{r.delta_d_age_minus_power:+.2f}{'*' if sig else ''}".replace("-", "−"), ha="right",
                    va="center", fontsize=FS + 0.5, fontweight="bold" if sig else "normal", color="k" if sig else "0.5",
                    bbox=dict(boxstyle="round,pad=0.2", fc="0.9", ec="none") if sig else None)
            if j == 0:
                yt_all.append(y); yl_all.append(f"split-{s} | {md} mm")
            # the example row of either panel needs extra space below (y axis is shared)
            y -= STEP + (0.25 if any((f2, s, md, conf) == EXAMPLE for f2, _ in FEATS) else 0)
        y -= GAP
    ax.set_xlim(xmin, xcol + 0.005 * (xend - xmin))
    ax.tick_params(axis="y", length=0, pad=1); ax.tick_params(axis="x", pad=1.5)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel("Feature mean", labelpad=2)
axes[0].set_yticks(yt_all); axes[0].set_yticklabels(yl_all)
axes[0].set_ylim(min(yt_all) - 0.58, 0.74)
fig.subplots_adjust(left=0.155, right=0.995, top=0.962, bottom=0.098)
# panel labels: left-aligned with the left edge of each column (column 1 includes the y labels)
fig.canvas.draw()
x_a = 0.005
x_b = axes[1].get_position().x0
for x0, (letter, (feat, fname)) in zip((x_a, x_b), zip("ab", FEATS)):
    fig.text(x0, 0.995, f"$\\bf{{{letter}}}$  {fname}", ha="left", va="top", fontsize=FS + 2)

blank = Line2D([], [], ls="", marker="")
hdl = [plt.Rectangle((0, 0), 1, 1, fc=AGE_C, alpha=.3), plt.Rectangle((0, 0), 1, 1, fc=POW_C, alpha=.3),
       plt.Rectangle((0, 0), 1, 1, fc="none", ec=CN_C, ls="--"), blank,
       Line2D([], [], color="k", lw=1.2), Line2D([], [], color="0.35", lw=2.0),
       object(), plt.Rectangle((0, 0), 1, 1, fc="0.9", ec="none")]
lab = ["AD, age-outlier hotspots", "AD, Power nodes", "CN", "", "CN mean", "AD mean",
       "d: Cohen's d (AD − CN)", "Δd = d(hotspots) − d(Power); *: p < 0.05"]
fig.legend(hdl, lab, handler_map={hdl[6]: BracketHandle()}, loc="lower center", ncol=4, frameon=False,
           fontsize=FS, handlelength=1.6, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.1,
           bbox_to_anchor=(0.5, 0.0))
fig.savefig(ARGS[2] + ".png", dpi=300); fig.savefig(ARGS[2] + ".pdf")
