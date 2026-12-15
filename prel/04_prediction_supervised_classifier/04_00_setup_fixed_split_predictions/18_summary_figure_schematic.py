"""Synthesis figure.

layout: top row = direction (a) + OCSVM_dist (b, featured); bottom row = GMV_mean (c) + take-home box.

Schematic panels marked. The GMV_mean panel plots real values from
null_comparison_CV_nperm1000.csv (07_00), feature averageGM: hotspot BA (age_outlier) and null mean
(null_mean) for confounders none, globgm, globgm_tiv. Numbers in the text are taken from the Results.

usage: python 18_summary_figure_schematic.py <1|2> [out_fname]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D

OUT = sys.argv[1] if len(sys.argv) > 1 else "Fig_synthesis"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "pdf.fonttype": 42, "axes.linewidth": 0.6, "mathtext.default": "regular"})
FS, FS_HEAD = 7, 9
AGE_C, CN_C, NULL_C = "darkred", "0.45", "#8c9a80"
YNG_C, YNG_EC = "#f5a623", "#c77d00"          # young reference, as in the workflow figure (Fig. 1)
AD_C = AGE_C
POS_BG, POS_TXT = "#f0f6ee", "#3f6b37"
NEG_BG, NEG_TXT = "#f6f3ee", "#7a6340"
G, O = "GMV$_{mean}$", "OCSVM$_{dist}$"
W_IN = 7.09
H_IN = 5.6
fig = plt.figure(figsize=(W_IN, H_IN))


class Box:
    """panel frame in figure fractions; place() converts inches from the box's top-left corner"""
    def __init__(self, x0, y0, w, h):
        self.x0, self.y0, self.w, self.h = x0, y0, w, h

    def fx(self, xin): return self.x0 + xin / W_IN

    def fy(self, yin): return self.y0 + self.h - yin / H_IN      # yin measured downwards from the top

    def axes(self, left, top, width, height):                     # all in inches, from top-left
        return fig.add_axes([self.fx(left), self.fy(top + height), width / W_IN, height / H_IN])

    @property
    def w_in(self): return self.w * W_IN

    @property
    def h_in(self): return self.h * H_IN


def frame(b, letter, question, verdict, answer, kind):
    bg, tc = {"pos": (POS_BG, POS_TXT), "neg": (NEG_BG, NEG_TXT), "sum": ("white", "0.2")}[kind]
    fig.patches.append(FancyBboxPatch((b.x0 + 0.003, b.y0), b.w - 0.006, b.h, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, fc=bg, ec="0.6" if kind == "sum" else "0.82",
                                      lw=0.8 if kind == "sum" else 0.6, zorder=-5))
    if letter:
        fig.text(b.fx(0.1), b.fy(0.14), letter, fontsize=FS_HEAD, fontweight="bold", va="top")
    fig.text(b.fx(0.27 if letter else 0.12), b.fy(0.14), question, fontsize=FS_HEAD, fontweight="bold", va="top")
    if verdict:
        fig.text(b.fx(0.27), b.fy(0.42), verdict, fontsize=FS, fontweight="bold", color=tc, va="top")
    if answer:
        fig.text(b.fx(0.27), b.fy(0.62), answer, fontsize=FS, color="0.15", va="top", linespacing=1.3)


def schematic(b):
    fig.text(b.fx(b.w_in - 0.1), b.y0 + 0.012, "schematic", ha="right", va="bottom", fontsize=FS,
             fontstyle="italic", color="0.55")


# ---------------------------------------------------------------------------- panels
def panel_direction(b, letter):
    frame(b, letter, "Same direction as healthy aging?", "Shared vulnerability: yes, in direction",
          "AD participants lie further outside the young\nreference than CN participants of the same age.", "pos")
    ax = b.axes(0.22, 1.0, b.w_in - 0.4, b.h_in - 2.0); ax.patch.set_alpha(0)
    xs = np.linspace(-5, 3.2, 600)
    pdf = lambda m, s: np.exp(-0.5 * ((xs - m) / s) ** 2)
    for m, s, fc, ec, lab, ls, a in ((1.6, 0.55, YNG_C, YNG_EC, "young reference", "-", 0.55),
                                     (-0.4, 0.8, "none", CN_C, "older CN", "--", 0),
                                     (-2.3, 0.9, AD_C, AD_C, "AD", "-", 0.3)):
        y = pdf(m, s)
        if a: ax.fill_between(xs, y, color=fc, alpha=a, lw=0)
        ax.plot(xs, y, color=ec, lw=1.3, ls=ls)
        ax.text(m, 1.04, lab, ha="center", va="bottom", fontsize=FS, color=ec)
    for xa, xb, lab, c in ((1.5, -0.3, "healthy aging", "0.3"), (-0.5, -2.2, "AD", AD_C)):
        ax.add_patch(FancyArrowPatch((xa, 1.62), (xb, 1.62), arrowstyle="-|>", mutation_scale=8, lw=1.1, color=c))
        ax.text((xa + xb) / 2, 1.68, lab, ha="center", va="bottom", fontsize=FS, color=c)
    ax.set_xlim(-5, 3.2); ax.set_ylim(0, 1.95); ax.set_yticks([]); ax.set_xticks([])
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.set_xlabel("← further outside the young reference", fontsize=FS, labelpad=2)
    fig.text(b.fx(0.27), b.y0 + 0.62 / H_IN,
             f"Same sign as aging at 89–95% ({G}) and\n98–100% ({O}) of hotspots, and the same shift\n"
             "at the Power nodes: the AD shift is widespread.", fontsize=FS, color="0.3", va="top", linespacing=1.3)
    schematic(b)


def rings(ax):
    ax.set_aspect("equal"); ax.axis("off"); ax.patch.set_alpha(0)
    for r in (1.55, 2.1):
        ax.add_patch(Circle((0, 0), r, fc="none", ec="0.25", lw=0.9, ls=(0, (2, 2))))
    ax.add_patch(Circle((0, 0), 1.0, fc=YNG_C, ec=YNG_EC, lw=1.0))
    ax.text(0, 0, "young\nreference\n(SALD)", ha="center", va="center", fontsize=FS, linespacing=1.1)
    pcn = 1.55 * np.array([np.cos(np.deg2rad(28)), np.sin(np.deg2rad(28))])
    pad = 2.1 * np.array([np.cos(np.deg2rad(52)), np.sin(np.deg2rad(52))])
    ax.plot(*pcn, "o", color=CN_C, ms=6, zorder=4); ax.plot(*pad, "o", color=AD_C, ms=6, zorder=4)
    ax.text(pcn[0] + 0.18, pcn[1] - 0.05, "CN", fontsize=FS, color=CN_C, va="top", fontweight="bold")
    ax.text(pad[0] + 0.15, pad[1] + 0.05, "AD", fontsize=FS, color=AD_C, va="bottom", fontweight="bold")
    ax.add_patch(FancyArrowPatch((0, -0.95), (0, -2.1), arrowstyle="-|>", mutation_scale=8, lw=1.1, color="0.15"))
    ax.text(0.15, -2.25, f"distance from youth\n({O})", fontsize=FS, va="top", ha="left", color="0.25", linespacing=1.1)
    ax.set_xlim(-2.45, 2.45); ax.set_ylim(-3.0, 2.35)


KEYS = [("66th–99.7th", "percentile of random voxelsets"),
        ("+0.04 to +0.06", f"balanced accuracy over {G}\non the same voxels (4 settings)"),
        ("d = −0.45 to −0.67", "AD − CN in the held-out test set\n(Power nodes −0.38, −0.40)")]


def panel_ocsvm(b, letter, tall=False):
    frame(b, letter, "Information beyond global atrophy?", "Shared vulnerability: possibly, in the local multivariate pattern",
          f"At distributed hotspots, AD participants deviate further from the young\nlocal GMV pattern "
          f"({O}), also after removal of age, global GM and TIV.", "pos")
    if not tall:
        rings(b.axes(0.15, 1.0, 1.9, 2.0))
        tx = b.fx(2.2)
        fig.text(tx, b.fy(1.05), "With global GM removed:", fontsize=FS, fontweight="bold", color="0.2", va="top")
        y = 1.32
        for big, small in KEYS:
            fig.text(tx, b.fy(y), big, fontsize=FS + 1, fontweight="bold", color=AD_C, va="top")
            fig.text(tx, b.fy(y + 0.17), small, fontsize=FS, color="0.3", va="top", linespacing=1.2)
            y += 0.5
    else:
        rings(b.axes((b.w_in - 2.9) / 2, 1.0, 2.9, 3.0))
        fig.text(b.fx(0.27), b.fy(4.05), "With global GM removed:", fontsize=FS, fontweight="bold", color="0.2", va="top")
        y = 4.32
        for big, small in KEYS:
            fig.text(b.fx(0.27), b.fy(y), big, fontsize=FS + 1, fontweight="bold", color=AD_C, va="top")
            fig.text(b.fx(1.6), b.fy(y + 0.01), small, fontsize=FS, color="0.3", va="top", linespacing=1.2)
            y += 0.36
    schematic(b)


def gmv_plot(ax):
    X = [0, 1, 2]
    cfg = {"split-35 | 14 mm": ([0.877, 0.832, 0.752], [0.868, 0.830, 0.736], "o"),
           "split-50 | 5 mm": ([0.880, 0.838, 0.739], [0.862, 0.824, 0.732], "^")}
    for hot, nul, mk in cfg.values():
        ax.plot(X, nul, color=NULL_C, lw=1.6, marker=mk, ms=4, mfc="white", mew=1.0, zorder=2)
        ax.plot(X, hot, color=AGE_C, lw=1.2, marker=mk, ms=4.5, zorder=3)
    ax.set_xticks(X); ax.set_xticklabels(["none", "global GM", "global GM & TIV"], fontsize=FS)
    ax.set_xlim(-0.3, 2.3); ax.set_ylim(0.71, 0.89); ax.set_yticks([0.72, 0.80, 0.88])
    ax.tick_params(labelsize=FS, length=2, width=0.6)
    ax.set_ylabel("CV balanced accuracy", fontsize=FS, labelpad=2)
    ax.set_xlabel("confounds removed", fontsize=FS, labelpad=4)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.patch.set_alpha(0)
    ax.legend([Line2D([], [], color=AGE_C, lw=1.2), Line2D([], [], color=NULL_C, lw=1.6),
               Line2D([], [], color="0.3", marker="o", ls="", ms=4, mfc="white"),
               Line2D([], [], color="0.3", marker="^", ls="", ms=4, mfc="white")],
              ["aging hotspots", "random voxelsets (mean)", "split-35 | 14 mm", "split-50 | 5 mm"],
              fontsize=FS, frameon=False, loc="lower left", ncol=2, handlelength=1.4, labelspacing=0.3,
              columnspacing=1.0, bbox_to_anchor=(-0.02, 1.0))


def panel_gmv(b, letter, side_text=True):
    if side_text:
        frame(b, letter, "Volume loss specific to aging hotspots?",
              f"Shared vulnerability: not as hotspot-specific volume loss ({G})", "", "neg")
        gmv_plot(b.axes(0.72, 1.05, 2.05, b.h_in - 1.6))
        tx, y = b.fx(3.2), 0.68
        for head, body in (("Mostly brain-wide atrophy", "Random GM voxelsets classify\nas well; all drop alike once\nglobal GM is removed."),
                           ("Small extra at some hotspots", "split-35 | 14 mm and split-50 |\n5 mm stay in the upper part\nof their null distributions.")):
            fig.text(tx, b.fy(y), head, fontsize=FS, fontweight="bold", color="0.2", va="top")
            fig.text(tx, b.fy(y + 0.18), body, fontsize=FS, color="0.3", va="top", linespacing=1.3)
            y += 0.78
    else:
        frame(b, letter, "Volume loss specific to aging hotspots?",
              f"Shared vulnerability: not as hotspot-specific volume loss",
              f"All voxelsets drop alike once global GM is removed ({G});\n"
              "split-35 | 14 mm and split-50 | 5 mm hotspots stay slightly\nabove random locations.", "neg")
        gmv_plot(b.axes(0.72, 1.48, b.w_in - 0.95, b.h_in - 1.98))


def panel_takehome(b):
    frame(b, "", "Take-home", "", "", "sum")
    items = [("Shared direction", "AD shifts GM like healthy\naging, but across all GM.", POS_TXT),
             ("Local volume: global atrophy", "Hotspot volume adds little\nbeyond random GM.", NEG_TXT),
             ("Local pattern: AD-specific?", "Deviation from youth at\ndistributed hotspots may\ncarry AD information.", POS_TXT)]
    y = 0.5
    for head, body, c in items:
        fig.text(b.fx(0.13), b.fy(y + 0.005), "●", fontsize=FS, color=c, va="top")
        fig.text(b.fx(0.28), b.fy(y), head, fontsize=FS, fontweight="bold", color="0.15", va="top")
        fig.text(b.fx(0.28), b.fy(y + 0.17), body, fontsize=FS, color="0.3", va="top", linespacing=1.25)
        y += 0.57

top_y, top_h, bot_y, bot_h = 0.432, 0.56, 0.008, 0.416
panel_direction(Box(0.0, top_y, 0.43, top_h), "a")
panel_ocsvm(Box(0.43, top_y, 0.57, top_h), "b")
panel_gmv(Box(0.0, bot_y, 0.67, bot_h), "c", side_text=True)
panel_takehome(Box(0.67, bot_y, 0.33, bot_h))

fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=300)
print("saved", OUT)
