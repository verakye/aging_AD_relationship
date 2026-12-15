"""Visualize voxelwise statistics in glass brain plots.

Usage:
    python visualize_voxel_stats.py <stats_csv> <output_dir>

Arguments:
    stats_csv   Path to OOS_stats_comparisons_*.csv
    output_dir  Directory where plots will be saved

"""

# %%
# imports

import sys
from pathlib import Path

import joblib
import pandas as pd
from agingad.data_selection_utils import (
    load_zarr_metadata,
    select_voxels,
)
from agingad.dataset_utils import build_output_name
from agingad.logging_vn import logger

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from nilearn import plotting

from agingad.data_selection_utils import get_coordinates_df

# %%
# ------------------------------------------------------------------------------
# ---------------- single split condition loadings and visualzations -----------
# ------------------------------------------------------------------------------
# %%
# Args
if len(sys.argv) < 3:
    sys.exit("Usage: script.py <dataset_name> <n_vox>")

dataset_name = sys.argv[1]
n_vox = sys.argv[2]  # int or "all"

# fruther parameters
cohort_split_criteria = "35"  # e.g. "50" or "AD"
split_suffix = f"split-{cohort_split_criteria}"

# %%
# --- Fixed directories ---
project_dir = Path(__file__).resolve().parents[2]
results_dir = project_dir / "results"
preproc_dir = results_dir / "01_preproc_derivatives"
pred_dir = results_dir / "02_OCSVM" / dataset_name
masker_fname = project_dir / "data" / "masks" / f"{dataset_name}_GMmasker.joblib"

# %%
# --- Parameters for metadata loading ---
file_extension = "zarr"
kind = "locality"
da_name = "GM_Locality"
lazy = True

# --- Load voxel metadata ---
_, voxel_names_all, _ = load_zarr_metadata(
    preproc_dir,
    build_output_name(dataset_name, kind=kind, file_extension=file_extension),
    da_name,
    lazy=lazy,
)

# %%
# --- Select voxels ---
_, vox_sel_suff = select_voxels(voxel_names_all, n_vox=n_vox)

# --- Locate merged voxel results ---
vox_selection_out_dir = pred_dir / vox_sel_suff / split_suffix
merged_vox_dir = vox_selection_out_dir / "merged_voxel_results"

# plot directory
plot_dir = vox_selection_out_dir / "plots"
plot_dir.mkdir(exist_ok=True, parents=True)

# %%
# load stats

compress_csv = False
if compress_csv:
    stats_fname = merged_vox_dir / f"OOS_stats_comparisons_{vox_sel_suff}_{split_suffix}.csv.gz"
    if not stats_fname.exists():
        logger.error(f"Predictions file not found: {stats_fname}")
    stats_df = pd.read_csv(stats_fname, index_col=0, compression="gzip")
else:
    stats_fname = merged_vox_dir / f"OOS_stats_comparisons_{vox_sel_suff}_{split_suffix}.csv"
    if not stats_fname.exists():
        logger.error(f"Predictions file not found: {stats_fname}")
    stats_df = pd.read_csv(stats_fname, index_col=0)
logger.info(f"Loading stats from: {stats_fname}")

# %%
# --- Prepare for plotting ---

# Settings
cmap_div = cm.get_cmap('coolwarm')  # diverging colormap
cmap_seq = cm.get_cmap('viridis')   # sequential colormap
marker_size = 20

# Coordinates
coords_df = get_coordinates_df(stats_df.index.tolist())
df_plot = stats_df.reset_index().merge(coords_df, on="voxel")
coords_plot = df_plot[["x", "y", "z"]].values

# %%
# ==============================================================================
# ======================== Standalone Brain Plots ==============================
# ==============================================================================

# %%
# --- Chi² effect size (Cramér's V) ---

# helper functions
# Plot glass brain using Nilearn's plot markers
# with annotations in colourbar, positioning of colourbar works with 'ortho'
def plot_glass_with_native_markers(
    df_plot, vmin=None, vmax=None, figsize=(14, 5), fontsize=22,
    node_size=80, cbar_box_aspect=20, annot_colour="black",
):
    # make matplotlib figure with specified size
    fig = plt.figure(figsize=figsize)

    node_coords = df_plot[["x", "y", "z"]].values
    node_values = df_plot["cramer_v"].values

    # make Nilearn marker plot
    display = plotting.plot_markers(
        node_values=node_values,
        node_coords=node_coords,
        node_cmap="viridis",
        node_vmin=vmin,
        node_vmax=vmax,
        node_size=node_size,
        display_mode="ortho",
        colorbar=True,  # use native colourbar
        black_bg=False,
        figure=fig,  # pass scaled figure
        title=None,
        annotate=False,
        alpha=1.0,  # opacity for markers
        node_kwargs={
            "linewidths": 0,  # modify marker edges
            "edgecolors": "none",  # remove outlines of markers in general
        },
    )

    # access the native colourbar for modifications
    cbar_ax = display._colorbar_ax

    # scale the colourbar
    cbar_ax.set_ylim(vmin, vmax)

    # modify colourbar label and ticks  
    cbar_ax.yaxis.label.set_size(fontsize)
    cbar_ax.tick_params(labelsize=fontsize)

    # calculate min, max annotations
    CrV_min = df_plot["cramer_v"].min()
    CrV_max = df_plot["cramer_v"].max()

    # add horizintal lines for min, max annotations
    cbar_ax.axhline(CrV_min, color=annot_colour, linewidth=2, ls="--")
    cbar_ax.axhline(CrV_max, color=annot_colour, linewidth=2, ls="--")

    # add min, max annotations with values
    cbar_ax.text(
        1.25,
        CrV_min,
        f"$V_{{min}}$ ({CrV_min:.2f})",
        va="center",
        ha="left",
        color=annot_colour,  # "#C53A32",
        fontsize=fontsize,
        weight="bold",
    )
    cbar_ax.text(
        1.25,
        CrV_max,
        f"$V_{{max}}$ ({CrV_max:.2f})",
        va="center",
        ha="left",
        color=annot_colour,
        fontsize=fontsize,
        weight="bold",
    )
    # scale the colourbar axis tp match the brains
    cbar_ax.set_box_aspect(cbar_box_aspect) 

    return fig, display

# general settings plotting (needed for both glass brain versions)
# global color range based on all voxels
global_vmin = 0.00  # stats_df["cramer_v"].min()  # manually set for comparison between different splits and min distances
global_vmax = 0.76  # stats_df["cramer_v"].max()

# 'ortho'-Version, with annotated colourbar: Single glass brain plot

annot_colour = "black"  # "#C53A32"  # colour of min/max annotations

# plot the brain
fig, display = plot_glass_with_native_markers(
    df_plot=df_plot,
    vmin=global_vmin,
    vmax=global_vmax,
    figsize=(12, 5),
    fontsize=27,
    node_size=80,
    cbar_box_aspect=18,
    annot_colour=annot_colour,
)

# save figure
chi_eff_fname = (
        plot_dir / f"Chi2Eff_glass"
        f"_{vox_sel_suff}_"
        f"{split_suffix}_ortho_annot-{annot_colour}.pdf")
fig.savefig(chi_eff_fname.as_posix(), bbox_inches='tight')
logger.info(
    f"Saved Cramér's V plot "
    f"to: {chi_eff_fname}")

# %%
# Anatomical brain plots - CHi² Effect Size (Cramér's V)

from agingad.preproc_utils import get_gm_mask
import numpy as np
import nibabel as nib
from templateflow import api as tflow
from nilearn import image, plotting
from nilearn.image import resample_to_img
from nilearn.image import new_img_like

# load masker object used for masking CAT VBM when defining locality
masker = joblib.load(masker_fname)
gm_mask_img = masker.mask_img
mask_affine = gm_mask_img.affine
mask_shape = gm_mask_img.shape

# build stats image based on mask (filling mask with values)
# get values and coordinates from stats
values = df_plot["cramer_v"].values
# coords = get_coordinates(stats_df.index.tolist())  # should match mask voxel order
coords = df_plot[['x', 'y', 'z']].values

# initialize stat image
stat_img_data = np.zeros(mask_shape)

# x,y,z are in MNI coordinates but to plot values in 3D array voxel indices 
# are required! => convert MNI coordinates of voxels to voxel indices
for (x, y, z), val in zip(coords, values):
    # Convert MNI coordinates to voxel indices
    ijk = nib.affines.apply_affine(np.linalg.inv(mask_affine), [x, y, z])
    ijk = np.round(ijk).astype(int) # round to nearest voxel index
    # fill the statistical map data
    if np.all((ijk >= 0) & (ijk < mask_shape)):
        stat_img_data[tuple(ijk)] = val

# create new nifti image of the stats similar to the mask image
stat_img = new_img_like(gm_mask_img, stat_img_data, affine=mask_affine)

# Save stat_img for external plotting
stats_nifti_fname = (
    plot_dir / f"CramerV_chi2_stats_img_{dataset_name}_{split_suffix}_"
    f"{vox_sel_suff}.nii.gz")
nib.save(stat_img, str(stats_nifti_fname))
print(f"Saved stats NIfTI: {stats_nifti_fname}")

# get template
# 'MNI152NLin2009cAsym' recommended to use with CAT12
# template is path to file -> set default to ~/.cache/templateflow
template_name = 'MNI152NLin6Asym' # MNI152NLin6Asym # MNI152NLin2009cAsym
template = tflow.get(
    template_name, # 'MNI152NLin2009cAsym', # 'MNI152NLin6Asym',
    desc='brain',              # 'brain' suffix corresponding to brain-extracted T1
    resolution=1.5,              # 1.5mm isotropic resolution
    suffix='T1w',
    extension='nii.gz'
)
print(f"Template downloaded to: {template}")

# Load bg_img
template_img = image.load_img(str(template))

# resample stat image to template
stat_img_template = resample_to_img(stat_img, template_img, interpolation="nearest")

# plot the stats
display = plotting.plot_stat_map(
    stat_img_template,
    bg_img=template_img,
    cmap="viridis",
    display_mode="ortho",
    threshold=0.0,
    black_bg=False,
    title=f"Chi² Effect Size (Cramér's V) - {dataset_name} - {split_suffix}"
)
# Save the figure to disk
stats_fig_fname = (
    plot_dir / f"CramerV_chi2_stats_figure_{dataset_name}_{split_suffix}_"
    f"{vox_sel_suff}_cmap-viridis_template{template_name}.pdf")
display.savefig(stats_fig_fname)