"""Define criteria to select 264 voxels based on aging outliers."""

# %%
# imports

from pathlib import Path
import sys
import pandas as pd
import numpy as np

import nibabel as nib
from nilearn import image, plotting
from matplotlib import cm
from agingad.plotting_utils import make_colors_glassbrain
import matplotlib.pyplot as plt

from agingad.dataset_utils import build_output_name
from agingad.data_selection_utils import greedy_min_distance_selection
from agingad.logging_vn import configure_logging, logger
from agingad.data_selection_utils import (
    load_zarr_metadata,
    select_voxels,
    get_coordinates_df,
)

configure_logging()

# %%
# parameters

dataset_name = sys.argv[1]
n_vox = sys.argv[2]  # int or "all"

# further parameters
cohort_split_criteria = "50"  # e.g. "50" 
split_suffix = f"split-{cohort_split_criteria}"

# %%
# --- Fixed directories ---
project_dir = Path(__file__).resolve().parents[2]
results_dir = project_dir / "results"
preproc_dir = results_dir / "01_preproc_derivatives"
pred_dir = results_dir / "02_OCSVM" / dataset_name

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

# mask dirs
mask_dir = project_dir / "data" / "masks"
mask_dir.mkdir(parents=True, exist_ok=True)

# outdir
subsel_dir = vox_selection_out_dir / "selected_age_outlier_voxels"
subsel_dir.mkdir(exist_ok=True, parents=True)

# %%
# load OOS statistics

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
# ==============================================================================
# == Greedy voxel selection enforcing minimum distance between selected voxels =
# min_dist=14mm (=="distant": https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1000808)
# ==============================================================================

# %%
# selection

effect_col = "cramer_v"
min_dist = 5  # 5 14
n_select = 264

# Coordinates all voxels
coords_df = get_coordinates_df(stats_df.index.tolist()).set_index('voxel')

selected_voxel_names = greedy_min_distance_selection(
    stats_df, coords_df, n_select=n_select, effect_col=effect_col,
    min_dist=min_dist,
)

logger.info(f"Greedy min-dist selected {len(selected_voxel_names)} voxels.")

stats_df_selected = stats_df.loc[selected_voxel_names].copy()

# Check distribution of selected voxels in brain - Settings/data preparation

# Coordinates of top chosen voxels
coords_df = get_coordinates_df(stats_df_selected.index.tolist()).set_index('voxel')
df_plot = stats_df_selected.merge(coords_df, on="voxel")
#coords_plot = df_plot[["x", "y", "z"]].values  # used for glass brain plot

logger.info(
    "Selected voxel stats range: "
    f"{df_plot['cramer_v'].min()} - {df_plot['cramer_v'].max()}")

# save selected voxel names
selected_voxels_fname = (
    subsel_dir / f"age_outlier_selected_voxels_greedyMinDist{min_dist}_"
    f"{n_select}of{vox_sel_suff}_{split_suffix}.csv")
df_plot.to_csv(
    selected_voxels_fname, index=True, header=True)
logger.info(
    f"Saved stats_df of selected voxel names to: {selected_voxels_fname}")

# %%
# Check distribution of selected voxels in brain - glassbrain plot

# helper functions
def select_coords2plot(stats_df, min_dist, n_select=264, effect_col="cramer_v"):
    """Select voxels and return df for plotting."""
    # Coordinates all voxels
    coords_df = get_coordinates_df(stats_df.index.tolist()).set_index('voxel')

    # get selected voxels
    selected_voxel_names = greedy_min_distance_selection(
        stats_df, coords_df, n_select=n_select, effect_col=effect_col,
        min_dist=min_dist,
    )
    stats_df_selected = stats_df.loc[selected_voxel_names].copy()
    coords_sel = get_coordinates_df(stats_df_selected.index.tolist()).set_index('voxel')
    df_plot = stats_df_selected.merge(coords_sel, on="voxel")

    logger.info(
        "Selected voxel stats range: "
        f"{df_plot['cramer_v'].min()} - {df_plot['cramer_v'].max()}")

    return df_plot

# Plot glass brain without annotations in colourbar, positioning of colourbar works only in display_mode='lyrz', not with 'ortho'
def plot_glass_for_min_dist(df_plot, min_dist, vmin=None, vmax=None, marker_size=12, cmap=None):
    
    if cmap is None:
        cmap = cm.get_cmap('viridis')
    else:
        cmap = cmap
    marker_size = marker_size

    colors_cramer, sm_cramer = make_colors_glassbrain(
        df_plot["cramer_v"].values,  # to get all values for consistent color scale
        cmap,
        symmetric=False,
        vmin=vmin,
        vmax=vmax,
    )

    disp_cramer = plotting.plot_glass_brain(
        None,
        display_mode='lyrz', # 'lyrz'
        title=(
            f"Greedy selection (min_dist={min_dist:.2f}mm) - "
            f"minV={df_plot['cramer_v'].min():.2f}, "
            f"maxV={df_plot['cramer_v'].max():.2f}"),
        black_bg=False
    )
    disp_cramer.add_markers(
        df_plot[["x", "y", "z"]].values,
        marker_color=colors_cramer,
        marker_size=marker_size,
    )
    plt.colorbar(
        sm_cramer, ax=plt.gcf().axes,
        shrink=0.6,
        label="Cramér's V",
        )
    return plt.gcf()

# Plot glass brain using Nilearn's plot markers
# with annotations in colourbar, positioning of colourbar works with 'ortho'
def plot_glass_with_native_markers(
    df_plot, min_dist, vmin=None, vmax=None, figsize=(14, 5), fontsize=22,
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
        color=annot_colour,  # "#C53A32",
        fontsize=fontsize,
        weight="bold",
    )
    # scale the colourbar axis tp match the brains
    cbar_ax.set_box_aspect(cbar_box_aspect) 

    return fig, display

# %%
# general settings plotting

# global color range based on all voxels
global_vmin = 0.00  # stats_df["cramer_v"].min()  # manually set for comparison between different splits and min distances
global_vmax = 0.76  # stats_df["cramer_v"].max()

# settings
cmap = cm.get_cmap('viridis')   # sequential colormap
marker_size = 18
annot_colour = "black"  # "#C53A32"  # colour of min/max annotations

# 'ortho'-Version, with annotated colourbar: Single glass brain plot for chosen min_dist
# plot the brain using the new approach
fig, display = plot_glass_with_native_markers(
    df_plot=df_plot,
    min_dist=min_dist,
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
        plot_dir / f"Chi2Eff_glass_age_outlier_selected_voxels_"
        f"greedyMinDist{min_dist}_{n_select}of{vox_sel_suff}_"
        f"{split_suffix}_ortho_annot-{annot_colour}.pdf")
fig.savefig(chi_eff_fname.as_posix(), bbox_inches='tight')
logger.info(
    f"Saved Cramér's V plot of age-based {n_select} outlier voxels "
    f"to: {chi_eff_fname}")

# %% 
# count voxels in macro regions based on AAL3 atlas

import requests
import tarfile
import xml.etree.ElementTree as ET

# (Nilearn version)
# aal = datasets.fetch_atlas_aal(version="3v2", data_dir=mask_dir)

# download AAL3 atlas manually (Nilearn version not working on compute node)
url = "https://www.gin.cnrs.fr/wp-content/uploads/AAL3v2_for_SPM12.tar.gz"
atlas_zip_path = mask_dir / "AAL3v2_for_SPM12.tar.gz"
atlas_fname = mask_dir / "AAL3" / "AAL3v1_1mm.nii"
xml_path = mask_dir / "AAL3" / "AAL3v1_1mm.xml"

response = requests.get(url, verify=False)
response.raise_for_status()
with open(atlas_zip_path, "wb") as f:
    f.write(response.content)
logger.info(f"Downloaded to {atlas_zip_path}")

# extract atlas from tar.gz
with tarfile.open(atlas_zip_path, "r:gz") as tar:
    tar.extractall(path=mask_dir)
logger.info("Extraction complete.")

# load atlas image
aal_img = image.load_img(atlas_fname)

# load xml file to get labels
tree = ET.parse(xml_path)
root = tree.getroot()

label_dict = {}

for label in root.findall(".//label"):   # recursive search
    idx = int(label.find("index").text)
    name = label.find("name").text
    label_dict[idx] = name

print(f"Parsed {len(label_dict)} labels")

# load example subject for resampling of atlas and plotting
test_sbj_nii_fname = str(Path(__file__).resolve().parents[2] / "data/SALD_cat12.8.1/sub-031729/mri/wp1sub-031729_T1w.nii.gz")
test_sbj_img = image.load_img(test_sbj_nii_fname)

# match canonical orientation (atlas and vbm/mask differ in radiological/neurological orientation)
test_sbj_img_can = nib.as_closest_canonical(test_sbj_img)
aal_img_can = nib.as_closest_canonical(aal_img)

# resample atlas image to vbm image (to have matching affines)
resampled_aal_img = image.resample_to_img(
    aal_img_can,
    test_sbj_img_can,
    interpolation="nearest",
    force_resample=True,
)

# extract  atlas data and affine
aal_data = resampled_aal_img.get_fdata()
aal_affine = resampled_aal_img.affine

# get voxel coordinates
voxel_coords = df_plot[['x','y','z']].values

# convert MNI to voxel indices in resampled atlas
def mni_to_voxel_coords(voxel_coords, affine):
    """Convert MNI coordinates to voxel indices in a NIfTI image."""
    # get inverse affine to convert from MNI to voxel space
    inv_affine = np.linalg.inv(affine)
    # append voxel_coords (N, 3) with column of ones for matrix multiplication (homogeneous coordinates)
    hom_coords = np.c_[voxel_coords, np.ones(len(voxel_coords))]
    # transform to voxel space by multiplying with inverse affine
    vox_indices = hom_coords @ inv_affine.T
    # vox_indices (N, 4) only take first three columns (i, j, k) and round to nearest integer voxel index
    voxel_indices = np.round(vox_indices[:, :3]).astype(int)

    return voxel_indices  # (n_voxels, 3)

# apply conversion
voxel_indices = mni_to_voxel_coords(voxel_coords, resampled_aal_img.affine)

# assure to stay within bounds of the atlas data shape
x_lim, y_lim, z_lim = aal_data.shape
region_ids = []
for i, j, k in voxel_indices:
    if 0 <= i < x_lim and 0 <= j < y_lim and 0 <= k < z_lim:
        region_ids.append(aal_data[i, j, k])
    else:
        region_ids.append(0) # 0 background/out fo bounds
df_plot["aal_id"] = region_ids

# map label to index
region_labels = []
for rid in region_ids:
    try:
        if rid == 0:
            region_labels.append('Unknown')
        else:
            region_labels.append(label_dict[rid])  # aal_labels from xml loading
    except IndexError:
        region_labels.append('Out of bounds')

df_plot['aal_region'] = region_labels

# check number of voxels per region
region_counts = (
    df_plot["aal_region"]
    .value_counts()
    .sort_values(ascending=False)
)
print(region_counts)

# %%
# visually inspect the immediate above sorting/assignment

def macro_region_from_aal(label):

    l = label.lower()

    if not label or label in ["Unknown", "Out of bounds"]:
        # print(label)
        return "Other"

    # --- Cingulate ---
    if "cingulum" in l or "cingulate" in l or l.startswith("acc"):
        return "Cingulate Cortex"

    # --- Motor Cortex ---
    if any(k in l for k in ["precentral", "supp_motor", "paracentral"]):
        return "Motor Cortex"

    # --- Frontal ---
    if any(k in l for k in ["frontal", "rolandic"]):
        return "Frontal Lobe"

    # --- Parietal ---
    if any(k in l for k in ["postcentral", "supramarginal", "angular", "precuneus", "parietal"]):
        return "Parietal Lobe"

    # --- Occipital ---
    if any(k in l for k in ["occipital", "calcarine", "cuneus", "lingual"]):
        return "Occipital Lobe"

    # --- Temporal ---
    if any(k in l for k in ["temporal", "heschl", "fusiform"]):
        return "Temporal Lobe"

    # --- Orbitofrontal ---
    if any(k in l for k in ["rectus", "ofc", "olfactory"]):
        return "Orbitofrontal Cortex"

    # Insula
    if "insula" in l:
        return "Insula"

    # Hippocampal formation
    if "hippocampus" in l or "parahippocampal" in l:
        return "Hippocampal Formation"

    # Amygdala
    if "amygdala" in l:
        return "Amygdala"

    # Basal ganglia
    if any(k in l for k in ["caudate", "putamen", "pallidum", "accumbens", "n_acc"]):
        return "Basal Ganglia"

    # Thalamus
    if "thalamus" in l or 'thal' in l:
        return "Thalamus"

    # Cerebellum
    if "cerebell" in l or "vermis" in l or 'cerebel' in l:
        return "Cerebellum"

    # Brainstem
    if "brainstem" in l:
        return "Brainstem"

    else:
        print(l)
        logger.warning(
            f"Label '{label}' did not match any macro region, assigning to None.")
        # return "Other"

df_plot["macro_region"] = df_plot["aal_region"].apply(macro_region_from_aal)

macro_counts = (
    df_plot["macro_region"]
    .value_counts()
    .sort_values(ascending=False)
)

print("\nMacro region distribution:\n")
print(macro_counts)

# %%
# create colour mapping
import matplotlib.pyplot as plt
from nilearn import plotting
import matplotlib.cm as cm

# unique_macros = df_plot["macro_region"].unique()

# define all possible macro regions (to guarantee fixed region-colour coding)
all_macro_regions = [
    "Frontal Lobe",
    "Parietal Lobe",
    "Occipital Lobe",
    "Temporal Lobe",
    "Orbitofrontal Cortex",
    "Motor Cortex",
    "Cingulate Cortex",
    "Insula",
    "Hippocampal Formation",
    "Amygdala",
    "Basal Ganglia",
    "Thalamus",
    "Cerebellum",
    "Brainstem",
    "Other",
]
# create dictionary with colour for each macro region
base_colors = plt.get_cmap("tab20").colors
color_dict = {
    region: base_colors[i] for i, region in enumerate(all_macro_regions)
}

# what regions exist in current setting?
macro_names = sorted(df_plot["macro_region"].unique())

# map macro region to colour in dataframe
df_plot["color"] = df_plot["macro_region"].map(color_dict)

# %%
# create moasic plot
from nilearn import plotting
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

n_cuts_mosaic = 8  # 5
fig = plt.figure(figsize=(10, 4)) 

display = plotting.plot_anat(
    test_sbj_img_can,
    display_mode="mosaic",
    # title="Voxel Distribution with AAL3 Overlay",
    cut_coords=n_cuts_mosaic, # 8
    annotate=False,
    figure=fig,
)

# Add voxel markers
handles = []
for macro in macro_names:
    group = df_plot[df_plot["macro_region"] == macro]

    coords_group = group[["x", "y", "z"]].values
    color_group = color_dict[macro]

    display.add_markers(
        coords_group,
        marker_color=[color_group,],
        marker_size=35,
    )

    # create legend handles
    handles.append(
        mpatches.Patch(
            color=color_group,
            label=f"{macro} (n={group.shape[0]})"
        )
    )

# remove legend
plt.gcf().legend().remove()

# plt.tight_layout()

# Save the figure to disk
mosaic_fig_fname = (
    plot_dir / f"Mosaic_voxel_distribution_macroRegions_greedyMinDist{min_dist}_{n_select}of{vox_sel_suff}_cuts{n_cuts_mosaic}"
    f"_{split_suffix}.pdf")
display.savefig(mosaic_fig_fname)
display.close()

# create and save a legend figure separately
# sort handles based on all_macro_regions list
# Get region names from label (everything before "n")
def get_sort_key(handle):
    label_text = handle.get_label()
    region_name = label_text.split(" (n=")[0]
    # If region not in the list put to end
    return all_macro_regions.index(region_name) if region_name in all_macro_regions else 999

# sort handles based on list of all macro regions
sorted_handles = sorted(handles, key=get_sort_key)

# actually create the legend
legend_fig = plt.figure(figsize=(10, 2))
legend_fig.legend(
    handles=sorted_handles, # pass sorted handles, not handles from mosaic plot
    loc="center",
    ncol=4,
    # bbox_to_anchor=(.5, -.2),
    frameon=True,
    fontsize=12,
)
# Remove axes completely
plt.axis("off")

# Save legend separately
legend_fname = plot_dir / f"MacroRegion_Legend_MinDist{min_dist}_{split_suffix}.pdf"
legend_fig.savefig(legend_fname, bbox_inches="tight")
plt.close(legend_fig)