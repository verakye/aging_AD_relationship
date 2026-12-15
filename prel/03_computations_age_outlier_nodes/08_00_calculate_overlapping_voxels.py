"""Check voxel overlaps.

Calculatethe average number of voxels in a neighborhood sphere and the number 
of shared voxels between neighborhoods for the focal mindist=5mm setting.
Script only relevant for the age_outlier voxel selection mode.
"""

# %%
# imports  # noqa: D100
from pathlib import Path
import pandas as pd
import numpy as np
import argparse
from scipy.spatial import cKDTree

from agingad.data_selection_utils import (
    load_zarr_metadata,
    select_voxels_supervised_classify,
    remap_voxel_name,
    get_coordinates,
)
from agingad.dataset_utils import build_output_name
from agingad.logging_vn import configure_logging, logger

configure_logging()

# %%
# Config

# parse arguments depending on voxel selection mode
parser = argparse.ArgumentParser()

parser.add_argument("--pred_dataset_name", required=True)
parser.add_argument("--outsel_dataset_name", required=True)
parser.add_argument("--outsel_split_criteria", required=True)

# for running as script with args
args = parser.parse_args()

# %%
# parameter settings

# general parameters
args.outsel_voxels_mind_dist = 5
args.mode = "age_outlier"
radius = 5
voxel_resolution = 1.5

# data parameters
file_extension = "zarr"
kind = "locality"
da_name = "GM_Locality"
lazy = True # load data lazy or eager

# directories
project_dir = Path(__file__).resolve().parents[2]
results_dir = project_dir / "results"
in_dir = results_dir / "01_preproc_derivatives"
out_dir = results_dir / "03_outselvox_OCSVM" / f"neighborhood_overlap_mindist-{args.outsel_voxels_mind_dist}"
if not out_dir.exists():
    out_dir.mkdir(parents=True, exist_ok=True)

# summary file name
fname_overlap_summary = (
    out_dir / f"summary_hotspot_neighborhood_overlap_split-"
    f"{args.outsel_split_criteria}_mindist-{args.outsel_voxels_mind_dist}.csv")
fname_overlap_per_hotspot = (
    out_dir / f"Per_hotspot_neighborhood_overlap_split-"
    f"{args.outsel_split_criteria}_mindist-{args.outsel_voxels_mind_dist}.csv")

# %%
# load voxel metadata

fname = build_output_name(
    args.pred_dataset_name, kind=kind, file_extension=file_extension
)
gm_meta, voxel_names_all, subjects_all = load_zarr_metadata(
        in_dir, fname, da_name, lazy=lazy,
    )

# select voxels
selected_voxels, vox_sel_suff = select_voxels_supervised_classify(
    args, results_dir, print_dists=False,
)
logger.info("Loaded selected voxels' as used for the supervised prediction.")

# rename voxels to match prediction cohort
renamed_selected_voxels = [
    remap_voxel_name(v, args.pred_dataset_name, voxel_names_all)
    for v in set(selected_voxels) # improve lookup from O(n) to O(1)
]
logger.info("Re-mapped selected voxel names to prediction cohort.")

# %%
# Calculate overlap

all_names = pd.Index(voxel_names_all)
hot_idx = all_names.get_indexer(renamed_selected_voxels)
if (hot_idx < 0).any():
    missing = [h for h, i in zip(renamed_selected_voxels, hot_idx) if i < 0]
    raise ValueError(f"{len(missing)} hotspots not in mask, e.g. {missing[:5]}")

coords = get_coordinates(all_names)
tree = cKDTree(coords)

# get list of neighbourhood indices per selected voxel
neighbourhoods = tree.query_ball_point(coords[hot_idx], r=radius)

# how many neighbourhoods does each mask voxel belong to
membership = np.bincount(
    np.concatenate(neighbourhoods), minlength=len(all_names)
)

sizes = np.array([len(n) for n in neighbourhoods])
shared = np.array([(membership[n] > 1).sum() for n in neighbourhoods])

per_selected_voxel = pd.DataFrame(
    {
        "selected_voxel": renamed_selected_voxels,
        "n_voxels_neighborhood": sizes,
        "n_voxels_neighborhood_shared": shared,
        "pct_shared": 100 * shared / sizes,
    }
)

covered = membership > 0
summary = {
    "n_selected_voxels": len(renamed_selected_voxels),
    "n_voxels_neighborhood_mean": sizes.mean(),
    "n_voxels_neighborhood_median": np.median(sizes),
    "n_voxels_neighborhood_min": sizes.min(),
    "n_voxels_neighborhood_max": sizes.max(),
    "n_voxels_neighborhood_std": sizes.std(),
    "pct_shared_mean": per_selected_voxel["pct_shared"].mean(),
    "pct_shared_median": per_selected_voxel["pct_shared"].median(),
    "pct_shared_max": per_selected_voxel["pct_shared"].max(),
    "n_selected_voxels_without_overlap": int((shared == 0).sum()),
    # share of all covered voxels that lie in more than one neighbourhood
    "pct_covered_voxels_shared": 100 * (membership > 1).sum() / covered.sum(),
    # most neighbourhoods any single voxel belongs to
    "max_neighbourhoods_per_voxel": int(membership.max()),
}
summary_df = pd.DataFrame([summary])

# save information
per_selected_voxel.to_csv(fname_overlap_per_hotspot, index=False)
summary_df.to_csv(fname_overlap_summary, index=False)
logger.info(f"Saved per-hotspot overlap information to {fname_overlap_per_hotspot}")
logger.info(f"Saved overlap summary to {fname_overlap_summary}")