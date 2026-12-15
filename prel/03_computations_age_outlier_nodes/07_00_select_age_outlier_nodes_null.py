"""Use greedy min distance selection to create voxel selection for ground truth predictions.

See approach as in `01_select_age_outlier_nodes.py` for real selection.

Make logs directory for htcondor before submission!
"""

# %%
# imports

import time
import numpy as np
import xarray as xr
import sys
from agingad.data_selection_utils import (
    greedy_min_distance_selection,
    average_gm_locality,
)
from pathlib import Path
import pandas as pd
import json
from datetime import datetime
import socket
import getpass

from agingad.data_selection_utils import (
    load_zarr_metadata,
    get_coordinates_df,
    remap_voxel_name,
)
from agingad.dataset_utils import build_output_name
from agingad.data_selection_utils import select_voxels
from agingad.logging_vn import configure_logging, logger

configure_logging()

# %%
# parameters

dataset_name_definition_cohort = sys.argv[1]
n_vox = sys.argv[2]  # int or "all"
cohort_split_criteria = sys.argv[3]  # e.g. "50"
effect_col = sys.argv[4]  # e.g. "cramer_v"
min_dist = int(sys.argv[5])  # e.g. 14
n_select = int(sys.argv[6])  # e.g. 264
perm_id = int(sys.argv[7])  # should be ID of submitted job/process
n_perm = int(sys.argv[8])  # total number of permutations
pred_dataset_name = sys.argv[9]  # e.g. "ADNI_3T"

split_suffix = f"split-{cohort_split_criteria}"

# %%
# --- Fixed directories ---
project_dir = Path(__file__).resolve().parents[2]
results_dir = project_dir / "results"
preproc_dir = project_dir / "results" / "01_preproc_derivatives"
pred_dir = results_dir / "02_OCSVM" / dataset_name_definition_cohort

# %%
# ==============================================================================
# =================== Selection in OCSVM/Definition Cohort =====================
# ==============================================================================
# %%
# --- Parameters for metadata loading ---
file_extension = "zarr"
kind = "locality"
da_name = "GM_Locality"
lazy = True

# --- Load voxel metadata SALD - for outout dir labeling ---
_, voxel_names_all_ds, _ = load_zarr_metadata(
    preproc_dir,
    build_output_name(dataset_name_definition_cohort, kind=kind, file_extension=file_extension),
    da_name,
    lazy=lazy,
)

# %%
# --- Select voxels ---
_, vox_sel_suff = select_voxels(voxel_names_all_ds, n_vox=n_vox)

# --- Locate merged voxel results ---
vox_selection_out_dir = pred_dir / vox_sel_suff / split_suffix
merged_vox_dir = vox_selection_out_dir / "merged_voxel_results"

# outdir
subsel_dir = (
    vox_selection_out_dir /
    "selected_age_outlier_voxels" /
    f"null_distributions_nperm{n_perm}" /
    f"{pred_dataset_name}" /
    f"mindist-{min_dist}_nselect-{n_select}"
)
subsel_dir.mkdir(exist_ok=True, parents=True)

# %%
# create metadata.json for permutations

metadata_path = subsel_dir / "null_perm_metadata.json"

# only the first job/process is actually writing the metadata file
if perm_id == 0 and not metadata_path.exists():
    metadata = {
        "experiment": "age_outlier_null",
        "n_perm": n_perm,
        "n_voxels": n_select,
        "min_dist": min_dist,
        "effect_col": effect_col,
        "dataset_definition": dataset_name_definition_cohort,
        "dataset_GMaveraging": pred_dataset_name,
        "cohort_split_criteria": cohort_split_criteria,
        "created_at": datetime.utcnow().isoformat() + "Z",
        "user": getpass.getuser(),
        "host": socket.gethostname(),
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)

    logger.info(f"Saved metadata to: {metadata_path}")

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

# Coordinates all voxels
coords_df = get_coordinates_df(stats_df.index.tolist()).set_index('voxel')

# %%
# shuffle stats order

# helper - return shuffled copy of stats_df
def shuffle_effect_sizes(stats_df, effect_col, rng):
    shuffled = stats_df.copy()
    shuffled[effect_col] = rng.permutation(shuffled[effect_col].values)
    return shuffled

# make one null draw (single iteration)
rng = np.random.default_rng(perm_id) # use job/process ID to seed RNG

stats_df_null = shuffle_effect_sizes(stats_df, effect_col=effect_col, rng=rng)

# %%
# make greedy selection

null_selected_voxels = greedy_min_distance_selection(
    stats_df_null,
    coords_df,
    n_select=n_select,
    effect_col=effect_col,
    min_dist=min_dist,
)

logger.info(f"Greedy min-dist to select {len(null_selected_voxels)} voxels.")

null_stats_df_selected = stats_df.loc[null_selected_voxels].copy()

df_plot = null_stats_df_selected.merge(coords_df, on="voxel")

logger.info(
    f"Finished selection of null voxels based on dataset {dataset_name_definition_cohort}.")
# ==============================================================================
# ============= Processes in supervised Prediction Cohort ======================
# ==============================================================================
# %%
# average GM locality for selected voxels 

selected_voxels = df_plot.index.to_list()

# paths for average lookup
input_name = build_output_name(pred_dataset_name, kind=kind, file_extension=file_extension)
output_name = input_name.replace("locality", "locality_averaged")
precomputed_path = preproc_dir / output_name

# load voxel metadata of prediction cohort (for re-naming) (and averaging)
_, voxel_names_all_predds, _ = load_zarr_metadata(
    preproc_dir,
    input_name,
    da_name,
    lazy=lazy,
)

# re-name voxels to prediction cohort (voxel sel. was from different dataset)
sel_voxels = set(selected_voxels)  # improve lookup from O(n) to O(1)
renamed_selected_voxels = [
    remap_voxel_name(v, pred_dataset_name, voxel_names_all_predds)
    for v in sel_voxels
]
logger.info("Re-mapped selected voxel names to prediction cohort.")

logger.info(f"Using precomputed averages for lookup from: {precomputed_path}")
start_lookup = time.time()

# Open averaged Zarr
ds_avg = xr.open_zarr(precomputed_path)

# Actual Batch-Lookup
# All subjects should be in one chunk (n_subjects, 5000) for quick lookup
gm_avg_df = (
    ds_avg["GM_Avg"]
    .sel(voxel=renamed_selected_voxels)
    .to_pandas()
)

# check if column order resembles the order of selected voxels
gm_avg_df = gm_avg_df[renamed_selected_voxels]

logger.info(f"Lookup finished in {time.time() - start_lookup:.2f}s")

# %%
# save GM average of selected voxel names

selected_voxels_average_fname = (
    subsel_dir / f"null_perm_{perm_id:04d}.parquet")

gm_avg_df.to_parquet(
    selected_voxels_average_fname)
logger.info(
    f"Saved averaged GM of all selected voxels for perm_id {perm_id} to: "
    f"{selected_voxels_average_fname}")
