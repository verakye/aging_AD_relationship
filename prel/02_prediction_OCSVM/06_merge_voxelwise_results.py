"""Merge voxel-wise results from OCSVM predictions.

Take voxel metadata to specify output directories and select specific voxels.
Merge predictions and cross-validation summaries into output files.
"""

import sys
from pathlib import Path

from agingad.data_selection_utils import load_zarr_metadata, select_voxels
from agingad.dataset_utils import build_output_name
from agingad.io_utils import merge_voxel_results_streaming

# %%
# args

dataset_name = sys.argv[1]
n_vox = sys.argv[2]
split_suffix = sys.argv[3]  # e.g., "split-50"

# %%
# fixed directories

project_dir = Path(__file__).resolve().parents[2]
results_dir = project_dir / "results"
preproc_dir = results_dir / "01_preproc_derivatives"
pred_dir = results_dir / "02_OCSVM" / dataset_name

# %%
# check voxelnames (metadata) to pick correct subdirectory

# parameter settings
file_extension = "zarr"
kind = "locality"
da_name = "GM_Locality"
lazy = True # load data lazy or eager

# load metadata
_, voxel_names_all, _ = load_zarr_metadata(
        preproc_dir,
        build_output_name(
            dataset_name, kind=kind, file_extension=file_extension),
        da_name, lazy=lazy,
    )

# select voxels
_, vox_sel_suff = select_voxels(voxel_names_all, n_vox=n_vox)

# %%
# selection dependent directories

vox_selection_out_dir = pred_dir / vox_sel_suff / split_suffix
single_vox_dir = vox_selection_out_dir / "single_voxel_results" 
merged_vox_dir = vox_selection_out_dir / "merged_voxel_results"
merged_vox_dir.mkdir(exist_ok=True, parents=True)

# %%
# Merge predictions and cv_summaries from single voxel results

predictions_fname = merged_vox_dir / f"Predictions_OOS_{vox_sel_suff}_{split_suffix}.csv"
cv_summary_fname = merged_vox_dir / f"CV_Summary_{vox_sel_suff}_{split_suffix}.csv"

merge_voxel_results_streaming(
        single_vox_dir, predictions_fname, cv_summary_fname, to_parquet=False)
