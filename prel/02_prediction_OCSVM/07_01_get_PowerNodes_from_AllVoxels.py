"""Get OCSVM CV Summary, Predictions OOS, and Stats for Power Nodes from All Voxels.

Load OCVM results and statistics for all voxels to extract the predictions etc
for the voxels closests to the location of Power nodes for different age splits.

For effect size visualization purposes only. Not relevant for voxel selection or
average GM features. Relevant and considered in cross cohort predictions 
(04_03_OCSVM_decision_distance/01_02_OCVM_crosscohort_prediction.py etc) for 
distance features.  
"""

import sys
from pathlib import Path
import pandas as pd

from agingad.data_selection_utils import load_zarr_metadata, select_voxels
from agingad.dataset_utils import build_output_name
from agingad.io_utils import merge_voxel_results_streaming
from agingad.logging_vn import configure_logging, logger

configure_logging()

# %%
# args

dataset_name = sys.argv[1] # "SALD"
cohort_split_criteria = sys.argv[2]  # e.g. "50" or "35"
split_suffix = f"split-{cohort_split_criteria}"

# for debugging
# dataset_name = "SALD"
# n_vox = "10"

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

# select all voxels
_, vox_sel_suff_all = select_voxels(voxel_names_all, n_vox='all')

# select power nodes
selected_voxel_names_power, vox_sel_suff_power = select_voxels(voxel_names_all, n_vox=0)

# %%
# selection dependent directories

vox_selection_out_dir_all = pred_dir / vox_sel_suff_all / split_suffix
vox_selection_out_dir_power = pred_dir / vox_sel_suff_power / split_suffix
merged_vox_dir_all = vox_selection_out_dir_all / "merged_voxel_results" 
merged_vox_dir_power = vox_selection_out_dir_power / "merged_voxel_results"
merged_vox_dir_power.mkdir(exist_ok=True, parents=True)

# %%
# Load predictions, cv_summaries, and OOS stats from all voxel directories

# fnames for all voxels
predictions_all_fname = merged_vox_dir_all / f"Predictions_OOS_{vox_sel_suff_all}_{split_suffix}.csv"
cv_summary_all_fname = merged_vox_dir_all / f"CV_Summary_{vox_sel_suff_all}_{split_suffix}.csv"
stats_all_fname = merged_vox_dir_all / f"OOS_stats_comparisons_{vox_sel_suff_all}_{split_suffix}.csv"

# load csvs for all voxels
predictions_all_df = pd.read_csv(predictions_all_fname)
logger.info(f"Loaded predictions for all voxels: {predictions_all_fname}")
cv_summary_all_df = pd.read_csv(cv_summary_all_fname)
logger.info(f"Loaded CV summary for all voxels: {cv_summary_all_fname}")
stats_all_df = pd.read_csv(stats_all_fname)
logger.info(f"Loaded OOS stats comparisons for all voxels: {stats_all_fname}")

# %%
# extract values for power nodes from all voxels' results and save in new files

# select 
predictions_power_df = predictions_all_df[predictions_all_df['voxel'].isin(selected_voxel_names_power)]
logger.info(f"Selected predictions for power nodes: {len(predictions_power_df.voxel.unique())} rows")
cv_summary_power_df = cv_summary_all_df[cv_summary_all_df['voxel'].isin(selected_voxel_names_power)]
logger.info(f"Selected CV summary for power nodes: {len(cv_summary_power_df.voxel.unique())} rows")
stats_power_df = stats_all_df[stats_all_df['voxel'].isin(selected_voxel_names_power)]
logger.info(f"Selected OOS stats comparisons for power nodes: {stats_power_df.shape[0]} rows")

# fnames for power nodes selection
predictions_power_fname = merged_vox_dir_power / f"Predictions_OOS_{vox_sel_suff_power}_{split_suffix}.csv"
cv_summary_power_fname = merged_vox_dir_power / f"CV_Summary_{vox_sel_suff_power}_{split_suffix}.csv"
stats_power_fname = merged_vox_dir_power / f"OOS_stats_comparisons_{vox_sel_suff_power}_{split_suffix}.csv"

# save
predictions_power_df.to_csv(predictions_power_fname, index=False)
logger.info(f"Saved predictions for power nodes: {predictions_power_fname}")
cv_summary_power_df.to_csv(cv_summary_power_fname, index=False)
logger.info(f"Saved CV summary for power nodes: {cv_summary_power_fname}")
stats_power_df.to_csv(stats_power_fname, index=False)
logger.info(f"Saved OOS stats comparisons for power nodes: {stats_power_fname}")

