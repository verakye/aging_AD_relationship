"""Perform statistical analysis on voxel-wise outlier predictions.

Load voxel metadata, selects specific voxels, compute outlier group differences,
and saves the results to a CSV file.
"""

# %%
# imports
import sys
from pathlib import Path

import pandas as pd
from agingad.data_selection_utils import (
    load_zarr_metadata,
    select_voxels,
)
from agingad.dataset_utils import build_output_name
from agingad.logging_vn import configure_logging, logger
from agingad.model_stats import test_voxelwise_outlier_group_differences

configure_logging()
# %%
# Args
dataset_name = sys.argv[1]
n_vox = sys.argv[2]  # int or "all"
cohort_labels = [str(x) for x in sys.argv[3].split(",")]  # e.g. AD,healthy or old,young - test cohort first!!
logger.info(f"Cohort labels were set to {cohort_labels}")
cohort_split_criteria = sys.argv[4]  # e.g. "50" or "AD"
split_suffix = f"split-{cohort_split_criteria}"
logger.info(f"Split suffix was set to {split_suffix}")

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
logger.info(f"Voxel selection suffix set to: {vox_sel_suff}")

# --- Locate merged voxel results ---
vox_selection_out_dir = pred_dir / vox_sel_suff / split_suffix
merged_vox_dir = vox_selection_out_dir / "merged_voxel_results"

predictions_fname = merged_vox_dir / f"Predictions_OOS_{vox_sel_suff}_{split_suffix}.csv"
if not predictions_fname.exists():
    logger.error(f"Predictions file not found: {predictions_fname}")

logger.info(f"Loading merged predictions: {predictions_fname}")
df_oos_voxel_predictions = pd.read_csv(predictions_fname)

# %%
# --- Compute statistics ---
logger.info("Computing voxelwise outlier group differences...")
stats_df = test_voxelwise_outlier_group_differences(df_oos_voxel_predictions, cohort_labels)

# --- Save results ---
output_dir = merged_vox_dir
compress_csv = False
if compress_csv:
    out_name_stats = f"OOS_stats_comparisons_{vox_sel_suff}_{split_suffix}.csv.gz"
    fname_stats = output_dir / out_name_stats
    stats_df.to_csv(fname_stats, index=True, compression="gzip")
else:
    out_name_stats = f"OOS_stats_comparisons_{vox_sel_suff}_{split_suffix}.csv"
    fname_stats = output_dir / out_name_stats
    stats_df.to_csv(fname_stats, index=True)

logger.info(f"Saved statistics to {fname_stats}")
