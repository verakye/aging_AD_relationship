"""Clean up single voxel CV summaries and OOS predictions for a given dataset.

Identify and optionally delete single-voxel prediction and CV summary files
based on the specified dataset and voxel selection criteria. The script also
provides a safety preview of the files to be deleted. -> Only set `really_delete`
to True if you are sure about the deletion.
"""

# %%
# imports
import subprocess
import sys
from pathlib import Path

from agingad.data_selection_utils import load_zarr_metadata, select_voxels
from agingad.dataset_utils import build_output_name
from agingad.logging_vn import configure_logging, logger

configure_logging()

# %%
# args

dataset_name = sys.argv[1]
n_vox = sys.argv[2]  # if >0 (&& <all) use_random=True, i==0 select power nodes, "all": to be implemented
cohort_split_criteria = sys.argv[3]  # e.g., "50" or "AD"
clean_csvs = sys.argv[4] # if "cleancsvs" delete summary files
clean_cvestimators = sys.argv[5]  # if "cleancv" delete CV estimators (but not final estimator)
split_suffix = f"split-{cohort_split_criteria}"
logger.info(f"Split suffix was set to {split_suffix}")

# for debugging
# dataset_name = "SALD"
# n_vox = "all"
# cohort_split_criteria = "50"
# clean_csvs = "none"
# clean_cvestimators = "cleancv"

if clean_csvs == "cleancsvs":
    clean_csvs = True
    logger.info("CSV cleanup enabled: CV summary files will be deleted.")
else:
    clean_csvs = False
    logger.info("CSV cleanup not enabled: CV summary files will be retained.")

if clean_cvestimators == "cleancv":
    clean_cvestimators = True
    logger.info("CV estimator cleanup enabled: CV estimator files will be deleted.")
else:
    clean_cvestimators = False
    logger.info("CV estimator cleanup not enabled: CV estimator files will be retained.")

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

# Define file names for deletion lists
if clean_csvs:
    pred_txt = single_vox_dir / "delete_single_voxel_files_prediction_oos.txt"
    cv_sum_txt = single_vox_dir / "delete_single_voxel_files_CV_summary.txt"
if clean_cvestimators:
    cv_est_txt = single_vox_dir / "delete_single_voxel_files_CV_estimators.txt"

# %%
# Find single voxel files to delete

if clean_csvs:
    pred_files = sorted(single_vox_dir.glob("*prediction_oos*.csv"))
    cv_sum_files = sorted(single_vox_dir.glob("*CV_summary*.csv"))
if clean_cvestimators:
    cv_est_files = sorted(single_vox_dir.glob("*CV_estimators*.pkl"))

# %%
# Helper function to write list of paths to file
def write_file_list(file_list, out_path):
    with open(out_path, "w") as f:
        for p in file_list:
            f.write(str(p) + "\n")

# Write file lists
if clean_csvs:
    write_file_list(pred_files, pred_txt)
    write_file_list(cv_sum_files, cv_sum_txt)
if clean_cvestimators:
    write_file_list(cv_est_files, cv_est_txt)

# %%
# Delete csv files

if clean_csvs:
    # Safety check — preview first 5 entries from each file list
    logger.info("Preview of prediction files to delete:")
    print("\n".join(str(p) for p in pred_files[:5]))
    print(f"... total: {len(pred_files)} files\n")

    logger.info("Preview of CV summary files to delete:")
    print("\n".join(str(p) for p in cv_sum_files[:5]))
    print(f"... total: {len(cv_sum_files)} files\n")

    # Only delete if explicitly confirmed
    really_delete_csvs = True   # Change to True once sure

    if really_delete_csvs:
        for txt_file in [pred_txt, cv_sum_txt]:
            subprocess.run(["xargs", "rm", "-f"], stdin=open(txt_file))
        logger.info(
            f"Deletion for dataset: {dataset_name} and voxels: "
            f"{vox_sel_suff} completed.")
    else:
        logger.warning(
            "Deletion skipped. Set really_delete_csvs=True to actually remove "
            "the files.")

# %%
# Delete CV estimator files

if clean_cvestimators:
    # Safety check — preview first 5 entries from CV estimator file list
    logger.info("Preview of CV estimator files to delete:")
    print("\n".join(str(p) for p in cv_est_files[:5]))
    print(f"... total: {len(cv_est_files)} files\n")

    # Only delete if explicitly confirmed
    really_delete_cvest = True   # Change to True once sure

    if really_delete_cvest:
        subprocess.run(["xargs", "rm", "-f"], stdin=open(cv_est_txt))
        logger.info(
            f"CV estimator deletion for dataset: {dataset_name} and voxels: "
            f"{vox_sel_suff} completed.")
    else:
        logger.warning(
            "CV estimator deletion skipped. Set really_delete_cvest=True to actually "
            "remove the files.")
