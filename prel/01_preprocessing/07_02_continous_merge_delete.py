"""Continously check if there are newly written .zarr files, merge and delete.

To save disk space, merge the single subject .zarrs into a master and directly 
delete the single subject file on the run. 
The script should be run in parallel to submitting the .dag for the computations
in a screen session in the terminal.
"""

import os
import sys
import shutil
import time
from pathlib import Path
import numcodecs
import xarray as xr
import zarr
import numpy as np
from agingad.logging_vn import logger, configure_logging, log_versions

configure_logging()
log_versions()

# directories
dataset_name = sys.argv[1]  # "ADNI_JD"
project_dir = Path(__file__).resolve().parents[2]
dataset_dir = project_dir / "results" / "01_preproc_derivatives" / dataset_name
out_fname = project_dir / "results" / "01_preproc_derivatives" / f"{dataset_name}_locality_MASTER.zarr"

# configurations
if len(sys.argv) > 2:
    EXPECTED_TOTAL = int(sys.argv[2])
else:
    EXPECTED_TOTAL = np.inf  # if not provided, run indefinitely until manually stopped (e.g. with Ctrl+C)
    logger.error(
        "Expected total number of expected merges as second argument. But was"
        "not provided. Script will run indefinitely until manually stopped "
        "(e.g. with Ctrl+C).")
da_name = "GM_Locality"
compressor = numcodecs.Zstd(level=5)

# helper function to check number of already integrated subjects
def get_master_count():
    """Return how many subjects are already merged in the master .zarr."""
    if not out_fname.exists():
        return 0
    try:
        # Open with consolidate=True is quicker
        ds = xr.open_zarr(out_fname, consolidated=True)
        return len(ds.subject)
    except Exception as e:
        logger.error(f"Error in reading master .zarr: {e}")
        return 0

logger.info(
    f"Start merging for dataset: {dataset_name}. Goal: {EXPECTED_TOTAL} subjects.")

merge_time = time.time()
while True:
    current_count = get_master_count()
    
    # Find all .zarr data
    logger.info("Checking for new .zarr files to merge...")
    zarr_paths = sorted(dataset_dir.glob("*_locality.zarr"))
    logger.info(
        f"Status: {current_count}/{EXPECTED_TOTAL} in master. "
        f"Found {len(zarr_paths)} .zarr files to merge.")
    
    # stop criteria
    if current_count >= EXPECTED_TOTAL:
        logger.info(
            f"Reached expected total of {EXPECTED_TOTAL} merges. Stopping.")
        zarr.consolidate_metadata(out_fname)
        logger.info("Metadata consolidated.")
        break

    if not zarr_paths:
        logger.info("Wait for new data... (next check in 10 min)")
        time.sleep(600)
        continue

    for zp in zarr_paths:
        # ignore temp files (wait for relabeling from 05_maskVBM_locality.py to avoid race conditions)
        if zp.name.startswith("TEMP_"):
            continue

        subject_key = zp.name.replace("_locality.zarr", "")
        
        # safety check: Are the data completely written?
        # check if folder is older than 15 min to avoid race conditions
        if (time.time() - os.path.getmtime(zp)) < 900:
            continue

        try:
            logger.info(f"Reading Zarr for subject: {subject_key}")
            with xr.open_zarr(zp, chunks={}) as ds_source:
                # Keep it lazy / chunked to avoid loading into memory
                da = ds_source[da_name]
                # da = da.expand_dims(subject=[subject_key])  # ensure subject is dimension

                # check for NaNs/empty data before merging
                if da.isnull().all():
                    logger.error(
                        f"{subject_key} contains only NaN values. "
                        "Skipping...")
                    continue

                # append master
                if not out_fname.exists():
                    logger.info(f"Creating new merged Zarr at {out_fname}")
                    da.to_zarr(
                        out_fname,
                        encoding={da_name: {"compressor": compressor}},
                        zarr_format=2,
                        mode="w",
                        consolidated=False,  # for compatibility with append mode
                    )
                else:
                    logger.info(
                        f"Appending subject {subject_key} to existing Zarr "
                        f"at {out_fname}")
                    da.to_zarr(
                        out_fname,
                        # encoding={da_name: {"compressor": compressor}},  # needed - no, was set at creation
                        # zarr_format=2,  # needed - no, ignored in append mode
                        mode="a",  # append to existing data
                        append_dim="subject",
                    )
                logger.info(f"{subject_key} merged into master.")

            # double check if subject is in master before deleting
            time.sleep(2)  # small delay to ensure data is written
            zarr.consolidate_metadata(out_fname)
            with xr.open_zarr(out_fname, consolidated=True) as ds_master:
                if subject_key in ds_master.subject.values:
                    # delete single subject .zarr (to save disk space)
                    shutil.rmtree(zp)
                    logger.info(
                        f"{subject_key} confirmed in master -> deleted "
                        "single subject file.")
                else:
                    logger.error(
                        f"{subject_key} not found in master after merge. "
                        "Not deleting source file.")
        except Exception as e:
            logger.error(f"Error in appending {subject_key}: {e}")
    
    # Consolidate the metadata after X runs (to avoid splitting)
    if out_fname.exists():
        zarr.consolidate_metadata(out_fname)
        logger.info("Metadata consolidated.")

