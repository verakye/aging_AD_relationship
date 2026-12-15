# %%  # noqa: D100
# imports

import sys
import tempfile
import time
from pathlib import Path

import nest_asyncio
import numcodecs
import shutil
import os

import pandas as pd

# from nilearn import image
from agingad.dataset_utils import (
    _dataset_info,
    generate_key,
    get_vbm_image,
    install_dataset,
)
from agingad.logging_vn import configure_logging, log_versions, logger
from agingad.preproc_utils import (
    apply_mask_to_vbm,
    build_voxel_locality_xarray,
    create_voxel_labels,
    define_neighbors,
    get_gm_mask,
    test_define_neighbors,
)

nest_asyncio.apply()
import datalad.api as dl  # noqa E402

configure_logging()
log_versions()

# %%
# inputs

# from submit file
subid = sys.argv[1]
dataset_name = sys.argv[2]
radius = float(sys.argv[3])  # Radius in mm

# VBM related definitions
ria_store_url = _dataset_info[dataset_name]["ria_store_url"]

# locality related definitions
da_name = "GM_Locality"  # Name for the xarray.DataArray, required for saving and loading

# Construct subject/session key
sesid = _dataset_info[dataset_name]["session"]
sesid = None if sesid == "nan" else sesid
site = _dataset_info[dataset_name]["site"]
site = None if site == "nan" else site

subject_key = generate_key(dataset_name, subid)

# GM mask related input
mask_url = "https://zenodo.org/records/7696138/files/"
mask_name = "CAT12_IXI555_MNI152_TMP_GS_GMprob0.2_clean.nii.gz"

# input for masker application
project_dir = Path(__file__).resolve().parents[2]
# i/o_dir masker
mask_dir = project_dir / "data" / "masks"
mask_dir.mkdir(parents=True, exist_ok=True)
masker_name = f"{dataset_name}_GMmasker.joblib"
masker_out_fname = mask_dir / masker_name
# out_dir derivatives
derivatives_dir = (
    project_dir / "results" / "01_preproc_derivatives" / dataset_name
)
derivatives_dir.mkdir(parents=True, exist_ok=True)

# %%
# computation

start_time_all = time.time()
with tempfile.TemporaryDirectory() as tmpdir:
    # create temporary directory
    tmp_path = Path(tmpdir)

    # VBM data
    # install dataset
    tmp_dataset_dir = install_dataset(
        dataset_name=dataset_name,
        ria_store_url=ria_store_url,
        tmp_path=tmp_path,
    )

    # get and load VBM nifti
    vbm_img = get_vbm_image(
        dataset_dir=tmp_dataset_dir, subid=subid, sesid=sesid
    )

    # get GM mask
    # tmp_mask_fname = tmp_path / "masks" / mask_name
    shared_mask_fname = mask_dir / mask_name # use shared donwload directory for mask to avoid race conditions
    gm_mask_img = get_gm_mask(
        mask_url=mask_url, mask_name=mask_name, mask_out_fname=shared_mask_fname
    )

    # apply mask to VBM image
    vbm_data_masked, gm_mask_resampled_binary = apply_mask_to_vbm(
        vbm_img=vbm_img,
        gm_mask_img=gm_mask_img,
        masker_path=masker_out_fname,
        save_masker=True,
    )

    # label voxel coordinates
    mni_coords, vox_labels = create_voxel_labels(
        vbm_img=vbm_img,
        gm_mask_resampled_binary=gm_mask_resampled_binary,
        vbm_data_masked=vbm_data_masked,
        dataset_name=dataset_name,
    )
    # Create non-aggregated DataFrame
    gm_vox_df = pd.DataFrame(vbm_data_masked, columns=vox_labels)
    gm_vox_df.index = [subject_key]

    logger.info("Did not save original masked VBM data to disk to save space")

    # define locality
    neighbors_list = define_neighbors(mni_coords, radius=radius)
    test_define_neighbors(neighbors_list, mni_coords, radius=radius)

    # Multi-variate features - Define locality
    # build xarray for each subject with GM from neighboring voxels for each voxel
    da_time = time.time()
    gm_locality_da = build_voxel_locality_xarray(
        vbm_data_masked, neighbors_list, subject_key, vox_labels,
        da_name=da_name,
    )
    logger.info(
        "Time to build locality xarray: {:.2f} seconds".format(
            time.time() - da_time
        ))
    
    # do "atomic" saving to avoid race conditions with the 07_02_continous_megr_and_delete.py
    sbj_derivatives_dir = derivatives_dir / f"{subject_key}_locality.zarr"  # actual final path
    sbj_tmp_derivatives_dir = derivatives_dir / f"TEMP_{subject_key}_locality.zarr"  # tmp path for atomic write

    # check if old TMP folder exists from previous failed run
    if sbj_tmp_derivatives_dir.exists():
        shutil.rmtree(sbj_tmp_derivatives_dir)
        logger.warning(
            f"Found existing temporary directory {sbj_tmp_derivatives_dir} "
            "from previous run. Deleted it to avoid race conditions."
        )

    # save to disk (tmp dir) (use zarr for compression; otherwise 1sbj about 2.2GB)
    compressor = numcodecs.Zstd(level=5)
    gm_locality_da.to_zarr(
        sbj_tmp_derivatives_dir,  # save first to temporary directory
        encoding={da_name: {"compressor": compressor, "dtype": "float32"}},
        zarr_format=2,
        mode="w",  # overwrite existing data, use "a" to append, use w- to prevent overwriting (safe mode)
        )

    logger.info(
        "VBM data including multi-variate locality saved to "
        f"{sbj_tmp_derivatives_dir}"
    )

    # rename the temporary directory to the final name (atomic move) (merge script should only see it now)
    os.rename(sbj_tmp_derivatives_dir, sbj_derivatives_dir)
    logger.info(f"Single subject .zarr moved to: {sbj_derivatives_dir.name}")

compute_time_all = time.time() - start_time_all
logger.info("Compute time one subject: {:.2f} seconds".format(compute_time_all))
# tmpdir and dataset are cleaned up automatically
