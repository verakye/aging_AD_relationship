# %%
# imports

import sys
import numcodecs
import xarray as xr
import numpy as np
from tqdm import tqdm
from pathlib import Path
import time

from agingad.dataset_utils import build_output_name
from agingad.logging_vn import configure_logging, logger
import zarr

configure_logging()

# %%
# parameters
pred_dataset_name = sys.argv[1]
batch_size = int(sys.argv[2]) if len(sys.argv) > 2 else 100  # default to 100 if not provided

# --- Parameters for metadata loading ---
file_extension = "zarr"
kind = "locality"
da_name = "GM_Locality"
lazy = True

input_name = build_output_name(
    pred_dataset_name, kind=kind, file_extension=file_extension)
output_name = input_name.replace("locality", "locality_averaged")

# %%
# directories
project_dir = Path(__file__).resolve().parents[2]
preproc_dir = project_dir / "results" / "01_preproc_derivatives"
input_path = preproc_dir / input_name # The 3D file (subject, voxel, neighbor) - chunked based on subjects: chunksize=(1, 23197, 22) 
output_path = preproc_dir / output_name # 2D: (subjects, voxels)

# %%
# Load locality metadata

logger.info(f"Load locality data: {input_path}")
ds = xr.open_zarr(input_path, chunks={})
da = ds[da_name]

n_subjects = da.shape[0]
n_voxels = da.shape[1]

# %%
# 1. Initialize empty .zarr with the target structure (subjects x voxels) - no data loading
# Use chunking based on subjects, for optimized down the line writes

logger.info("Initalize target data...")

# Create template (no data loading)
template = xr.Dataset(
    {"GM_Avg": (
        ("subject", "voxel"),
        np.zeros((n_subjects, n_voxels), dtype="float32")
        )},
    coords={
        "subject": da.coords["subject"],
        "voxel": da.coords["voxel"]
    }
).chunk({"subject": -1, "voxel": 5000}) # optimized for column lookup

# Write only metadata/structure to disk (compute=False)
compressor = numcodecs.Zstd(level=5)
encoding = {
    "GM_Avg": {
        "compressor": compressor,
        "chunks": (n_subjects, 5000),  # chunking on disk
        }
    }
template.to_zarr(
    output_path,
    encoding=encoding,
    zarr_format=2,
    mode="w",
    compute=False,
    consolidated=False,
    )
logger.info(f"Target .zarr initialized at {output_path}")

# %%
# 2. Batch-Processing
start_all = time.time()

for i in tqdm(range(0, n_subjects, batch_size)):
    block_time = time.time()
    end_idx = min(i + batch_size, n_subjects)

    # Average locality for batch
    block_avg = da.isel(
        subject=slice(i, end_idx)).mean(dim="neighbor", skipna=True).compute()

    # Create small dataset for this batch
    block_ds = block_avg.to_dataset(name="GM_Avg")

    # delete variables/coordinates that don't have subject dimension (voxel)
    # also delete subject because reference based on indices
    # drop coordinates completely to only keep data variable
    block_ds_clean = block_ds.drop_vars(block_ds.coords) 

    # Write batch at exact position of dataset (using region-based write)
    block_ds_clean.to_zarr(
        output_path, 
        region={"subject": slice(i, end_idx)}, 
        mode="r+",
        consolidated=False,
    )
    print(f"Batch {i}-{end_idx} processed and written in {time.time() - block_time:.2f}s")

# consolidate metadata after all batches are written
logger.info("Consolidating metadata after batch processing...")
zarr.consolidate_metadata(output_path)

total_time = time.time() - start_all
logger.info(f"Averaging done. Total time: {total_time/60:.2f} minutes.")
logger.info(f"Locality averaged .zarr at: {output_path}")
