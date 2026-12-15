"""Average GM info of neighborhodd (sphere) per voxel and combine all voxels - ADNI dataset.

Run as python script with args:
For example Power Nodes:
    python ./01_average_voxel_locality.py power \
        --pred_dataset_name ADNI_JD \
        --pred_split_criteria AD \ 
        --outsel_dataset_name SALD

For example Age outlier voxels:
    python ./01_average_voxel_locality.py age_outlier \
        --pred_dataset_name ADNI_JD \
        --pred_split_criteria AD \
        --outsel_dataset_name SALD \
        --outsel_split_criteria 50 \
        --outsel_voxels_mind_dist 14 \
"""

# %%
# imports  # noqa: D100
from pathlib import Path
import argparse

from agingad.data_selection_utils import (
    load_zarr_metadata,
    select_voxels_supervised_classify,
    remap_voxel_name,
    average_gm_locality,
)
from agingad.dataset_utils import build_output_name
from agingad.logging_vn import configure_logging, logger

configure_logging()

# %%
# Config

# parse arguments depending on voxel selection mode
parser = argparse.ArgumentParser(
    description="Voxel selection for aggregation for supervised classification")
subparsers = parser.add_subparsers(dest="mode", required=True)

# --- Common args for both modes
def add_common_args(p): # noqa: D103
    p.add_argument("--pred_dataset_name", required=True)
    p.add_argument("--pred_split_criteria", required=True)
    p.add_argument("--outsel_dataset_name", required=True)

# --- Power mode
parser_power = subparsers.add_parser(
    "power", help="Select voxels based on Power atlas")
add_common_args(parser_power)

# --- Age outlier mode
parser_age = subparsers.add_parser(
    "age_outlier", help="Select voxels from age outlier CSVs")
parser_age.add_argument("--outsel_split_criteria", required=True)
parser_age.add_argument("--outsel_voxels_mind_dist", required=True)
add_common_args(parser_age)

# for running as script with args
args = parser.parse_args()
logger.info(f"Running merging for voxels selected by mode: {args.mode}")

# %%
# parameter settings
file_extension = "zarr"
kind = "locality"
da_name = "GM_Locality"
lazy = True # load data lazy or eager

# directories
project_dir = Path(__file__).resolve().parents[3]
results_dir = project_dir / "results"
pred_dir = results_dir / "04_supervised_classification" / "04_02_averageGM_predictions" / args.pred_dataset_name
if not pred_dir.exists():
    pred_dir.mkdir(parents=True, exist_ok=True)
in_dir = results_dir / "01_preproc_derivatives"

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
logger.info("Loaded selected voxels' metadata for averaging.")

# %%
# out_dir for averaged voxel data

# file name
if "power" in args.mode:
    fname_mergedGM = pred_dir / f"{vox_sel_suff}_{args.pred_split_criteria}_avgGM.csv"
elif "age_outlier" in args.mode:
    fname_mergedGM = (
        pred_dir / f"{vox_sel_suff}_{args.pred_split_criteria}_split-"
        f"{args.outsel_split_criteria}_mindist-{args.outsel_voxels_mind_dist}"
        "_avgGM.csv")

# check if file alread exists, if yes skip processing
if fname_mergedGM.exists():
    logger.info(f"File {fname_mergedGM} already exists, skipping processing.")
    exit()

# %%
# re-name voxels to prediction cohort (voxel sel. was from different dataset)

sel_voxels = set(selected_voxels)  # improve lookup from O(n) to O(1)

renamed_selected_voxels = [
    remap_voxel_name(v, args.pred_dataset_name, voxel_names_all)
    for v in sel_voxels
]
logger.info("Re-mapped selected voxel names to prediction cohort.")

# %%
# load voxel data and average locality

gm_avg_df = average_gm_locality(
    gm_meta,
    renamed_selected_voxels,
    drop_empty=True,
)

# %%
# save averaged GM data
gm_avg_df.to_csv(fname_mergedGM)
logger.info(f"Saved averaged GM data to {fname_mergedGM}")