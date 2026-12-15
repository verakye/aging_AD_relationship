"""Prepare .dag and .submit file for voxel-wise jobs for OCSVM prediction.

Get list of selected voxels and user-defined parameters to generate 
submit and DAG files for processing single voxel results.

Specification of n_vox==0 leads to usage of Power Nodes, n_vox>0
(but < len(voxel_names_all)) leads to random selection of n_vox voxels and
n_vox="all" will create a dag file containing all voxels. 

cohort_split_column and cohort_split_criteria define the criteria 
in the demographics data based on which to define the train and test cohort.
"""

# %%
# imports  # noqa: D100
import sys
from pathlib import Path

from agingad.data_selection_utils import (
    load_zarr_metadata,
    select_voxels,
)
from agingad.dataset_utils import build_output_name
from agingad.logging_vn import configure_logging, logger

configure_logging()

# %%
# Config

# input arguments
dataset_name = sys.argv[1]
n_vox = sys.argv[2]  # if >0 (&& <all) use_random=True, i==0 select power nodes, "all": to be implemented
cohort_split_column = sys.argv[3]  # e.g., "Age" or "diagnosis_sc"
cohort_split_criteria = sys.argv[4] # e.g. "50" or "AD"

# parameter settings
file_extension = "zarr"
kind = "locality"
da_name = "GM_Locality"
lazy = True # load data lazy or eager

# directories
project_dir = Path(__file__).resolve().parents[2]
results_dir = project_dir / "results"
pred_dir = results_dir / "02_OCSVM" / dataset_name
in_dir = results_dir / "01_preproc_derivatives"
script_dir = project_dir / 'prel' / '02_prediction_OCSVM'

# %%
# load voxel metdata

fname = build_output_name(
    dataset_name, kind=kind, file_extension=file_extension
)
gm_meta, voxel_names_all, subjects_all = load_zarr_metadata(
        in_dir, fname, da_name, lazy=lazy,
    )

# select voxels
selected_voxels, vox_sel_suff = select_voxels(voxel_names_all, n_vox=n_vox)

# %%
# define dependent directories

# general subdirection for voxel selection
vox_selection_out_dir = pred_dir / vox_sel_suff / f"split-{cohort_split_criteria}"

# logs
logs_dir = vox_selection_out_dir / 'logs'
logs_dir.mkdir(exist_ok=True, parents=True)
# output directory for voxelwise results
voxwise_out_dir = vox_selection_out_dir / "single_voxel_results"
voxwise_out_dir.mkdir(exist_ok=True, parents=True)

# %%
# define fnames

submit_fname = (
    script_dir / f'04_voxelwise_ocsvm_{dataset_name}_{vox_sel_suff}_split-{cohort_split_criteria}.submit')
dag_fname = script_dir / f'03_voxelwise_ocsvm_{dataset_name}_{vox_sel_suff}_split-{cohort_split_criteria}.dag'

# %% define preamble

# define arguments for executable here
exec_string = (
    '05_ocsvm_single_voxel.py '
    '$(voxel) '
    '$(datasetname) '
    '$(cohort_split_column) '
    '$(cohort_split_criteria) '
    '$(voxwise_out_dir) '
)

preamble = f"""
# The environment
universe = vanilla
getenv = True

# Resources
request_cpus = 1
request_memory = 5G
request_disk = 50

# Executable
initial_dir = {script_dir}
executable = $(initial_dir)/run_in_venv.sh
transfer_executable = False

arguments = {exec_string}

# Logs
log = {logs_dir}/05_ocsvm_single_voxel_$(voxel)_$(datasetname).$(Cluster).$(Process).log
output = {logs_dir}/05_ocsvm_single_voxel_$(voxel)_$(datasetname).$(Cluster).$(Process).out
error = {logs_dir}/05_ocsvm_single_voxel_$(voxel)_$(datasetname).$(Cluster).$(Process).err
"""

with open(submit_fname, 'w') as submit_file:
    submit_file.write(preamble)
    submit_file.write('queue\n')

logger.info(f"Created submit file: {submit_fname}")

# %% 
# write voxel names in dag file

with open(dag_fname, 'w') as dag_file:
    # Get voxel names from ID list
    for i_job, vox_id in enumerate(selected_voxels):
        dag_file.write(f'JOB job{i_job} {submit_fname}\n')
        dag_file.write(f'VARS job{i_job} voxel="{vox_id}" '
                       f'datasetname="{dataset_name}" '
                       f'cohort_split_column="{cohort_split_column}" '
                       f'cohort_split_criteria="{cohort_split_criteria}" '
                       f'voxwise_out_dir="{voxwise_out_dir}"\n\n')
    
logger.info(f"Created DAG file: {dag_fname}")