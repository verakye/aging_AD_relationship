# %%
import os
from pathlib import Path
import tempfile
import sys
from agingad.logging_vn import logger, configure_logging, log_versions

import nest_asyncio

from agingad.dataset_utils import _dataset_info, install_dataset
nest_asyncio.apply()
import datalad.api as dl  # noqa E402

configure_logging()
log_versions()

# %% define variables and paths

if len(sys.argv) != 2:
    raise ValueError("Please provide a dataset name as an argument.")
dataset_name = sys.argv[1]
# dataset_name = "ADNI_JD"  # for debugging

ria_store_url = _dataset_info[dataset_name]["ria_store_url"]

project_dir = Path(__file__).resolve().parents[2]
# dir masking script
script_dir = project_dir / 'prel' / '01_preprocessing'

# check existance logs (and derivatives) directory
derivatives_dir = (
    project_dir / 'results' / '01_preproc_derivatives' / dataset_name)
logs_dir = derivatives_dir / 'logs'
logs_dir.mkdir(exist_ok=True, parents=True)

submit_fname = script_dir / f'04_maskVBM_locality_{dataset_name}.submit'
dag_fname = script_dir / f'03_maskVBM_locality_{dataset_name}.dag'

# %% define preamble

# define arguments for executable here
exec_string = (
    '05_maskVBM_locality.py '
    '$(subject) '
    '$(datasetname) '
    '5.0 '  # radius sphere
)

preamble = f"""
# The environment
universe = vanilla
getenv = True

# Resources
request_cpus = 1
request_memory = 5G
request_disk = 100

# Executable
initial_dir = {script_dir}
executable = $(initial_dir)/run_in_venv.sh
transfer_executable = False

arguments = {exec_string}

# Logs
log = {logs_dir}/05_maskVBM_locality_$(subject)_$(datasetname).log
output = {logs_dir}/05_maskVBM_locality_$(subject)_$(datasetname).out
error = {logs_dir}/05_maskVBM_locality_$(subject)_$(datasetname).err
"""

with open(submit_fname, 'w') as submit_file:
    submit_file.write(preamble)
    submit_file.write('queue\n')
logger.info(f"Submit file written to {submit_fname}")

# %% Get subject IDs from datalad dataset and create dag-file per dataset

# Clone each dataset in a temporary directory
with tempfile.TemporaryDirectory() as tmpdir:
    # get the directory of the dataset
    dataset_dir = install_dataset(dataset_name, ria_store_url, Path(tmpdir))

    # Get all entries in the directory
    all_entries = os.listdir(dataset_dir)
    # Filter for directories that start with 'sub' to get subject IDs
    subids = [
        entry for entry in all_entries 
        if entry.startswith('sub') and os.path.isdir(os.path.join(dataset_dir, entry))]
    logger.info(f"Found {len(subids)} subjects in the dataset directory.")

with open(dag_fname, 'w') as dag_file:
    # Add config to throttle no. of submitted jobs to avoid clone racing
    dag_file.write("# Limit number of jobs to avoid too many parallel clones\n")
    dag_file.write("CONFIG prel/01_preprocessing/condor.config\n\n")

    # Get subject IDs names from ID list
    for i_job, subid in enumerate(subids):
        dag_file.write(f'JOB job{i_job} {submit_fname}\n')
        dag_file.write(f'VARS job{i_job} subject="{subid}" '
                       f'datasetname="{dataset_name}"\n\n')
logger.info(f"DAG file written to {dag_fname}")