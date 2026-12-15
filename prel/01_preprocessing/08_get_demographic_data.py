"""Extract and save participant age information from nested datalad dataset.

Script installs a specified dataset from a RIA store, ensures the availability of 
participant metadata files (`participants.tsv`), and extracts participant age information. 
It supports datasets organized either as a single dataset or as a multi-site structure 
(with `participants.tsv` files in site-specific subdirectories).

Main Steps:
-----------
1. Install the dataset and required subdatasets using Datalad (without data).
2. Detect and handle dataset structures with or without site-specific folders.
3. Ensure the presence of the `participants.tsv` file(s) using Datalad.
4. Detect encoding, read participant metadata, and extract age information.
5. Save the resulting age data as a TSV file in a designated output directory.

Usage:
------
    python 08_get_demographic_data.py <dataset_name> <sub_id_col> <demog_list>

Arguments:
---------
    dataset_name (str): The name of the dataset (e.g., "ADNI_JD"). Passed via command-line argument.

Outputs:
--------
    - A TSV file containing extracted age information saved to:
      <out_dir>/<dataset_name>_participants_info.tsv

Requirements:
-------------
    - Datalad must be installed and configured.
    - The dataset must be accessible via the specified RIA store.

"""
# %%
# imports

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
from agingad.dataset_utils import (
    _dataset_info,
    define_composite_index,
    ensure_file_availability,
    get_age,
    get_diagnosis,
    get_site_info,
    get_subject_session_mapping,
    get_subjects_sessions_from_dirs,
    install_dataset,
)
from agingad.logging_vn import configure_logging, log_versions, logger

configure_logging()
log_versions()

# %%
# inputs

# command line input
dataset_name = sys.argv[1]
sub_id_col = int(sys.argv[2])  # column index for subject ID in participants.tsv, mostly 0, but can be 1, e.g. for ADNI
demog_list = sys.argv[3].split(",")  # list of demographic data to extract, e.g. "age,diagnosis_sc"
logger.info(f"List of demographic data to extract: {demog_list}")

# for debugging
# dataset_name = "ADNI_JD"
# sub_id_col = 1  # 0 for SALD, 1 for ADNI

# demog_list = ["age"]  # list of demographic data to extract
# demog_list = ["age", "diagnosis", "site", "sex"]  # only for patient datasets

# data related definitions
ria_store_url = _dataset_info[dataset_name]["ria_store_url"]

# outdirs
project_dir = Path(__file__).resolve().parents[2]
results_dir = project_dir / "results"
out_dir = results_dir / "01_preproc_derivatives"
out_fname = out_dir / f"{dataset_name}_participants_info.tsv"

# %%
# computation

start_time_all = time.time()
with tempfile.TemporaryDirectory() as tmpdir:
    # create temporary directory
    tmp_path = Path(tmpdir)

    # install dataset
    tmp_dataset_dir = install_dataset(
        dataset_name=dataset_name,
        ria_store_url=ria_store_url,
        tmp_path=tmp_path,
    )

    # directories for file
    dataset_derivative_name = f"{dataset_name}_cat12.8.1"
    dataset_derivative_dir = tmp_path / dataset_derivative_name
    inputs_dir = dataset_derivative_dir / "inputs"
    original_dataset_dir = inputs_dir / dataset_name
    participants_fname = original_dataset_dir / 'participants.tsv'

    # for debugging
    logger.info(f"Installed dataset directory: {tmp_dataset_dir}")
    logger.info(f"Expected derivative directory: {dataset_derivative_dir}")
    logger.info(f"Contents of tmp_path: {list(tmp_path.iterdir())}")

    # Get subdatasets (without data)
    for sub_path in ['inputs', str(Path('inputs') / dataset_name)]:
        try:
            subprocess.run(
                ['datalad', 'get', '-n', sub_path],
                check=True, cwd=dataset_derivative_dir)
            logger.info(f"Successfully installed subdataset: {sub_path}")
        except subprocess.CalledProcessError as e:
            logger.warning(f"Failed to install subdataset '{sub_path}': {e}")

    # Ensure participants.tsv is available
    participants_fname_avail = ensure_file_availability(
                file_path=participants_fname,
                dataset_root=original_dataset_dir,
                )
    logger.info(
        f"participants.tsv file available: {participants_fname_avail}")

    # get site information from dataset structure
    sites = get_site_info(dataset_derivative_dir)
    logger.info(f"Sites found: {sites}" if sites else "No sites found.")

    # get session information
    _, sessions = get_subjects_sessions_from_dirs(
            Path(dataset_derivative_dir))

    demog_df = pd.DataFrame()  # initialize empty DataFrame

    # single site or one participants.tsv case (e.g. IXI) (only adds subjects if those have actual data in that session)
    if not sites or participants_fname.exists():
        subject_session = get_subject_session_mapping(dataset_derivative_dir)

        participants_df = define_composite_index( #TODO currently always using first session and first site. Check with other datasets!
            participants_fname, sub_id_col=sub_id_col, sessions=sessions,
            sites=sites, subject_sessions=subject_session,
            dataset_name=dataset_name,
            )

        # set index to subject_key
        if participants_df is not None:
            demog_df.index = participants_df.index

        # Add age information
        if "age" in demog_list: 
            logger.info("Extracting age information...")
            try:
                age_df = get_age(participants_df)
                demog_df = pd.concat([demog_df, age_df], axis=1)
                logger.info("Participant age extracted successfully.")
            except Exception as e:
                logger.warning(f"Failed to extract age. Error: {e}")
        # add diagnosis information
        if any("diagnosis" in s for s in demog_list):
            logger.info("Extracting diagnosis information...")
            try:
                diagnosis_df = get_diagnosis(participants_df)
                demog_df = pd.concat([demog_df, diagnosis_df], axis=1)
                logger.info("Participant diagnosis extracted successfully.")
            except Exception as e:
                logger.warning(f"Failed to extract diagnosis. Error: {e}")
        # add site information if in demog_list and if listed in particitpants.tsv
        if "site" in demog_list:
            logger.info("Extracting site information from participants.tsv...")
            try:
                site_df = pd.DataFrame(participants_df["site"])
                demog_df = pd.concat([demog_df, site_df], axis=1)
                logger.info("Participant site extracted successfully.")
            except Exception as e:
                logger.warning(f"Failed to extract site. Error: {e}")
        if "sex" in demog_list:
            logger.info("Extracting sex information from participants.tsv...")
            try:
                sex_col = next(c for c in participants_df.columns if c.strip().lower() == "sex")
                sex_df = pd.DataFrame(participants_df[sex_col])
                demog_df = pd.concat([demog_df, sex_df], axis=1)
                logger.info("Participant sex extracted successfully.")
            except Exception as e:
                logger.warning(f"Failed to extract sex. Error: {e}")

    # handle participants.tsv being within each site  
    else:
        logger.warning(
            "Multiple sites detected. Processing code currently not implemented!")

compute_time_all = time.time() - start_time_all
logger.info("Compute time one subject: {:.2f} seconds".format(compute_time_all))
# tmpdir and dataset are cleaned up automatically

# save to disk
if demog_df is not None:
    out_dir.mkdir(parents=True, exist_ok=True)
    demog_df.to_csv(out_fname, sep="\t", index=True, header=True)
else:
    logger.warning("No participant data extracted. Nothing was saved.")

# %%
# independent for getting the actually used dem_df, but to check other demographics such as sex distributions

# read inputs tsv file
tsv_input_fname = (Path(__file__).resolve().parents[2] / "data/ADNI_BIDS_JD/participants.tsv")
tsv_input = pd.read_csv(tsv_input_fname, delimiter="\t", index_col="participant_id")

# read the already previously saved demog_df
project_dir = Path(__file__).resolve().parents[2]
results_dir = project_dir / "results"
preproc_dir = results_dir / "01_preproc_derivatives"
dem_df = pd.read_csv(
    preproc_dir / "ADNI_JD_participants_info.tsv", index_col=0, sep="\t")

# adjust the subject ID column of dem_df to match the original tsv participant ID, i.e. drop the session indicator
dem_df_modid = dem_df.copy()
dem_df_modid["subject_id_mod"] = dem_df_modid.index.str.split("_").str[0]

# swap index to the modified subject ID
dem_df_modid.set_index("subject_id_mod", inplace=True)

# filter from original tsv the subjects that are in dem_df
tsv_input_filtered = tsv_input[tsv_input.index.isin(dem_df_modid.index)]

# get df for CN and AD subjects
tsv_input_filtered_cn = tsv_input_filtered[tsv_input_filtered["diagnosis_sc"] == "CN"]
tsv_input_filtered_ad = tsv_input_filtered[tsv_input_filtered["diagnosis_sc"] == "AD"]

# check number of females per diagnosis
n_fem = tsv_input_filtered.groupby("diagnosis_sc")["sex"].apply(lambda x: (x == "F").sum())
# counter check: n_male
n_male = tsv_input_filtered.groupby("diagnosis_sc")["sex"].apply(lambda x: (x == "M").sum())