"""Utility functions for handling datasets in the aging_AD_relationship project."""

# imports
from collections import defaultdict
import os
import subprocess
from pathlib import Path

# workaround to import datalad when using with ipykernel
import chardet
import nest_asyncio

import pandas as pd
from nilearn import image
import re

from agingad.logging_vn import logger, raise_error

nest_asyncio.apply()
import datalad.api as dl  # noqa E402


# -> access in 01_maskVBM_locality.py
"""
A dictionary containing the used datasets with their respective session
and site information. If there is no site or session information then use 'nan'.
Each dataset entry is a dictionary that must contain at least the following keys:
* 'session': the session to be used from this dataset (e.g. 'ses-1', 'ses-M00')
* 'site': the site to be used from this dataset (e.g. 'Brown', 'nan')
"""
_dataset_info = {
    'SALD': {
        'session': 'nan',
        'site': 'nan',
        'subject_dem_extension': 'sub-0',
        'ria_store_url': "<path_or_url_to_SALD_cat12.8.1_RIA_store>",
    },
    'ADNI_JD': {  # mix of ADNI1, ADNI GO, 2, and 3 cohort, based on JD dataset, my preprocessing
        'session': 'ses-M000',  # number indicates months since baseline
        'site': 'nan',
        'ria_store_url': "<path_to_ADNI_JD_cat12.8.1_RIA_store>",
    },
}


def install_dataset(dataset_name: str, ria_store_url: str, tmp_path: Path) -> Path:
    """Install a datalad dataset and return the path to the directory.
    
    Best to use within a with-block that creates a temporary 
    directory to ensure cleanup.

    Parameters
    ----------
    dataset_name: str
        Name of the dataset (e.g., "1000brains").
    ria_store_url: str
        #Old version: Base RIA store URL (without the dataset suffix).
        #New version: RIA store URL as defined in dataset_utils:_dataset_info
    tmp_path: Path
        Path to the temporary directory where the dataset will be installed.

    Returns
    -------
    - Path: VBM NIfTI image path
    
    """
    # Construct dataset-specific RIA URL
    dataset_ria_url = ria_store_url
    dataset_derivative_name = dataset_name+"_cat12.8.1"
    dataset_dir = tmp_path / dataset_derivative_name
    
    # Install dataset using Datalad
    if not dataset_dir.exists():
        logger.info(f"Cloning dataset {dataset_name} into temporary directory: {dataset_dir}...")
        try:
            dl.install(path=dataset_dir, source=dataset_ria_url)
        except Exception as e:
            raise_error(f"Failed to install dataset {dataset_name} from {dataset_ria_url}: {e}")
    else:
        logger.info(f"Dataset {dataset_name} already installed in {dataset_dir}.")

    return dataset_dir


def get_vbm_image(dataset_dir: Path, subid: str, sesid: str):
    """Get a VBM nifti image and return Nifit1Image file object.
    
    Get a VBM nifti image for the given subject and session from a previously
    installed dataset and returns the Nifit1Image file object.

    Parameters
    ----------
    dataset_dir: Path
        Path object representing the directory where the dataset was previously installed (e.g., temporary directory).
    subid: str
        String representing the Subject ID (e.g., "sub-997684").
    sesid: str
        String representing the Session ID (e.g., "ses-1").

    Returns
    -------
    - Nifti1Image: VBM NIfTI image

    """
    # Build expected file path for the VBM image
    if not sesid:
        image_fname = dataset_dir / subid / "mri" / f"mwp1{subid}_T1w.nii.gz"
    else:
        image_fname = dataset_dir / subid / sesid / "mri" / f"mwp1{subid}_{sesid}_T1w.nii.gz"

    if image_fname.is_symlink() and not image_fname.exists():
        # If the symbolic link exists but the file does not, get the file
        logger.info(f"Getting VBM image for {subid} {sesid}")
        dl.get(path=image_fname, dataset=dataset_dir)
    elif not image_fname.is_symlink():
        raise_error(f'Expected symbolic link not found for: {image_fname}')
    elif image_fname.exists():
        logger.info(f"VBM image already exists: {image_fname}")

    # Load the VBM image
    vbm_img = image.load_img(image_fname)
    logger.info("VBM nifti loaded.")

    return vbm_img


def ensure_file_availability(file_path: Path, dataset_root: Path) -> bool:
    """Ensure that a file exists by using datalad to get it if needed.

    Args:
        file_path (Path): Full path to the target file (e.g., participants.tsv or dataset_description.json).
        dataset_root (Path): Root directory for datalad operations (should contain the file).

    Returns:
        bool: True if the file is available after the function, False otherwise.
        
    """
    # Case 1: File does not exist at all
    if not file_path.exists() and not file_path.is_symlink():
        # try to get site subdataset without data
        logger.info(f"Attempting to retrieve dataset (no data): {dataset_root}")
        try:
            subprocess.run(
                ['datalad', 'get', '-n', '.'],
                check=True,
                cwd=dataset_root,
                )
            logger.info(f"Successfully retrieved {dataset_root} (no data)")
        except subprocess.CalledProcessError as e:
            logger.warning(f"Failed 'datalad get -n' at {dataset_root}: {e}")

        # try to get the actual file
        logger.info(f"Attempting to retrieve file with data: {file_path}")
        try:
            subprocess.run(
                ['datalad', 'get', str(file_path)],
                check=True,
                cwd=dataset_root,
                )
            logger.info(f"Successfully retrieved {file_path} (including data)")
            return True
        except subprocess.CalledProcessError as e:
            logger.warning(f"Failed to retrieve {file_path} (with data): {e}")
            return False
    
    # Case 2: File is a symlink, but target not present
    elif not file_path.exists() and file_path.is_symlink():
        logger.info(f"File is a symlink, fetching data: {file_path}")
        try:
            subprocess.run(
                ['datalad', 'get', str(file_path)],
                check=True,
                cwd=dataset_root,
                )
            logger.info(f"Successfully retrieved symlinked file: {file_path}")
            return True
        except subprocess.CalledProcessError as e:
            logger.warning(
                "Failed datalad get to retrieve symlinked file "
                f"{file_path}. Error: {e}")
            return False

    # Case 3: File already exists
    elif file_path.exists():
        logger.info(f"File exists: {file_path}")
        return True

    return False


def get_site_info(dataset_dir: str) -> str:
    """Get site information from the dataset directory.
    
    Assumes that site directories are in the level above subject directories and
    that they do not start with "sub-". Only other directories that are 
    excluded are the utility directories "code" and "inputs".
    """
    # Check if the dataset directory exists
    if not os.path.exists(dataset_dir):
        raise ValueError(f"Dataset directory {dataset_dir} does not exist.")

    utility_dirs = {'code', 'inputs', 'outputs'}
    # Get top-level folders
    entries = os.listdir(dataset_dir)
    sites = [
        d for d in entries if os.path.isdir(os.path.join(dataset_dir, d)) \
            and d not in utility_dirs and not d.startswith('sub-') \
                and not d.startswith('.')]

    return sites


def get_subjects_sessions_from_dirs(root: Path):
    """Get the number of subjects and sessions from a directory structure.

    Assumes that the directory structure follows roughly BIDS format but
    dataset does not have full BIDS compliance (e.g. participants.json missing).

    Args:
        root (Path): Path to the root directory containing subject directories.

    Returns:
        tuple: A tuple containing:
            - num_subjects (int): Number of unique subjects.
            - num_sessions (int): Number of unique sessions.

    """
    subjects = set()
    sessions = set()

    for subdir in root.glob('sub-*'):
        if subdir.is_dir():
            subjects.add(subdir.name)
            for sesdir in subdir.glob('ses-*'):
                if sesdir.is_dir():
                    sessions.add(sesdir.name)

    return list(subjects), list(sessions)


def get_age(df):
    """Get age from participant information from a DataFrame.

    Args:
        df (pd.DataFrame): DataFrame containing participant information, 
            including column for age.

    Returns:
        df (pd.DataFrame): A dataframe containing the age per subject

    """
    cols = df.columns.tolist()

    for col in cols:
        if "age" in col.lower():
            age_col = col
            break

    # age info
    age_df = pd.DataFrame({age_col: pd.to_numeric(df[age_col], errors='coerce')})

    return age_df


def get_diagnosis(df):
    """Get diagnosis from participant information from a DataFrame.

    Args:
        df (pd.DataFrame): DataFrame containing participant information, 
            including column for diagnosis.

    Returns:
        df (pd.DataFrame): A dataframe containing the diagnosis per subject

    """
    cols = df.columns.tolist()

    for col in cols:
        if "diagnosis" in col.lower():
            diag_col = col
            break

    # diagnosis info
    diag_df = pd.DataFrame({diag_col: df[diag_col]})

    return diag_df


def define_composite_index(
        file_path: Path,
        sub_id_col: int,
        sessions: list[str],
        sites : list[str],
        subject_sessions: dict[str, list[str]],
        dataset_name: str,
        ) -> pd.DataFrame | None:
    """Attempt to load a TSV and define a valid subID-session-site key as index for the DataFrame."""
    df = load_participants_file(file_path)
    if df is None:
        return None

    # Get dataset-level info
    dataset_has_session = _dataset_info.get(dataset_name, {}).get('session', 'nan') != 'nan'

    # for now assume that demographic information refers to the baseline session and first site!
    # determin session to use
    if dataset_has_session:
        # Dataset defines sessions — pick from available sessions list
        if isinstance(sessions, list) and len(sessions) > 1:
            session = get_earliest_session(sessions)
            logger.warning(
                "Multiple sessions found, using the one with the lowest digit "
                f"as the first one: {session}")
        elif isinstance(sessions, list) and len(sessions) == 1:
            session = sessions[0]
            logger.info(f"Single session found: {session}")
        elif not isinstance(sessions, list) or len(sessions) == 0:
            logger.warning(
                "Dataset has sessions, but no sessions found for this file.")
            session = None
    else:
        # Dataset doesn't define sessions — leave out session in keys
        session = None
        logger.info(
            "Dataset has no session information; will omit session from keys.")
    
    # Determine site to use
    if isinstance(sites, list) and len(sites) > 1:
        site = sites[0]
        logger.warning(f"Multiple sites found, using the first one: {site}")
    elif isinstance(sites, list) and len(sites) == 1:
        site = sites[0]
        logger.info(f"Single site found: {site}")
    elif not isinstance(sites, list) or len(sites) == 0:
        site = None
        logger.warning("No site found for participants file.")

    logger.info(f"Session: {session}, Site: {site}")
    
    # Build subject key
    # print(sub_id_col)
    # print(type(sub_id_col))
    def key_builder(row):
        subject_id = str(row.iloc[sub_id_col])

        if "subject_dem_extension" in _dataset_info.get(dataset_name, {}):
            extension = _dataset_info.get(dataset_name, {})["subject_dem_extension"]
            subject_id = f"{extension}{subject_id}"

        if dataset_has_session:
            available_sessions = subject_sessions.get(subject_id, [])
            if session in available_sessions:
                return build_index(
                    row, sub_id_col, session, site, dataset_name=dataset_name)
            else:
                logger.warning(
                    f"{subject_id} has no data for session {session}; Omitting subject.")
                return None # omit subject if session not available
        else:
            # Dataset has no sessions — omit session from key
            return build_index(
                row, sub_id_col, None, site, dataset_name=dataset_name)

    df['subject_key'] = df.apply(key_builder, axis=1)

    # Drop rows where subject_key is None (no valid session)
    df = df[df['subject_key'].notna()]
    if not df.empty:
        logger.info(f"Example composite index: {df.iloc[0]['subject_key']}")
        # set as index if construction was successful
        df.set_index('subject_key', inplace=True)
    else:
        logger.warning("No valid participant entries after filtering.")

    return df


# ======================= helper functions ========================
    
def generate_key(dataset_name, subid):  # used for index of VBM data
    """Create subject(-session-site) key for each single subject filename."""
    info = _dataset_info[dataset_name]
    parts = [subid]
    if info['session'] != 'nan':
        parts.append(info['session'])
    if info['site'] != 'nan':
        parts.append(info['site'])
    return "_".join(parts)


# Construct composite index for demographics data
def build_index(row, sub_id_col, session, site, dataset_name=None):
    """Construct a composite index for demographics data."""
    sbj_id = str(row.iloc[sub_id_col])  # column with subject ID to be specified by user

    if "subject_dem_extension" in _dataset_info.get(dataset_name, {}):
            extension = _dataset_info.get(dataset_name, {})["subject_dem_extension"]
            sbj_id = f"{extension}{sbj_id}"
    
    sbj = [sbj_id]
    
    if session:
        sbj.append(str(session))
    if site:
        sbj.append(str(site))
    return "_".join(sbj)


def get_subject_session_mapping(data_path: Path) -> dict[str, list[str]]:
    """Return a mapping of subject_id → list of available sessions."""
    subject_sessions = defaultdict(list)

    for subject in os.listdir(data_path):
        if subject.startswith("sub-"):
            subj_path = data_path / subject
            if subj_path.is_dir():
                for session in os.listdir(subj_path):
                    if session.startswith("ses-"):
                        subject_sessions[subject].append(session)

    return subject_sessions


def build_output_name(dataset_name, kind, file_extension='feather'):
    """Construct output filename based on session/site presence."""
    info = _dataset_info[dataset_name]
    parts = [dataset_name]
    if info['session'] != 'nan':
        parts.append(info['session'])
    if info['site'] != 'nan':
        parts.append(info['site'])
    parts.append(kind)
    return "_".join(parts) + f".{file_extension}"


def detect_encoding(file_path: Path) -> str:
    """Detect encoding of a text file."""
    with open(file_path, 'rb') as f:
        raw_data = f.read(10000)
    result = chardet.detect(raw_data)
    return result['encoding']


def load_participants_file(file_path: Path) -> pd.DataFrame | None:
    """Load a participants.tsv file with proper encoding."""
    try:
        encoding = detect_encoding(file_path)
        df = pd.read_csv(file_path, sep="\t", encoding=encoding)
        logger.info(f"Loaded participants file: {file_path}")
        return df
    except Exception as e:
        logger.warning(f"Failed to read {file_path}. Error: {e}")
        return None
    

def get_earliest_session(sessions):
    """Get the earliest session from a list of session names."""
    return min(sessions, key=lambda x: int(re.search(r'\d+', x).group()))