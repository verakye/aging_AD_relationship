"""Extract acquisition-related metadata for ADNI subjects from ADNIMERGE.

Adds, per subject (subject_key = 'sub-ADNIXXXSYYYY_ses-M000'), the baseline
ADNIMERGE information on study phase (ORIGPROT, COLPROT), field strength
(FLDSTRENG) and site (SITE) to the curated participants file for later analyses
of influence of site/scanning related influences on OCSVMdist. Metadata are
extracted for all subjects; analysis scripts do sub-filtering of subjects 
(e.g. CN).
"""

# %%
# imports
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

import pandas as pd
from agingad.dataset_utils import (
    _dataset_info,
    ensure_file_availability,
    install_dataset,
)
from agingad.logging_vn import configure_logging, log_versions, logger

configure_logging()
log_versions()

# %%
# inputs

dataset_name = sys.argv[1] if len(sys.argv) > 1 else "ADNI_JD"
adnimerge_rel = Path("phenotype") / "ADNIMERGE_03Jul2024.csv"  # within original dataset
baseline_viscode = "bl"  # ADNIMERGE baseline visit (= ses-M000)

adnimerge_cols = [
    "PTID", "RID", "VISCODE", "EXAMDATE",
    "ORIGPROT",   # study phase of enrolment
    "COLPROT",    # study phase in which this visit was collected
    "SITE",
    "FLDSTRENG",  # field strength of the MRI of this visit
    "FSVERSION", "IMAGEUID",
    "DX_bl", "AGE", "PTGENDER",  # for consistency checks only
]

# directories
ria_store_url = _dataset_info[dataset_name]["ria_store_url"]
project_dir = Path(__file__).resolve().parents[2]
results_dir = project_dir / "results"
preproc_dir = results_dir / "01_preproc_derivatives"
curated_fname = preproc_dir / f"{dataset_name}_participants_info.tsv"
out_fname = preproc_dir / f"{dataset_name}_acquisition_info.tsv"


# %%
# helpers

def subject_key_to_ptid(subject_key):
    """'sub-ADNI011S0002_ses-M000' -> '011_S_0002' (ADNIMERGE PTID)."""
    sub = subject_key.split("_")[0].removeprefix("sub-ADNI")
    site, rid = sub.split("S", 1)
    return f"{site}_S_{rid}"


def field_strength_to_tesla(value):
    """'1.5 Tesla MRI' / '3 Tesla MRI' -> 1.5 / 3.0 (NaN if missing)."""
    if pd.isna(value):
        return float("nan")
    return float(str(value).split()[0])


# %%
# load ADNIMERGE from the input dataset (only this file is retrieved)

with tempfile.TemporaryDirectory() as tmpdir:
    tmp_path = Path(tmpdir)
    install_dataset(dataset_name=dataset_name, ria_store_url=ria_store_url, tmp_path=tmp_path)
    dataset_derivative_dir = tmp_path / f"{dataset_name}_cat12.8.1"
    original_dataset_dir = dataset_derivative_dir / "inputs" / dataset_name

    for sub_path in ["inputs", str(Path("inputs") / dataset_name)]:
        try:
            subprocess.run(["datalad", "get", "-n", sub_path], check=True,
                           cwd=dataset_derivative_dir)
        except subprocess.CalledProcessError as e:
            logger.warning(f"Failed to install subdataset '{sub_path}': {e}")

    adnimerge_fname = original_dataset_dir / adnimerge_rel
    ensure_file_availability(file_path=adnimerge_fname, dataset_root=original_dataset_dir)
    adnimerge = pd.read_csv(adnimerge_fname, low_memory=False, usecols=adnimerge_cols)
logger.info(f"Loaded ADNIMERGE: {adnimerge.shape}")

# %%
# baseline rows only (one per subject)

bl = adnimerge[adnimerge["VISCODE"] == baseline_viscode].copy()
n_dupl = bl["PTID"].duplicated().sum()
if n_dupl:
    logger.warning(f"{n_dupl} duplicated PTIDs at baseline - keeping first occurrence.")
    bl = bl.drop_duplicates("PTID")
bl["field_strength_T"] = bl["FLDSTRENG"].map(field_strength_to_tesla)
bl = bl.set_index("PTID")

# %%
# merge with curated participants file via PTID

curated = pd.read_csv(curated_fname, sep="\t", index_col=0)
curated["PTID"] = [subject_key_to_ptid(k) for k in curated.index]
acq = curated.join(bl, on="PTID", how="left")

# %%
# sanity checks

n_unmatched = acq["RID"].isna().sum()
logger.info(f"Subjects: {len(acq)}, not found in ADNIMERGE baseline: {n_unmatched}")
if n_unmatched:
    logger.warning(f"Unmatched examples: {acq.index[acq['RID'].isna()][:5].tolist()}")

# consistency with curated demographics (should agree closely)
if "age_bl" in acq:
    age_diff = (acq["age_bl"] - acq["AGE"]).abs()
    logger.info(f"Age difference curated vs ADNIMERGE: max={age_diff.max():.2f} years")
if "diagnosis_sc" in acq:
    logger.info(f"Diagnosis curated x DX_bl:\n{pd.crosstab(acq['diagnosis_sc'], acq['DX_bl'])}")
if "site" in acq:
    n_site_mismatch = (acq["site"].astype(float) != acq["SITE"].astype(float)).sum()
    logger.info(f"Site mismatches curated vs ADNIMERGE: {n_site_mismatch}")

# acquisition structure: how do phase and field strength relate?
logger.info(f"Missing field strength: {acq['field_strength_T'].isna().sum()}")
logger.info(
    "Phase (ORIGPROT) x field strength:\n"
    f"{pd.crosstab(acq['ORIGPROT'], acq['field_strength_T'], dropna=False, margins=True)}")
logger.info(
    "Enrolment phase (ORIGPROT) x baseline collection phase (COLPROT):\n"
    f"{pd.crosstab(acq['ORIGPROT'], acq['COLPROT'], margins=True)}")

# %%
# Check number of CN participants per phase

print(pd.crosstab(acq["ORIGPROT"], acq["diagnosis_sc"], margins=True))
print(pd.crosstab(acq["ORIGPROT"], acq["field_strength_T"].isna(), margins=True))

# %%
# Phases after ADNI 1 entirely scanned with 3T -> fill in missing values

# fill missing field strength from the ADNI protocols (ADNIGO/2/3: exclusively 3T)
protocol_fs = {"ADNIGO": 3.0, "ADNI2": 3.0, "ADNI3": 3.0}
from_protocol = acq["field_strength_T"].isna() & acq["ORIGPROT"].isin(protocol_fs)
acq["field_strength_source"] = np.where(acq["field_strength_T"].notna(), "ADNIMERGE", None)
acq.loc[from_protocol, "field_strength_T"] = acq.loc[from_protocol, "ORIGPROT"].map(protocol_fs)
acq.loc[from_protocol, "field_strength_source"] = "protocol"
logger.info(f"Field strength filled from protocol: {from_protocol.sum()}, "
            f"still missing: {acq['field_strength_T'].isna().sum()}")

# %%
# save

acq.to_csv(out_fname, sep="\t")
logger.info(f"Saved acquisition info to {out_fname}")
