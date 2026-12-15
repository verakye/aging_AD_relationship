# %%
# imports

import time
import sys
import tempfile
import pandas as pd
from pathlib import Path
import xml.etree.ElementTree as ET
import datalad.api as dl
from agingad.dataset_utils import _dataset_info, generate_key, install_dataset
from agingad.logging_vn import configure_logging, logger

configure_logging()

# %%
# inputs

dataset_name = sys.argv[1]  # e.g. "ADNI_JD"
ses_id = sys.argv[2] if len(sys.argv) > 2 else "ses-M000"  # optional session ID filter, e.g. "ses-M000"

# directories
project_dir = Path(__file__).resolve().parents[2]
derivatives_dir = project_dir / "results" / "01_preproc_derivatives"
output_fname = derivatives_dir / f"{dataset_name}_global_confounds.csv"

# parameters
ria_store_url = _dataset_info[dataset_name]["ria_store_url"]

# %%
# helper functions

def get_values_from_xml(xml_path):
    """Extract VGM, TIV and IQR from CAT12 XML."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        cgw_text = root.find(".//vol_abs_CGW").text
        cgw_values = [float(x) for x in cgw_text.strip('[] ').split()]
        global_gm = cgw_values[1]  # VGM is second value in vol_abs_CGW array (others are vol. CSF and vol. WM)
        # search in section "subjectmeasures" for "vol_TIV" to get the correct entry
        subject_measures = root.find("subjectmeasures")
        if subject_measures is not None:
            tiv_element = subject_measures.find("vol_TIV")
            if tiv_element is not None:
                tiv = float(tiv_element.text)
        iqr = float(root.find(".//IQR").text) if root.find(".//IQR") is not None else None
        return global_gm, tiv, iqr
    except Exception as e:
        logger.error(f"Error when parsing {xml_path}: {e}")
        return None, None, None

# %%
# main execution

timer_start = time.time()
with tempfile.TemporaryDirectory() as tmpdir:
    tmp_path = Path(tmpdir)
    
    # install dataset (meta data/git structure only)
    tmp_dataset_dir = install_dataset(
        dataset_name=dataset_name,
        ria_store_url=ria_store_url,
        tmp_path=tmp_path,
    )
    
    # Search for relevant xml files
    logger.info(f"Search for xml reports in {dataset_name}...")
    xml_pattern = f"**/report/cat_*_{ses_id}_T1w.xml"
    xml_paths = list(tmp_dataset_dir.glob(xml_pattern))

    # get the xml files
    if not xml_paths:
        logger.warning(
            f"No XML files found with pattern {xml_pattern} in "
            f"{tmp_dataset_dir}. Check dataset structure and pattern.")
    else:
        timer_get = time.time()        
        logger.info(f"Get {len(xml_paths)} XML files...")
        dl.get(path=xml_paths, dataset=tmp_dataset_dir)    
        logger.info(
            f"dl.get done (Took {time.time() - timer_get:.2f} seconds). Start "
            "content extraction...")

    global_variables = []
    for xml_path in xml_paths:
        # Get subject-ID from filename, assuming pattern: cat_sub-ADNI129S7042_ses-M000_T1w.xml   
        subid = xml_path.parents[2].name 
        subject_key = generate_key(dataset_name, subid)
        
        vgm, tiv, iqr = get_values_from_xml(xml_path)
        
        if vgm is not None:
            global_variables.append({
                "subject_key": subject_key,
                "VGM_ml": vgm,
                "TIV_ml": tiv,
                "IQR_quality": iqr
            })
    logger.info(
        f"Extracted global brain variables for {len(global_variables)} subjects "
        f"in {dataset_name} in {time.time() - timer_start:.2f} seconds.")

    # make dataframe and save
    df_confounds = pd.DataFrame(global_variables)
    df_confounds.to_csv(output_fname, index=False)
    logger.info(
        f"Saved global brain variable data of {len(df_confounds)} subjects to "
        f"{output_fname} geschrieben.")
