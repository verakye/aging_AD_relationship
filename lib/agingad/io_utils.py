"""Utility functions for loading voxel data and model (CV) stats."""

import pickle
from pathlib import Path
from dataclasses import dataclass
import re
from typing import Literal

import pandas as pd

# ================================= .zarr / xarray =============================

def load_vox_xarray_to_df(da, voxel_name, drop_empty=True):
    """Extract neighborhood gray matter values for a given voxel.
     
    Get GM values of neighboring voxel from an xarray.DataArray and convert to 
    pandas DataFrame (n_subjects x n_neighbors) specific to a voxel.

    Parameters
    ----------
    da : xarray.DataArray
        GM 3D xarray (subject, voxel, neighbor) as produced by 
        `build_voxel_locality_xarray` with GM values and neighbor labels.
    
    voxel_name : str
        The name of the central voxel for which the neighborhood data is extracted.
    
    drop_empty : bool, optional (default=True)
        Whether to drop neighbor columns with empty names ("") or columns where all 
        values are NaN (i.e., padded neighbors with no data).

    Returns
    -------
    pd.DataFrame
        A DataFrame with rows corresponding to subjects and columns to neighboring voxel 
        names. Each cell contains the gray matter value of that neighbor voxel for a given subject.

    """
    voxel_da = da.sel(voxel=voxel_name)

    df = pd.DataFrame(
        voxel_da.values,  # actual loading of data
        index=voxel_da.coords["subject"].values,
        columns=voxel_da.coords["neighbor_name"].values
    )

    if drop_empty:
        # Drop columns with empty neighbor names or entirely NaN values
        df = df.loc[:, (df.columns != "") & (~df.isna().all())]

    return df

# =========================== Feature matrix specification and loadings ========

@dataclass(frozen=True)
class GMavgVoxelsetSpec:
    """Loading specifications for a voxelset of average GM data."""

    name: str                     # e.g. "power", "age_outlier", "null_perm"
    format: Literal["csv", "parquet"]                   # "csv" | "parquet"
    base_dir: Path
    filename_pattern: str         # {perm_id}
    needs_perm_id: bool = False
    needs_pred_dataset_name: bool = False
    needs_outsel_params: bool = False 

    def resolve_path(
            self,
            *,
            perm_id: int | None = None,
            pred_dataset_name: str | None = None,
            outsel_split_criteria: str | None = None,
            outsel_voxels_mind_dist: str | None = None,
            ) -> Path:

        # collect all potentially relevant parameters
        format_values = {
            "pred_dataset_name": pred_dataset_name,
            "outsel_split_criteria": outsel_split_criteria,
            "outsel_voxels_mind_dist": outsel_voxels_mind_dist,
            "perm_id": perm_id 
        }

        # check required parameters
        if self.needs_pred_dataset_name and pred_dataset_name is None:
            raise ValueError(f"{self.name} requires dataset")
        
        if self.needs_perm_id and perm_id is None:
            raise ValueError(
                f"{self.name} requires perm_id, got None.")
        if self.needs_perm_id and perm_id < 0:
            raise ValueError(
                f"{self.name} requires perm_id >=0, got {perm_id}.")

        if self.needs_outsel_params:
            if outsel_split_criteria is None or outsel_voxels_mind_dist is None:
                raise ValueError(f"{self.name} requires outsel parameters")

        # resolve path with provided parameters
        try:
            resolved_base = Path(str(self.base_dir).format(**format_values))
            resolved_file = self.filename_pattern.format(**format_values)
        except KeyError as e:
            raise KeyError(f"Missing format key {e} for voxelset '{self.name}'. "
                           f"Check your VOXELSETS definition.")

        return resolved_base / resolved_file


# define voxelset specifications
results_dir = (Path(__file__).resolve().parents[2] / "results")
VOXELSETS = {
    "power": GMavgVoxelsetSpec(
        name="power",
        format="csv",
        base_dir=(
            results_dir
            / "04_supervised_classification"
            / "04_02_averageGM_predictions"
            / "{pred_dataset_name}"
        ),
        filename_pattern="PowerNode-voxels_AD_avgGM.csv",
        needs_pred_dataset_name=True,
        needs_outsel_params=False,
    ),
    "age_outlier": GMavgVoxelsetSpec(
        name="age_outlier",
        format="csv",
        base_dir=(
            results_dir
            / "04_supervised_classification"
            / "04_02_averageGM_predictions"
            / "{pred_dataset_name}"
        ),
        filename_pattern=(
            "264-age-outliers_AD_split-{outsel_split_criteria}_mindist-"
            "{outsel_voxels_mind_dist}_avgGM.csv"),
        needs_pred_dataset_name=True,
        needs_outsel_params=True,
    ),
    "null_perm1000": GMavgVoxelsetSpec(
        name="null_perm",
        format="parquet",
        base_dir=(
            results_dir
            / "02_OCSVM"
            / "SALD"
            / "All-voxels"
            / "split-50"
            / "selected_age_outlier_voxels"
            / "null_distributions_nperm1000"
            / "{pred_dataset_name}"
            / "mindist-14_nselect-264"
        ),
        filename_pattern="null_perm_{perm_id:04d}.parquet",
        needs_perm_id=True,
        needs_pred_dataset_name=True,
        needs_outsel_params=False,
    ),
    "null_perm5000": GMavgVoxelsetSpec(
        name="null_perm",
        format="parquet",
        base_dir=(
            results_dir
            / "02_OCSVM"
            / "SALD"
            / "All-voxels"
            / "split-{outsel_split_criteria}"
            / "selected_age_outlier_voxels"
            / "null_distributions_nperm5000"
            / "{pred_dataset_name}"
            / "mindist-{outsel_voxels_mind_dist}_nselect-264"
        ),
        filename_pattern="null_perm_{perm_id:04d}.parquet",
        needs_perm_id=True,
        needs_pred_dataset_name=True,
        needs_outsel_params=True,
    ),
}

# define loader function for different voxelset specs
def load_feature_matrix(
    spec: GMavgVoxelsetSpec,
    *,
    perm_id: int | None = None,
    pred_dataset_name: str | None = None,
    outsel_split_criteria: str | None = None,
    outsel_voxels_mind_dist: str | None = None,
) -> pd.DataFrame:
    """Load feature matrix defined by GMavgVoxelsetSpec."""
    path = spec.resolve_path(
        perm_id=perm_id,
        pred_dataset_name=pred_dataset_name,
        outsel_split_criteria=outsel_split_criteria,
        outsel_voxels_mind_dist=outsel_voxels_mind_dist,
        )

    if spec.format == "csv":
        return pd.read_csv(path, index_col=0)

    elif spec.format == "parquet":
        return pd.read_parquet(path)
        
    else:
        raise ValueError(f"Unknown format {spec.format}")


# helper function to check if index renaming between datasets valid
def validate_dataset_index_consistency(df, dataset_name):
    # 1. Split dataset name in tokens (remove _, -, .)
    # example: "ADNI_JD" -> ['ADNI', 'JD']
    name_tokens = set(re.split(r'[_.\-]', dataset_name))
    
    # 2. Extract token from index (use first row)
    # example: "sub-ADNI005S" -> ['sub', 'ADNI005S']
    sample_index = df.index[0]
    index_tokens = re.split(r'[_.\-]', str(sample_index))
    
    # 3. Check if any token from the name is int he index
    # Search for partial matches (e.g. "ADNI" in "ADNI005S")
    has_match = any(
        any(token.lower() in idx_t.lower() for idx_t in index_tokens)
        for token in name_tokens if len(token) > 2 # ignore if fragment is too small, such as 'JD' or '3T'
    )

    if not has_match:
        raise ValueError(
            f"No match found: '{dataset_name}' not matching index '{sample_index}'"
        )
    
    print(
        f"Index name validation successful: '{dataset_name}' recognized in index.")


# ================================== CV - summary ==============================


def save_voxels_dict(voxels_dict, filepath, compress_csv=True):
    """Save voxel→DataFrame dictionary as a single MultiIndex file.

    Supports CSV (optionally gzipped) and Parquet.
    """
    big_df = dict_to_multiindex_df(voxels_dict)
    filepath = Path(filepath)
    
    if filepath.suffix.lower() == ".csv":
        if compress_csv:
            filepath = filepath.with_suffix(filepath.suffix + ".gz")
            big_df.to_csv(filepath, compression="gzip")
        else:
            big_df.to_csv(filepath)
    elif filepath.suffix.lower() == ".parquet":
        big_df.to_parquet(filepath, index=True)
    else:
        raise ValueError("Unsupported format. Use .csv or .parquet")


def load_voxels_dict(filepath):
    """Load MultiIndex DataFrame from file.
    
    Loads and converts back to voxel→DataFrame dictionary. Supports .csv, 
    .csv.gz, and .parquet.
    """
    filepath = Path(filepath)
    suffix = filepath.suffix.lower()
    
    if suffix == ".gz" and filepath.name.endswith(".csv.gz"):
        big_df = pd.read_csv(filepath, index_col=[0, 1], compression="gzip")
    elif suffix == ".csv":
        big_df = pd.read_csv(filepath, index_col=[0, 1])
    elif suffix == ".parquet":
        big_df = pd.read_parquet(filepath)
    else:
        raise ValueError("Unsupported format. Use .csv, .csv.gz, or .parquet")
    
    return multiindex_df_to_dict(big_df)


# --- Helper functions ---
def dict_to_multiindex_df(voxels_dict):
    """Convert a dictionary of voxel-wise DataFrames to a MultiIndex DataFrame.

    Parameters
    ----------
    voxels_dict : dict
        A dictionary where keys are voxel names and values are pandas DataFrames.

    Returns
    -------
    pd.DataFrame
        A MultiIndex DataFrame with 'voxel' and 'fold' as indices, containing
        the combined data from all voxel DataFrames.

    """
    dfs = []
    for voxel, df in voxels_dict.items():
        temp_df = df.copy()
        temp_df["voxel"] = voxel
        dfs.append(temp_df)
    big_df = pd.concat(dfs, ignore_index=False)
    if big_df.index.name == 'fold' or 'fold' in big_df.index.names:
        big_df = big_df.reset_index()
    big_df = big_df.set_index(["voxel", "fold"]).sort_index()
    return big_df


def multiindex_df_to_dict(big_df):
    """Convert a MultiIndex DataFrame to a dictionary of voxel-wise DataFrames.

    Parameters
    ----------
    big_df : pd.DataFrame
        A MultiIndex DataFrame with 'voxel' as one of the levels.

    Returns
    -------
    dict
        A dictionary where keys are voxel names and values are pandas DataFrames
        corresponding to each voxel.

    """
    voxels_dict = {}
    for voxel, df_voxel in big_df.groupby(level="voxel"):
        df_clean = df_voxel.reset_index(level="voxel", drop=True)
        voxels_dict[voxel] = df_clean
    return voxels_dict


# ================================= OOS predictions ============================


def oos_dicts_to_df(predictions, distances, cohort_label):
    """Combine out-of-sample predictions and distances into a single DataFrame.

    Parameters
    ----------
    predictions : dict
        A dictionary where keys are voxel names and values are prediction results.
    distances : dict
        A dictionary where keys are voxel names and values are distance metrics.
    cohort_label : str
        A label identifying the cohort for the predictions (e.g. old/young).

    Returns
    -------
    pd.DataFrame
        A DataFrame with columns for voxel, subject (number not key),
        prediction, distance, cohort_label, and a boolean indicating if the
        prediction is an outlier.

    """
    df_pred = pd.DataFrame(predictions).T
    df_dist = pd.DataFrame(distances).T
    df_pred.index.name = "voxel"
    df_dist.index.name = "voxel"

    df_pred = df_pred.stack().rename("prediction")
    df_dist = df_dist.stack().rename("distance")

    df_all = pd.concat([df_pred, df_dist], axis=1).reset_index(names=["voxel", "subject"])
    df_all["cohort_label"] = cohort_label
    df_all["is_outlier"] = df_all["prediction"] == -1
    return df_all


# =========================== single voxel merging and saving ==================

def merge_voxel_results(voxel_result_dir):
    """Merge predictions and CV summaries for all voxels from a given directory.
    
    Parameters
    ----------
    voxel_result_dir : str or Path
        Directory containing per-voxel outputs (predictions, CV summaries, estimators, etc.)
    
    Returns
    -------
    predictions_df : pd.DataFrame
        Combined predictions for all voxels.
    cv_summary_df : pd.DataFrame
        Combined CV summaries for all voxels.

    """
    voxel_result_dir = Path(voxel_result_dir)
    
    all_predictions = []
    all_cv_summaries = []
    
    # OOS prediction and CV summary files
    pred_files = list(voxel_result_dir.glob("*prediction_oos*.csv"))
    cv_sum_files = list(voxel_result_dir.glob("*cv_summary*.csv"))

    # Iterate over voxel files lists
    for pred_file in pred_files:
        # --- Merge predictions ---
        if pred_file:
            pred_df = pd.read_csv(pred_file)
            all_predictions.append(pred_df)
    
    for cv_sum_file in cv_sum_files:
        # --- Merge CV summaries ---
        if cv_sum_file:
            cv_df = pd.read_csv(cv_sum_file)
            all_cv_summaries.append(cv_df)
    
    # Concatenate
    predictions_df = pd.concat(all_predictions, ignore_index=True) if all_predictions else pd.DataFrame()
    cv_summary_df = pd.concat(all_cv_summaries, ignore_index=True) if all_cv_summaries else pd.DataFrame()
    
    return predictions_df, cv_summary_df


def merge_voxel_results_streaming(
        voxel_result_dir, out_fname_predictions, out_fname_cv_summaries,
        to_parquet=False,
        ):
    """Merge predictions and CV summaries of single voxel predictions.
     
    Load OOS predictions and CV summaries from voxel_result_dir with single
    voxel results and save them as merged .csv (and .parquet - optionally) files.
    
    Parameters
    ----------
    voxel_result_dir : str or Path
        Directory containing per-voxel results.
    out_fname_predictions : str or Path
        Output CSV path and filename for merged predictions.
    out_fname_cv_summaries : str or Path
        Output CSV path and filename for merged CV summaries.
    to_parquet : bool
        Whether to additionally save merged results as Parquet.

    """
    voxel_result_dir = Path(voxel_result_dir)
    out_fname_predictions = Path(out_fname_predictions)
    out_fname_cv_summaries = Path(out_fname_cv_summaries)

    pred_files = sorted(voxel_result_dir.glob("*prediction_oos*.csv"))
    cv_sum_files = sorted(voxel_result_dir.glob("*CV_summary*.csv"))

    # --- Merge predictions ---
    first_file = True
    for pred_file in pred_files:
        if pred_file.stat().st_size == 0:  # skip empty files
            continue
        df = pd.read_csv(pred_file)
        df.to_csv(out_fname_predictions, mode='a', header=first_file, index=False)
        first_file = False

    # --- Merge CV summaries ---
    first_file = True
    for cv_sum_file in cv_sum_files:
        if cv_sum_file.stat().st_size == 0:
            continue
        df = pd.read_csv(cv_sum_file)
        df.to_csv(out_fname_cv_summaries, mode='a', header=first_file, index=False)
        first_file = False

    # --- Optionally convert to Parquet for faster future reads ---
    if to_parquet:
        print("Converting merged CSVs to Parquet...")
        pred_df = pd.read_csv(out_fname_predictions)
        pred_df.to_parquet(Path(out_fname_predictions).with_suffix(".parquet"), index=False)
        cv_df = pd.read_csv(out_fname_cv_summaries)
        cv_df.to_parquet(Path(out_fname_cv_summaries).with_suffix(".parquet"), index=False)

    print(f"Merged predictions saved to: {out_fname_predictions}")
    print(f"Merged CV summaries saved to: {out_fname_cv_summaries}")


def load_estimator(results_dir, voxel):
    """Load a trained estimator for a specific voxel.

    Parameters
    ----------
    results_dir : Path or str
        Directory containing the results for all voxels.
    voxel : str
        Name of the voxel for which the estimator is to be loaded.

    Returns
    -------
    object
        The trained estimator object for the specified voxel.

    Raises
    ------
    FileNotFoundError
        If the estimator file for the specified voxel does not exist.
        
    """
    est_file = results_dir / voxel / f"{voxel}_final_estimator.pkl"
    if not est_file.exists():
        raise FileNotFoundError(f"No estimator file found for voxel '{voxel}'")
    with open(est_file, "rb") as f:
        return pickle.load(f)
