"""Helper functions for data loading, voxel and subject selection."""

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import xarray as xr
from nilearn import datasets
from scipy.spatial.distance import cdist

from agingad.dataset_utils import build_output_name


# ================================ DATA LOADING =============================
def load_zarr_metadata(in_dir, fname, da_name=None, lazy=True):
    """Open a Zarr file and return voxel and subject metadata.

    Parameters
    ----------
    in_dir : Path or str
        Directory containing the Zarr file.
    fname : str
        Filename of the Zarr dataset (folder).
    da_name : str
        Name of the DataArray inside the Zarr store. default is "GM_Locality".
    lazy : bool
        If True, open lazily with empty chunking; otherwise load eagerly.

    Returns
    -------
    gm_meta : xarray.DataArray
        DataArray containing metadata only (coords loaded, data lazy/eager).
    voxel_names_all : list of str
        List of voxel names.
    subjects_all : list of str
        List of subject identifiers.

    """
    if da_name is None:
        da_name = "GM_Locality"
    zarr_path = Path(in_dir) / fname
    consolidated = (zarr_path / ".zmetadata").exists()

    if lazy:
        gm_meta = xr.open_zarr(zarr_path, chunks={}, consolidated=consolidated)[da_name]
    else:
        gm_meta = xr.open_zarr(zarr_path, chunks=None, consolidated=consolidated)[da_name]

    voxel_names_all = list(map(str, gm_meta.coords["voxel"].values))
    subjects_all = list(map(str, gm_meta.coords["subject"].values))

    return gm_meta, voxel_names_all, subjects_all


# ================================ VOXEL SELECTION =============================
# extract coordinates from GM - array
def get_coordinates(column_names):
    """Parse voxel names like 'SALD_x0.0_y-78.0_z28.5' into an array of shape 
    (n_vox, 3) with columns x, y, z.
    """ # noqa: D205 D210
    coords = []
    for name in column_names:
        parts = name.split("_x")[-1]
        x, y, z = map(float, parts.replace("y", "").replace("z", "").split("_"))
        coords.append([x, y, z])
    return np.array(coords)


# Dataframe with voxel coordinates
def get_coordinates_df(voxel_names):
    """Parse voxel names like 'SALD_x0.0_y-78.0_z28.5' into a DataFrame
    with columns voxel, x, y, z.
    """  # noqa: D205
    rows = []
    for name in voxel_names:
        parts = name.split("_x")[-1]  # everything after _x
        x, y, z = map(float, parts.replace("y", "").replace("z", "").split("_"))
        rows.append({"voxel": name, "x": x, "y": y, "z": z})
    return pd.DataFrame(rows)


def get_all_voxel_names(results_dir, dataset_name):
    """Get all voxel names from a Zarr file in the results directory.

    Parameters
    ----------
    results_dir : Path or str
        Directory containing the Zarr file.
    dataset_name : str
        Name of the dataset (used to build the filename).

    Returns
    -------
    voxel_names_all : list of str
        List of all voxel names.

    """
    imaging_in_dir = Path(results_dir) / "01_preproc_derivatives"

    file_extension = "zarr"
    kind = "locality"
    da_name = "GM_Locality"
    lazy = True  # load data lazy or eager

    fname = build_output_name(
        dataset_name, kind=kind, file_extension=file_extension
    )
    gm_meta, voxel_names_all, subjects_all = load_zarr_metadata(
            imaging_in_dir, fname, da_name, lazy=lazy,
        )
    return voxel_names_all


def select_voxels(voxel_names_all, n_vox="10", print_dists=False):
    """Select voxels and define a descriptive suffix for the selection.
    
    Parameters
    ----------
    voxel_names_all : list of str
        List of all available voxel names.
    n_vox : int or str
        Number of voxels to select, or "all" for all voxels. 0 for power nodes.
    print_dists : bool
        If True, prints distances to Power atlas nodes when using Power 
        node selection.
    
    Returns
    -------
    selected_voxels : list of str
        Selected voxel names.
    vox_sel_suffix : str
        Descriptive suffix for the voxel selection.

    """
    voxel_names_all = list(map(str, voxel_names_all))  # ensure strings

    # Convert n_vox to integer if possible
    try:
        n_vox_int = int(n_vox)
        if n_vox_int > 0 and n_vox_int != len(voxel_names_all):
            use_random = True
            vox_sel_suffix = f"{n_vox_int}-random-voxels"
        elif n_vox_int == 0:
            use_random = False
            vox_sel_suffix = "PowerNode-voxels"
        else:  # n_vox_int == len(voxel_names_all)
            use_random = False
            vox_sel_suffix = "All-voxels"
    except ValueError:
        if str(n_vox).lower() == "all":
            n_vox_int = len(voxel_names_all)
            use_random = False
            vox_sel_suffix = "All-voxels"
        else:
            raise ValueError(f"Invalid n_vox value: {n_vox}") from None

    # --- Select voxels ---
    if use_random:
        print(f"Selecting {n_vox_int} random voxels...")
        selected_voxels = list(np.random.choice(voxel_names_all, n_vox_int, replace=False))
    elif vox_sel_suffix == "PowerNode-voxels":
        print("Selecting voxels closest to Power atlas coordinates...")
        power_coords_df = datasets.fetch_coords_power_2011().rois
        power_coords = power_coords_df[['x', 'y', 'z']].values
        voxel_coords = get_coordinates(voxel_names_all)
        dists = cdist(voxel_coords, power_coords)  # [n_vox, n_power]
        closest_voxel_indices = np.argmin(dists, axis=0)  # one per power node
        matched_voxels = voxel_coords[closest_voxel_indices]

        if print_dists:
            for i, (p, v) in enumerate(zip(power_coords, matched_voxels)):
                print(f"Power {i}: {p}, Closest Voxel: {v}, Dist: {np.linalg.norm(p - v):.2f}")

        selected_voxels = [voxel_names_all[i] for i in closest_voxel_indices]
    else:  # All voxels
        print("Selecting all voxels...")
        selected_voxels = voxel_names_all

    return [str(v) for v in selected_voxels], vox_sel_suffix


def select_voxels_supervised_classify(args, results_dir, print_dists=False):
    """Select voxels for supervised classification based on CLI args.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments (must contain mode and relevant params).
    results_dir : Path
        Path to the project results directory.
    print_dists : bool
        If True, prints distances (only relevant for Power mode).

    Returns
    -------
    selected_voxels : list of str
        Selected voxel names.
    vox_sel_suffix : str
        Descriptive suffix for the voxel selection.

    """
    if args.mode == "power":
        # get all voxel names
        voxel_names_all = get_all_voxel_names(
            results_dir, args.outsel_dataset_name)
        voxel_names_all = list(map(str, voxel_names_all))  # ensure strings

        # select power node voxels
        print("Selecting voxels closest to Power atlas coordinates...")
        power_coords_df = datasets.fetch_coords_power_2011().rois
        power_coords = power_coords_df[['x', 'y', 'z']].values
        voxel_coords = get_coordinates(voxel_names_all)

        dists = cdist(voxel_coords, power_coords)
        closest_voxel_indices = np.argmin(dists, axis=0)  # one per power node
        matched_voxels = voxel_coords[closest_voxel_indices]

        if print_dists:
            for i, (p, v) in enumerate(zip(power_coords, matched_voxels)):
                print(f"Power {i}: {p}, Closest Voxel: {v}, Dist: {np.linalg.norm(p - v):.2f}")

        selected_voxels = [voxel_names_all[i] for i in closest_voxel_indices]
        vox_sel_suffix = "PowerNode-voxels"

    elif args.mode == "age_outlier":
        outsel_in_dir = (
            results_dir / "02_OCSVM" / args.outsel_dataset_name / "All-voxels" /
            f"split-{args.outsel_split_criteria}" / "selected_age_outlier_voxels"
        )
        outsel_voxels_name = (
            f"age_outlier_selected_voxels_greedyMinDist{args.outsel_voxels_mind_dist}_"
            f"264ofAll-voxels_split-{args.outsel_split_criteria}.csv"
        )
        outsel_voxels_fname = outsel_in_dir / outsel_voxels_name

        df_voxels = pd.read_csv(outsel_voxels_fname, index_col=0)
        selected_voxels = df_voxels.index.tolist()
        vox_sel_suffix = "264-age-outliers"

    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    return [str(v) for v in selected_voxels], vox_sel_suffix


def greedy_min_distance_selection(
    stats_df, coords_df, n_select=264, effect_col="cramer_v", min_dist=8.0):
    """Pick highest effect size voxels while enforcing min distance.

    Take voxels in descending order of effect size, add to selection if
    they are at least min_dist away from all previously selected voxels.

    Parameters
    ----------
    stats_df : pd.DataFrame
        DataFrame with voxel-level stats (index must match coords_df).
    coords_df : pd.DataFrame
        DataFrame with voxel coordinates (columns: ['x','y','z'],
        index same as stats_df).
    n_select : int
        Number of voxels to select.
    effect_col : str
        Column in stats_df with the effect size (e.g., 'cramer_v').
    min_dist : float
        Minimum Euclidean distance (in mm) between selected voxels.

    Returns
    -------
    selected_voxels : list
        Index names of selected voxels.

    """
    # sort by effect size
    ranked = stats_df.sort_values(effect_col, ascending=False)
    
    selected = []
    selected_coords = []
    
    for voxel, _ in ranked.iterrows():
        if len(selected) >= n_select:
            break
        voxel_coord = coords_df.loc[voxel].values.reshape(1, -1)
        if not selected_coords:
            # always take the first (highest effect)
            selected.append(voxel)
            selected_coords.append(voxel_coord)
        else:
            dists = cdist(voxel_coord, np.vstack(selected_coords))
            if np.all(dists >= min_dist):
                selected.append(voxel)
                selected_coords.append(voxel_coord)
    
    return selected

# ================================ VOXEL PREPARATION =============================

def remap_voxel_name(
    voxel: str,
    dataset_name: str,
    voxel_names_all: Optional[Iterable[str]] = None) -> str:
    """Remap voxel name to a different dataset."""
    parts = voxel.split("_")
    if len(parts) < 4:
        raise ValueError(f"Voxel name {voxel} does not have expected format.")
    
    # replace dataset name part
    new_parts = [dataset_name] + parts[-3:]
    # parts[0] = dataset_name
    # rejoin
    new_voxel_name = "_".join(new_parts)

    if voxel_names_all is not None and new_voxel_name not in voxel_names_all:
        raise ValueError(f"Voxel {new_voxel_name} not found in dataset {dataset_name}.")    

    return new_voxel_name


import time
import pandas as pd
from agingad.io_utils import load_vox_xarray_to_df
from agingad.logging_vn import logger


def average_gm_locality(
    gm_meta,
    voxel_names,
    *,
    drop_empty=True,
):
    """Load GM locality data for each voxel and average across locality.

    Parameters
    ----------
    gm_meta : xarray.Dataset
        Zarr-backed GM locality metadata.
    voxel_names : list[str]
        Voxel names for which to average locality GM.
    drop_empty : bool
        Whether to drop empty locality entries.

    Returns
    -------
    pd.DataFrame
        DataFrame of shape (subjects x voxels).
        
    """
    gm_avg = {}

    # read GM
    start_all = time.time()

    for i, voxel in enumerate(voxel_names):
        logger.info(f"Averaging voxel {i+1}/{len(voxel_names)}: {voxel}")

        start_one = time.time()

        # load one voxel at a time
        gm = load_vox_xarray_to_df(
            gm_meta, voxel, drop_empty=drop_empty
        )
        gm.index.name = "subject_key"

        # average across locality
        gm_avg[voxel] = gm.mean(axis=1)  # shape: (subjects,)

        logger.info(
            f"Voxel {i+1}/{len(voxel_names)} took "
            f"{time.time() - start_one:.2f}s"
        )

    logger.info(
        f"Finished averaging {len(voxel_names)} voxels in "
        f"{time.time() - start_all:.2f}s"
    )

    return pd.DataFrame(gm_avg)  # shape: (subjects x voxels)


# ================================ SUBJECT SELECTION ===========================

def age_split_data(df_index, age_df, age_cutoff, age_column='age'):
    # Extract age series
    age_series = age_df[age_column]

    # Align age_series to df (important if subject order/index isn't guaranteed)
    age_series = age_series.loc[df_index]

    # Boolean masks
    train_idx = age_series.loc[age_series < age_cutoff].index.to_list()
    test_idx = age_series.loc[age_series >= age_cutoff].index.to_list()

    return train_idx, test_idx