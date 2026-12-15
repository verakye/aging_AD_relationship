"""Utility functions for preprocessing VBM (Voxel-Based Morphometry) data.

Includes functions to download and apply GM masks, create voxel labels, define 
neighboring voxels, aggregate VBM values from neighbors, and visualize 
voxel-wise GM volume (GMV) comparisons.

Functions:
--------
- `get_gm_mask`: Downloads and loads GM mask NIfTI image.
- `apply_mask_to_vbm`: Applies GM mask to VBM image and returns masked VBM data.
- `create_voxel_labels`: Creates voxel labels based on MNI coordinates.
- `define_neighbors`: Defines neighboring voxels using KDTree for a given radius.
- `aggregate_neighbors`: Aggregates VBM values from neighboring voxels.
- `visualize_voxelwise_gmv`: Visualizes the comparison of original and 
aggregated VBM data.
- `map_back_to_nifti`: Maps smoothed (aggregated) VBM data back to NIfTI format.
"""  # noqa: E501

# imports
from pathlib import Path

import joblib
import matplotlib.pyplot as plt

# workaround to import datalad when using with ipykernel
import nest_asyncio
import nibabel as nib
import numpy as np
import pandas as pd
import requests
import xarray as xr
from nilearn import image
from nilearn.input_data import NiftiMasker
from scipy.spatial import cKDTree

# from agingad.logging_vn import configure_logging, log_versions
from agingad.logging_vn import logger, raise_error

nest_asyncio.apply()
import datalad.api as dl  # noqa E402

# configure_logging()
# log_versions()


def get_gm_mask(mask_url, mask_name, mask_out_fname):
    """Download GM mask and save it to disk.

    Parameters
    ----------
    mask_url : str
        URL of the mask.
    mask_name : str
        Name of the mask.
    mask_out_fname : str
        Directory to save the mask at (e.g., temporary).

    Returns
    -------
    Nifti1Image
        Mask NIfTI image.

    """
    if not mask_out_fname.parent.exists():
        mask_out_fname.parent.mkdir(parents=True)

    if not mask_out_fname.exists():
        logger.info(f"Downloading GM mask from {mask_url + mask_name}")
        response = requests.get(mask_url + mask_name, stream=True)
        if response.status_code == 200:
            with open(mask_out_fname, "wb") as f:
                f.write(response.content)
            logger.info(f"GM mask downloaded to {mask_out_fname}")
        else:
            raise FileNotFoundError(
                f"Error downloading GM mask from {mask_url + mask_name}"
            )

    gm_mask_img = image.load_img(mask_out_fname)
    logger.info("GM mask loaded.")

    return gm_mask_img


def apply_mask_to_vbm(
    vbm_img,
    gm_mask_img,
    masker_path: Path,
    save_masker: bool = True,
):
    """Apply a GM mask to a VBM image using NiftiMasker.

    Resample the GM mask to the VBM image. Returns the masked VBM data and
    the binary, resampled GM mask. Saves the masker object for later 
    inverse-transformation or reuse.

    Parameters
    ----------
    vbm_img : Nifti1Image
        VBM image.
    gm_mask_img : Nifti1Image
        GM mask image.
    masker_path : Path
        Path to save/load the fitted masker object (use .joblib extension).
    save_masker : bool, optional
        If True, save the fitted masker object to disk. Default is True.

    Returns
    -------
    vbm_data_masked : 1D vector
        Masked VBM data (1 subject × voxels).
    gm_mask_binary : Binary Nifti1Image
        Binary GM mask image (resampled to VBM space if specified).

    """
    # resample mask to vbm
    gm_mask_resampled_img = image.resample_to_img(
        gm_mask_img,
        vbm_img,
        interpolation="nearest",
        force_resample=True,
        copy_header=True,
    )
    # make sure mask is in same space as vbm (confirm alignment before masking)
    assert np.allclose(gm_mask_resampled_img.affine, vbm_img.affine)
    assert gm_mask_resampled_img.shape == vbm_img.shape

    # make sure mask is binary
    gm_mask_resampled_binary = image.math_img(
        "img > 0", img=gm_mask_resampled_img
    )  # Convert nonzero values to 1

    # get or fit masker
    if masker_path.exists():
        masker = joblib.load(masker_path)
        logger.info(f"Masker loaded from {masker_path}.")
    else:
        # mask VBM image
        # make sure mask still is in same space as vbm
        # (reconfirm alignment before masking)
        assert np.allclose(gm_mask_resampled_binary.affine, vbm_img.affine)
        assert gm_mask_resampled_binary.shape == vbm_img.shape
        masker = NiftiMasker(
            mask_img=gm_mask_resampled_binary,
            resampling_target=None,  # avoids re-resampling - done explicitely before to guarantee "nearest" interpolation  # noqa: E501
            standardize=False,
        )
        masker.fit(vbm_img)

        # save fitted masker object
        if save_masker:
            joblib.dump(masker, masker_path)
        logger.info(f"Masker fitted and saved to {masker_path}.")

    # apply mask
    vbm_data_masked = masker.transform(vbm_img)

    # check if number of voxels is correct
    assert vbm_data_masked.shape[1] == np.sum(
        gm_mask_resampled_binary.get_fdata()
    )

    logger.info("VBM nifti was masked.")
    return vbm_data_masked, gm_mask_resampled_binary


def create_voxel_labels(
    vbm_img,
    gm_mask_resampled_binary,
    vbm_data_masked,
    dataset_name: str,
):
    """Create voxel labels.

    Get MNI coordinates from GM mask and VBM nifti affine to label masked VBM
    voxels (column names of voxel-wise DataFrame with MNI-labeled columns and
    subject/session-indexed rows).

    Parameters
    ----------
    vbm_img : Nifti1Image
        Original VBM image (used for affine and sanity check).
    gm_mask_resampled_binary : Nifti1Image
        Binary GM mask resampled to VBM space.
    vbm_data_masked : ndarray
        Masked VBM data as returned by NiftiMasker (1 × n_voxels).
    dataset_name : str
        Prefix for voxel coordinate labels.

    Returns
    -------
    tuple
        mni_coords : ndarray
            MNI coordinates of each voxel with shape (n_voxels, 3).
        vox_labels : list of str
            Voxel coordinate labels.

    """
    mask_data = gm_mask_resampled_binary.get_fdata()

    # Get voxel-space coordinates (x, y, z) of nonzero voxels in the mask
    voxel_indices = np.argwhere(mask_data)

    # Convert voxel indices to MNI space using affine of VBM image
    mni_coords = nib.affines.apply_affine(vbm_img.affine, voxel_indices)

    # Generate voxel labels
    vox_labels = [
        f"{dataset_name}_x{round(x, 2):.1f}_y{round(y, 2):.1f}_z{round(z, 2):.1f}"  # noqa: E501
        for x, y, z in mni_coords
    ]

    # sanity check if vbm_data_masked[0, :] aligns with mni_coords[0] (etc)
    # (perserved order for labeling)
    vbm_data_reference = vbm_img.get_fdata()[mask_data > 0]  # reference vector
    if not np.allclose(vbm_data_reference, vbm_data_masked[0]):
        raise ValueError(
            "Mismatch between reference VBM data and masked data. "
            "Voxel labels might be wrong. Check preprocessing."
        )

    return mni_coords, vox_labels


def define_neighbors(mni_coords, radius=5.0):
    """Define neighboring voxels using KDTree for a given radius.

    Parameters
    ----------
    mni_coords : np.ndarray
        MNI coordinates of each voxel with shape (n_voxels, 3).
    radius : int or float, optional
        Radius in mm for defining neighborhood (default is 5.0).

    Returns
    -------
    neighbors_list : list of list of int
        Indices of neighboring voxels per voxel.

    """
    # Build spatial tree
    spatial_tree = cKDTree(mni_coords)  # (full distance matrix too big)

    # Find neighbors within the given radius for each voxel
    neighbors_list = spatial_tree.query_ball_point(mni_coords, r=radius)

    return neighbors_list


def build_voxel_locality_xarray(vbm_data_masked: np.ndarray,
                       neighbors_list: list[list[int]],
                       subject_key: str,
                       vox_labels: list[str],
                       da_name: str) -> xr.DataArray:
    """Build an xarray.DataArray containing gray matter values from neighboring voxels.

    Parameters
    ----------
    vbm_data_masked : np.ndarray
        Array of shape (1, n_voxels) for a single subject containing GM values.
    neighbors_list : list of list of int
        Each sublist contains indices of neighboring voxels for each central voxel.
    subject_key : str
        Unique identifier for the subject. Will be used as a coordinate.
    vox_labels : list of str
        Names of the voxels corresponding to columns of vbm_data_masked.
    da_name : str
        Name for the xarray.DataArray (e.g., "GM_Locality"). Useful to handle
        multiple arrays e.g. within a dataset.

    Returns
    -------
    xr.DataArray
        A 3D xarray with dimensions (subject, voxel, neighbor), containing:
        - GM values of neighboring voxels
        - Neighbor voxel names as a coordinate ("neighbor_name")

    """
    n_subjects, n_voxels = vbm_data_masked.shape
    assert n_subjects == 1, "Function expects only one subject at a time."
    max_neighbors = max(len(n) for n in neighbors_list)

    # Initialize vox_locality with NaNs
    vox_locality = np.full((1, n_voxels, max_neighbors), np.nan, dtype=np.float32)
    neighbor_labels = []

    for vox_idx, neighbors in enumerate(neighbors_list):
        vox_locality[0, vox_idx, :len(neighbors)] = vbm_data_masked[0, neighbors]
        padded_names = [vox_labels[neigh] for neigh in neighbors]
        padded_names += [''] * (max_neighbors - len(neighbors))
        neighbor_labels.append(padded_names)

    da = xr.DataArray(
        vox_locality,
        dims=("subject", "voxel", "neighbor"),
        coords={
            "subject": [subject_key],
            "voxel": vox_labels,
            "neighbor": np.arange(max_neighbors),
            "neighbor_name": (("voxel", "neighbor"), neighbor_labels)
        },
        name=da_name,
    )

    return da


def test_define_neighbors(neighbors_list, mni_coords, radius=5.0):
    """Sanity check for defining neighboring voxels using KDTree in define_locality."""  # noqa: E501
    # Check that the center voxel is always part of its neighbor list
    assert all(i in neighbors_list[i] for i in range(len(neighbors_list)))

    # Check if the distances are correct for a random voxel
    voxel_i = np.random.randint(0, len(neighbors_list) + 1)
    neighbors = neighbors_list[voxel_i]
    center = mni_coords[voxel_i]
    distances = np.linalg.norm(mni_coords[neighbors] - center, axis=1)
    assert np.all(distances <= radius)

    # Brute-force distance computation for random voxel
    manual_neighbors = np.where(
        np.linalg.norm(mni_coords - center, axis=1) <= radius
    )[0]
    tree_neighbors = np.array(neighbors_list[voxel_i])
    assert np.array_equal(np.sort(tree_neighbors), np.sort(manual_neighbors))


def visualize_voxelwise_gmv(
    vbm_data_masked,
    vbm_data_sphere,
    n_voxels=100,
    n_max=371139,
    radius=5.0,
    agg_func_label="mean",
):
    """Visualize GMV per voxel.

    Visualize the GMV per voxel for n voxels as comparison of smoothness
    between original VBM data and sphere aggregated VBM data.
    """
    # Generate unique random voxel indices (no repeats)
    random_voxels = np.random.choice(n_max, size=n_voxels, replace=False)
    plt.plot(vbm_data_masked[0, random_voxels], label="Original")
    plt.plot(
        vbm_data_sphere[0, random_voxels], label=f"{radius}mm sphere locality"
    )
    plt.legend()
    plt.title(
        "GM per Voxel - Comparison of Original vs Smoothed VBM Data "
        f"({agg_func_label})"
    )
    plt.xlabel("Voxel Number")
    plt.ylabel("GM volume")
    plt.show()


def map_back_to_nifti(masker_path, vbm_data_sphere):
    """Map the smoothed (aggregated) data back to NIfTI."""
    # get previously used masker
    if masker_path.exists():
        masker = joblib.load(masker_path)
    else:
        raise_error(
            f"Masker object not found at {masker_path}."
            "Cannot inverse transform."
        )
    return masker.inverse_transform(vbm_data_sphere)
