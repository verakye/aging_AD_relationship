"""Plotting utilities for aging_AD_relationship."""

from matplotlib import cm, pyplot as plt
from nilearn import datasets, plotting

import numpy as np
from agingad.data_selection_utils import get_coordinates

# =============================== Test and helper functions ====================


def plot_power_vs_selected(selected_voxels, title=None):
    """Plot Power nodes and closest GM voxels.
    
    Control function to check correct selection of GM voxels. Plots Power
    atlas coordinates and the closest selected GM voxel coordinates
    on the same glass brain.

    Parameters
    ----------
    selected_voxels : list or array-like
        List of selected voxel identifiers.
    get_coordinates_func : callable
        Function to convert voxel identifiers into MNI coordinates (Nx3 array).
    title : str, optional
        Title for the plot.

    """
    # Fetch Power atlas coordinates
    power_coords = datasets.fetch_coords_power_2011().rois
    power_xyz = power_coords[['x', 'y', 'z']].values

    # Get coordinates from subselected GM voxels
    closest2power_coords = get_coordinates(selected_voxels)

    # Create plot
    display = plotting.plot_glass_brain(
        None, display_mode='lyrz', colorbar=False,
        title=title or 'Power Nodes (red) & Closest GM Voxels (green)'
    )
    display.add_markers(power_xyz, marker_color='red', marker_size=30)
    display.add_markers(
        closest2power_coords, marker_color='green', marker_size=30)

    return display


def make_colors_glassbrain(values, cmap, symmetric=False, vmin=None, vmax=None):
    """Return colors and a ScalarMappable for given values.

    Parameters
    ----------
    values : array-like
        Values to be mapped to colors.
    cmap : matplotlib colormap
        Colormap to use.
    symmetric : bool, default=False
        If True, set symmetric color limits around zero.
    vmin, vmax : float, optional
        Fixed color range. If None, computed from `values`.

    Returns
    -------
    colors : list
        RGBA colors for each value.
    sm : ScalarMappable
        ScalarMappable with consistent normalization.
        
    """
    if symmetric:
        vmax_val = vmax if vmax is not None else np.nanmax(np.abs(values))
        vmin_val = vmin if vmin is not None else -vmax_val
    else:
        vmin_val = vmin if vmin is not None else np.nanmin(values)
        vmax_val = vmax if vmax is not None else np.nanmax(values)

    norm = plt.Normalize(vmin=vmin_val, vmax=vmax_val)
    colors = [cmap(norm(v)) for v in values]

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    return colors, sm

