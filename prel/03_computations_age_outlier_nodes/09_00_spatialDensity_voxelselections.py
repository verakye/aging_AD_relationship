"""Spatial density of voxels per voxelset.

Comparison of Power nodes vs age-outlier voxelsets using nearest-neighbour
distances. Used to assess how densly each set covers the brain.
"""

# %%
# imports

from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from agingad.data_selection_utils import select_voxels_supervised_classify
from agingad.data_selection_utils import get_coordinates
from agingad.logging_vn import configure_logging, logger

configure_logging()

# %%
# directories

results_dir = (Path(__file__).resolve().parents[2] / "results")
out_dir = results_dir / "03_outselvox_OCSVM" / "Spatial_correlation_splits" / "SALD"
out_dir.mkdir(parents=True, exist_ok=True)


# %%
# 1) compute nearest-neighbour distances for each voxelset -> compare them

def get_voxels(mode, split="50", mindist="14"):
    """Voxel names of one voxelset (split/mindist ignored for Power nodes)."""
    args = Namespace(mode=mode, outsel_dataset_name="SALD", outsel_split_criteria=split,
                     outsel_voxels_mind_dist=mindist, pred_dataset_name="ADNI_JD")
    voxels, _ = select_voxels_supervised_classify(args, results_dir, print_dists=False)
    return list(voxels)


voxelsets = {"Power nodes": get_voxels("power")}
for split in ["50", "35"]:
    for mindist in ["14", "5"]:
        voxelsets[f"Age-outlier split-{split} | {mindist} mm"] = get_voxels("age_outlier", split, mindist)

rows = []
for name, voxels in voxelsets.items():
    logger.info(f"Computing nearest-neighbour distances for {name} ({len(voxels)} voxels)")
    coords = get_coordinates(voxels)
    # k=2: nearest neighbour other than the voxel itself
    nn = cKDTree(coords).query(coords, k=2)[0][:, 1]
    rows.append({
        "voxelset": name,
        "n_voxels": len(voxels),
        "nn_min_mm": nn.min(),
        "nn_p5_mm": np.percentile(nn, 5),
        "nn_median_mm": np.median(nn),
        "nn_mean_mm": nn.mean(),
        "nn_p95_mm": np.percentile(nn, 95),
        "nn_max_mm": nn.max(),
        "pct_nn_below_14mm": 100 * (nn < 14).mean(),
    })

density_df = pd.DataFrame(rows)
logger.info(f"Nearest-neighbour distances within voxelsets:\n{density_df.round(2)}")
density_df.to_csv(out_dir / "Nearest_neighbour_density_per_voxelset.csv", index=False)

# %%
# 2) comapre for each power node the distance to the nearest age-outlier hotspot
# (do hotspots lie at same/different locations as power nodes?)

power_coords = get_coordinates(voxelsets["Power nodes"])
cross_rows = []
for name, voxels in voxelsets.items():
    if name == "Power nodes":
        continue
    d = cKDTree(get_coordinates(voxels)).query(power_coords)[0]  # each Power node -> nearest hotspot
    cross_rows.append({
        "voxelset": name,
        "median_dist_power_to_nearest_hotspot_mm": np.median(d),
        "pct_power_nodes_with_hotspot_within_5mm": 100 * (d <= 5).mean(),
    })
cross_df = pd.DataFrame(cross_rows)
logger.info(f"Distance from Power nodes to nearest age-outlier hotspot:\n{cross_df.round(2)}")
cross_df.to_csv(out_dir / "Distance_from_Power_nodes_to_nearest_age_outlier_hotspot.csv", index=False)