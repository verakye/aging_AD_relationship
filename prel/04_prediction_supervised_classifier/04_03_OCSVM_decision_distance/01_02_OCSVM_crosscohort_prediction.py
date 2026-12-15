# %%
# imports

from pathlib import Path
import pandas as pd
import argparse
import pickle
import xarray as xr

from agingad.data_selection_utils import (
    load_zarr_metadata,
    select_voxels_supervised_classify,
    remap_voxel_name,
)
import time
import matplotlib.pyplot as plt
import seaborn as sns
from agingad.io_utils import VOXELSETS, load_feature_matrix
from agingad.dataset_utils import build_output_name
from agingad.logging_vn import configure_logging, logger

configure_logging()

# %%
# args

# parse arguments (mind dist not required for power but kept for consistency -> ignored)
parser = argparse.ArgumentParser(
    description="Cross cohort OCSVM prediction on selected voxels.")

parser.add_argument("--mode", required=True)
parser.add_argument("--perm_id", type=int)
parser.add_argument("--pred_dataset_name", required=True)
parser.add_argument("--outsel_dataset_name", required=True)
parser.add_argument("--outsel_split_criteria", required=True)
parser.add_argument("--outsel_voxels_mind_dist", required=True)

# for running as script with args
args = parser.parse_args()
logger.info(f"Running prediction for voxels selected by mode: {args.mode}")

# for debugging
# debug_args = [
#     "--mode", "power",  # "power" "age_outlier" "null_perm1000" "null_perm5000"
#     "--perm_id", "-1",
#     "--pred_dataset_name", "ADNI_JD",
#     # "--pred_split_criteria", "AD",
#     "--outsel_split_criteria", "50",
#     "--outsel_voxels_mind_dist", "14",
#     "--outsel_dataset_name", "SALD",
# ]
# args = parser.parse_args(debug_args)

if "null_perm" in args.mode:
    assert args.perm_id is not None and args.perm_id >= 0
else:
    assert args.perm_id in (-1, None)  # no permutation for other voxelsets

# parameter settings voxel metadata loading for prediction data
file_extension = "zarr"
kind = "locality"
da_name = "GM_Locality"
lazy = True # load data lazy or eager

# check diagnosis column name
if "ADNI" in args.pred_dataset_name:
    diagnosis_col = "diagnosis_sc"
elif args.pred_dataset_name == "AIBL":
    diagnosis_col = "diagnosis"
# %%
# directories

project_dir = Path(__file__).resolve().parents[3]
results_dir = project_dir / "results"
in_dir = results_dir / "01_preproc_derivatives"
estimator_base_dir = results_dir / "02_OCSVM" / args.outsel_dataset_name

# define output directories
pred_dir = (
    results_dir /
    "02_OCSVM" /
    "cross_cohort_prediction" /
    f"{args.outsel_dataset_name}_to_{args.pred_dataset_name}" /
    f"{args.mode}"
    )
pred_dir.mkdir(parents=True, exist_ok=True)
plot_dir = pred_dir.parent / "plots"
plot_dir.mkdir(parents=True, exist_ok=True)

plot_sub_dir = (
    plot_dir / f"split-{args.outsel_split_criteria}_mind-dist-"
    f"{args.outsel_voxels_mind_dist}"
    )
plot_sub_dir.mkdir(parents=True, exist_ok=True)

# %%
# define file names for predictions and distances

# make filenames depending on voxel selection mode
if args.mode == "age_outlier":
    pred_fname = (
        pred_dir / 
        f"Predictions_{args.mode}-voxels_mind-dist-{args.outsel_voxels_mind_dist}_split-"
        f"{args.outsel_split_criteria}.csv.gz"
    )
    dist_fname = (
        pred_dir / 
        f"Distances_{args.mode}-voxels_mind-dist-{args.outsel_voxels_mind_dist}_split-"
        f"{args.outsel_split_criteria}.csv.gz"
    )
elif args.mode == "power":
    pred_fname = (
        pred_dir / 
        f"Predictions_{args.mode}-voxels_split-{args.outsel_split_criteria}.csv.gz"
    )
    dist_fname = (
        pred_dir / 
        f"Distances_{args.mode}-voxels_split-{args.outsel_split_criteria}.csv.gz"
    )
elif "null_perm" in args.mode:
    pred_fname = (
        pred_dir / 
        f"Predictions_{args.mode}-perm-{args.perm_id:04d}_mind-dist-"
        f"{args.outsel_voxels_mind_dist}_split-"
        f"{args.outsel_split_criteria}.csv.gz"
    )
    dist_fname = (
        pred_dir / 
        f"Distances_{args.mode}-perm-{args.perm_id:04d}_mind-dist-"
        f"{args.outsel_voxels_mind_dist}_split-"
        f"{args.outsel_split_criteria}.csv.gz"
    )

# %%
# check if files already exist -> skip computation (neede mainly for different distances with power nodes)

if pred_fname.exists() and dist_fname.exists():
    logger.info(
        f"Prediction and distance files already exist for mode {args.mode}, "
        f"permutation {args.perm_id}, split {args.outsel_split_criteria}, and "
        f" age voxel distance {args.outsel_voxels_mind_dist}. "
        "Skipping computation.")
    exit()

# %%
# load voxel names of specified voxel set
# uses permutations as derived in 07_00_select_age_outlier_nodes_null.py which
# saves already locality averagde GM features per permutation, but here load
# only NAMES of voxels for consistency between feature sets

# age-outlier voxels / power voxels
if args.mode in ["age_outlier", "power"]:
    # select voxels
    selected_voxels, _ = select_voxels_supervised_classify(
        args, results_dir, print_dists=False,
    )
# null permutation voxels
elif "null_perm" in args.mode:
    spec = VOXELSETS[args.mode]
    # check correct split and mindist in path
    null_path = spec.resolve_path(
        perm_id=args.perm_id,
        pred_dataset_name=args.pred_dataset_name,
        outsel_split_criteria=args.outsel_split_criteria,
        outsel_voxels_mind_dist=args.outsel_voxels_mind_dist,
    )
    logger.info(f"Loading null voxelset from: {null_path}")
    assert f"split-{args.outsel_split_criteria}" in str(null_path), f"wrong split in {null_path}"
    assert f"mindist-{args.outsel_voxels_mind_dist}_" in str(null_path), f"wrong mindist in {null_path}"
    # select voxels
    selected_voxels = load_feature_matrix(
        spec,
        perm_id=args.perm_id,
        pred_dataset_name = args.pred_dataset_name,  # load from prediction dataset (not outsel ds) permutation specified voxels as I need predictions for those -> rename afterwards
        outsel_split_criteria=args.outsel_split_criteria,
        outsel_voxels_mind_dist=args.outsel_voxels_mind_dist,
        ).columns.to_list()
    # remap prediction ds voxel name to training cohort space to load respective trained OCSVM estimator
    selected_voxels = [remap_voxel_name(
        v, 
        args.outsel_dataset_name, 
    ) for v in selected_voxels]

logger.info("Loaded selected voxels' metadata.")

# %%
# load trained OCSVM from SALD dataset for "selected_voxels"

# define estimator directory
estimator_dir = (
    estimator_base_dir / 
    "All-voxels" / 
    f"split-{args.outsel_split_criteria}" /
    "single_voxel_results"
    )

# load metadata for all voxels of prediction cohort 
fname = build_output_name(
    args.pred_dataset_name, kind=kind, file_extension=file_extension
)
gm_meta, _, subjects_all = load_zarr_metadata(
        in_dir, fname, da_name, lazy=lazy,
    )
logger.info("Loaded GM locality metadata for prediction cohort.")

# load prediction cohort demographics (for matching with later sup. prediction subjects)
dem_df = pd.read_csv(
    in_dir / f"{args.pred_dataset_name}_participants_info.tsv", index_col=0, sep="\t")
logger.info("Loaded demographics data for prediction cohort.")

# remap voxel names to prediction cohort space (to load respective voxel data for prediction)
all_voxels_predcohort = [
    remap_voxel_name(voxel_traincohort, args.pred_dataset_name) 
    for voxel_traincohort in selected_voxels
    ]
# filter voxel meta data (lazy -> quick) (don't do .compute())
subset_lazy = gm_meta.sel(voxel=all_voxels_predcohort)

# load all voxel data in subject-batches to match chunking of .zarr file (subject: 1) (for prediction cohort e.g. ADNI to predict on)
logger.info(f"Start sequential loading for {len(selected_voxels)} voxel...")
start_io = time.time()
# load data subject-wise in batches of batch_size
batch_size = 100
n_subs = len(gm_meta.subject)
collected_data = []
for i in range(0, n_subs, batch_size):
    time_batch_start = time.time()
    end_idx = min(i + batch_size, n_subs)
    print(f"Loading subjects {i} to {end_idx}...")
    # Should be quick because reads chunks as they are lying
    block = subset_lazy.isel(subject=slice(i, end_idx)).compute()  # read 100 subjects for all 264 sequentially
    print(f"Batch {i} to {end_idx} took {time.time() - time_batch_start:.2f}s")
    collected_data.append(block)
    print(f"appending took {time.time() - time_batch_start:.2f}s")
# Connect blocks in RAM
data_subset = xr.concat(collected_data, dim="subject")
logger.info(f"Sequentially batch-wise loading took {time.time() - start_io:.2f}s")

# delete list with batch-blocks to free up RAM (copy exists in data_subset)
del collected_data

# define common subjects GM and demographics
common_subjects = sorted(set(data_subset.coords["subject"].values) & set(dem_df.index))
# common_subjects = gm.index.intersection(dem_df.index)
logger.info(f"Number of subjects for prediction: {len(common_subjects)}")

# prepare prediction
predictions = {}
distances = {}
subject_sets = []

# actual prediction loop (data should be in RAM now)
time_start_pred = time.time()
for vox_idx, voxel_traincohort in enumerate(selected_voxels):
    time_start_vox_pred = time.time()

    # select renamed voxel
    voxel_predcohort = all_voxels_predcohort[vox_idx]

    # load estimator from training cohort (SALD) (needs to be voxel-wise)
    logger.info(
        "Starting prediction on voxel "
        f"{vox_idx+1}/{len(selected_voxels)}: {voxel_traincohort}")
    estimator_fname = f"{voxel_traincohort}_final_estimator(retrain).pkl"
    with open(estimator_dir / estimator_fname, "rb") as f:
        final_estimator = pickle.load(f)

    # Get data for this voxel from RAM subset and create feature matrix (subjects x neighborhood(171))
    voxel_da = data_subset.sel(voxel=voxel_predcohort, subject=common_subjects)
    # convert to DataFrame
    X = pd.DataFrame(
        voxel_da.values, 
        index=voxel_da.coords["subject"].values, 
        columns=voxel_da.coords["neighbor_name"].values,
    )
    # remove empty neighbors (if any)
    X = X.loc[:, (X.columns != "") & (X.columns.notna())]
    # drop nans 
    X = X.dropna(axis=1, how='all')

    # rename prediction cohort (e.g. ADNI) feature names (not subejects)
    # required for consistency with trained cohort feature names so that estimator recognizes feature
    X_renamed = X.copy()
    X_renamed.columns = [
        c.replace(args.pred_dataset_name+"_", "SALD_") for c in X.columns
    ]

    # use train cohort (SALD) voxel estimator to predict on test cohort (e.g. ADNI)
    # predictions[str(voxel_predcohort)] = final_estimator.predict(X_renamed)
    # distances[str(voxel_predcohort)] = final_estimator.decision_function(X_renamed)
    pred = final_estimator.predict(X_renamed)
    dist = final_estimator.decision_function(X_renamed)

    # store as series with explicit subject index for later merging
    predictions[str(voxel_predcohort)] = pd.Series(
        pred, index=X_renamed.index, name=str(voxel_predcohort))
    distances[str(voxel_predcohort)] = pd.Series(
        dist, index=X_renamed.index, name=str(voxel_predcohort))

    # keep track of which subjects exist for this voxel
    subject_sets.append(set(X_renamed.index.tolist()))

    logger.info(
        f"Finished prediction on voxel {vox_idx+1}/"
        f"{len(selected_voxels)}: {voxel_traincohort}")
    # check voxel compute time for processing control
    compute_time_vox_pred = time.time() - time_start_vox_pred
    logger.info(
        f"Voxel {vox_idx+1}/{len(selected_voxels)} took "
        f"{compute_time_vox_pred:.2f}s.")

compute_time_pred = time.time() - time_start_pred
logger.info(
    f"Prediction on cohort {args.pred_dataset_name} for {len(selected_voxels)}"
    f" voxels took {compute_time_pred:.2f} seconds.")

# common subjects between voxels
common_subjects_allvox = sorted(set.intersection(*subject_sets))
logger.info(
    f"Number of common subjects between all voxels: "
    f"{len(common_subjects_allvox)}")

# build final prediction and distance dataframes
predictions_df = pd.DataFrame.from_dict(predictions).loc[common_subjects_allvox]
distances_df = pd.DataFrame.from_dict(distances).loc[common_subjects_allvox]

# %%
# save distances as feature matrix (subjects x voxel-wise distances)

predictions_df.to_csv(pred_fname, compression='gzip')
logger.info(f"Saved predictions to {pred_fname}")
distances_df.to_csv(dist_fname, compression='gzip')
logger.info(f"Saved distances to {dist_fname}")

# %%
# visualize distances from decision boundary (sanity check)

if "null_perm" not in args.mode:
    # 1) distribution of distances
    # checks: does OCSVM do anything non-degenerate?
    # should be: roughly continous, contain pos and neg values, have some spread
    plt.hist(distances_df.values.ravel(), bins=100, color='#fca311')
    plt.xlabel("OCSVM distance to decision boundary")
    plt.ylabel("Count")
    plt.title("Global distribution of distances (across voxels and subjects)")

    # save
    plt_fname = (
        plot_sub_dir / 
        f"Distance_distribution_{args.mode}-voxels_split-{args.outsel_split_criteria}.pdf"
    )
    plt.savefig(plt_fname)
    logger.info("Saved distance distribution visualization.")
    # close plot
    plt.close()

    # 2) per-subject summary of distances (average distance across voxels)
    # checks: subjects with large neg. mean -> "globally" abnormal; 
    # subjects with large variance -> spatially heterogenous deviations
    # collapse voxel info per subject
    subject_mean = distances_df.mean(axis=1)
    subject_std = distances_df.std(axis=1)
    # plot
    plt.scatter(subject_mean, subject_std, alpha=0.6, color='#606c38')
    plt.xlabel("Mean distance across voxels")
    plt.ylabel("Std across voxels")
    plt.title("Per-subject OCSVM distance summary")

    # save
    plt_fname = (
        plot_sub_dir / 
        f"Distance_subject_mean_std_{args.mode}-voxels_split-{args.outsel_split_criteria}.pdf"
    )
    plt.savefig(plt_fname)
    logger.info("Saved subject mean distance visualizations.")
    # close plot
    plt.close()

    # 3) per-voxel summary of distances (average distance across subjects)
    # checks: "dead" voxels (std ~0), dominant/informative voxels (high std)
    # collapse subject info per voxel
    voxel_mean = distances_df.mean(axis=0)
    voxel_std = distances_df.std(axis=0)
    # plot
    plt.scatter(voxel_mean, voxel_std, alpha=0.6, color='#283618')
    plt.xlabel("Mean distance across subjects")
    plt.ylabel("Std across subjects")
    plt.title("Per-voxel OCSVM behavior")

    # save
    plt_fname = (
        plot_sub_dir / 
        f"Distance_voxel_mean_std_{args.mode}-voxels_split-{args.outsel_split_criteria}.pdf"
    )
    plt.savefig(plt_fname)
    logger.info("Saved voxel mean distance visualizations.")
    # close plot
    plt.close()

    # prepare data for diagnosis comparison
    diagnoses_of_interest = ["CN", "MCI", "AD"]
    dem_df_diagn = dem_df[dem_df[diagnosis_col].isin(diagnoses_of_interest)].copy()
    # sort by diagnosis for better visualization
    dem_df_diagn[diagnosis_col] = pd.Categorical(
        dem_df_diagn[diagnosis_col],
        categories=diagnoses_of_interest,
        ordered=True
    )
    intersection = dem_df_diagn.index.intersection(distances_df.index)
    dem_df_pred = dem_df_diagn.loc[intersection].copy()

    # 4) compare CN vs AD cohorts 
    # get per subject mean by group
    plot_df = pd.DataFrame({
        "mean_distance": subject_mean,
        "diagnosis": dem_df_pred[diagnosis_col],
    })
    sns.boxplot(data=plot_df, x="diagnosis", y="mean_distance", color='#780000')
    plt.title("Mean OCSVM distance by diagnosis")

    # save
    plt_fname = (
        plot_sub_dir / 
        f"Distance_subject_mean_by_diagnosis_{args.mode}-voxels_split-{args.outsel_split_criteria}.pdf"
    )
    plt.savefig(plt_fname)
    logger.info("Saved subject mean distance by diagnosis visualization.")
    # close plot
    plt.close()

    # 4.1) compare CN vs AD cohorts # TODO add: all datapoints (subjects and voxels) as violinplot?
    fontsize = 20
    # get per subject mean by group (mean over voxels? Are datapoints subjects? - maybe better to show all datapoints as violinplot?)
    plot_df = pd.DataFrame({
        "mean_distance": subject_mean,
        "diagnosis": dem_df_pred[diagnosis_col],
    })
    sns.violinplot(data=plot_df, x="diagnosis", y="mean_distance", color='#780000')
    plt.axhline(0, color='grey', linestyle='--')
    plt.ylim(-.26, .12)
    # have less y ticks (only one decimal 0.1 etc) for better readability
    plt.yticks([-0.2, -0.1, 0, 0.1])
    plt.xticks(fontsize=fontsize)
    plt.yticks(fontsize=fontsize)
    plt.xlabel("Diagnosis", fontsize=fontsize)
    plt.ylabel("Mean OCSVM distance", fontsize=fontsize)
    plt.title("Mean OCSVM distance by diagnosis (average over voxels)", fontsize=12)
    plt.tight_layout()

    # save
    plt_fname = (
        plot_sub_dir / 
        f"Distance_subject_mean_by_diagnosis_violins_{args.mode}-voxels_split-{args.outsel_split_criteria}.pdf"
    )
    plt.savefig(plt_fname)
    logger.info("Saved subject mean distance by diagnosis violin visualization.")
    # close plot
    plt.close()

    # 5) binary predictions sanity check
    # check: how much of the brain looks abnormal? If AD does not show right shift
    # -> supervised classifier might struggle
    outlier_fraction = predictions_df.mean(axis=1)

    sns.boxplot(x=dem_df_pred[diagnosis_col], y=outlier_fraction, color="#14213d")
    plt.xticks(fontsize=fontsize)
    plt.yticks(fontsize=fontsize)
    plt.xlabel("Diagnosis", fontsize=fontsize)
    plt.ylabel("Average outlier prediction (over voxels)", fontsize=fontsize)
    plt.title("Outlier burden per subject", fontsize=12)
    # save
    plt_fname = (
        plot_sub_dir / 
        f"Outlier_burden_by_diagnosis_{args.mode}-voxels_split-{args.outsel_split_criteria}.pdf"
    )
    plt.savefig(plt_fname)
    logger.info("Saved outlier burden by diagnosis visualization.")
    # close plot
    plt.close()

    # 5.1) binary predictions sanity check - violin plot
    # check: how much of the brain looks abnormal? If AD does not show right shift
    # -> supervised classifier might struggle
    plot_burden_df = pd.DataFrame({
        "outlier_fraction": outlier_fraction,
        "diagnosis": dem_df_pred[diagnosis_col],
    })
    sns.violinplot(data=plot_burden_df, x="diagnosis", y="outlier_fraction", color='#14213d')
    plt.axhline(0, color='grey', linestyle='--')
    plt.ylim(-1.2, 1.2)
    plt.xticks(fontsize=fontsize)
    plt.yticks(fontsize=fontsize)
    plt.xlabel("Diagnosis", fontsize=fontsize)
    plt.ylabel("Average outlier prediction (over voxels)", fontsize=fontsize)
    plt.title("Outlier burden per subject", fontsize=12)
    plt.tight_layout()
    # save
    plt_fname = (
        plot_sub_dir / 
        f"Outlier_burden_by_diagnosis_violins_{args.mode}-voxels_split-{args.outsel_split_criteria}.pdf"
    )
    plt.savefig(plt_fname)
    logger.info("Saved outlier burden by diagnosis violin visualization.")
    # close plot
    plt.close()
