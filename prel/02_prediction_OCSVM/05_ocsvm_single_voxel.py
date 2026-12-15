"""Perform voxel-wise one-class SVM analysis with nested cross-validation.

Load GM for a single voxel, train a nested CV, including hyperparameter 
selection, retraining on entire training data with median best performing outer
CV's HPs, and perform out-of-sample predictions on train and test cohort
for single voxel.

Specify input arguments via submit file: voxel name, dataset name,
cohort split column and criteria.
"""

# %%
# imports  # noqa: D100
import pickle
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.svm import OneClassSVM
from agingad.data_selection_utils import (
    age_split_data,
    load_zarr_metadata,
)
from agingad.dataset_utils import build_output_name
from agingad.io_utils import (
    load_vox_xarray_to_df,
    oos_dicts_to_df,
)
from agingad.logging_vn import configure_logging, logger
from agingad.ml_utils import get_preproc_steps, predict_oos_voxels
from agingad.ocsvm_utils import define_param_grid, voxelwise_outer_cv_ocsvm

configure_logging()

# %%
# Args
voxel = sys.argv[1]
dataset_name = sys.argv[2]
cohort_split_column = sys.argv[3]  # e.g., "Age" or "Disease"
cohort_split_criteria = sys.argv[4]  # e.g., "50" or "AD"
vox_sel_out_dir = Path(sys.argv[5])  # output directory for selected voxel-groups voxelwise results

# for debugging
# voxel = 'SALD_x-36.0_y-43.5_z-36.0'
# dataset_name = "SALD"
# cohort_split_column = "Age"  # or "Disease"
# cohort_split_criteria = "35"  # or "AD"

file_extension = "zarr"
kind = "locality"
da_name = "GM_Locality"

# %%
# directories

project_dir = Path(__file__).resolve().parents[2]
results_dir = project_dir / "results"
in_dir = results_dir / "01_preproc_derivatives"

# input file name
fname = build_output_name(
    dataset_name, kind=kind, file_extension=file_extension
)

# %%
# define OCSVM settings

# outer
n_splits_outer = 5
scoring_outer = ['outlier_ratio', 'distance', 'tightness', 'inlier_count']
random_state=42
# inner
n_splits_inner = 5  # for HPO
gridsearch = True  # whether to use hyperparameter optimization (HPO) or not
scoring_inner = "inlier_count"  # 'tightness' # scoring method for inner CV (HPO)

# define param_grid
kernel_options = ['linear', 'rbf']
nus = [0.01, 0.05, 0.1, 0.2, 0.25, 0.5]  # nu values for OCSVM
gammas = ['scale', 0.01, 0.1]
param_grid = define_param_grid(
    kernel_options=kernel_options, nus=nus, gammas=gammas)
# param_grid = None  # to use a default grid

# define preprocessing in pipeline
preproc_steps = ['standardscaler']  # preprocessing steps for the pipeline

# %%
# load

# read GM metadata
start_time_load = time.time()
# open Zarr metadata only (load later in for loop only for voxel)
if file_extension == "zarr":
    gm_meta, voxel_names_all, subjects_all = load_zarr_metadata(
        in_dir, fname, da_name, lazy=True,
    )
compute_time_load = time.time() - start_time_load
logger.info(f"Loading of GM metadata took {compute_time_load:.2f} seconds")

# read demographics (age or disease information)
dem_df = pd.read_csv(
    in_dir / f"{dataset_name}_participants_info.tsv", index_col=0, sep="\t")

# Filter dem_df by available GM subjects
dem_df = dem_df[dem_df.index.isin(subjects_all)]

# %%
# sub-select subjects

# define groups (young/old or healthy/disease)
if cohort_split_column.strip().lower() in {"age"}:
    age_cutoff = int(cohort_split_criteria)
    # make age-split for later validation
    X_train_indices, X_test_indices = age_split_data(
        subjects_all, dem_df, age_cutoff, age_column=cohort_split_column)
    # define cohort labels
    cohort_labels = ['old', 'young']  # IMPORTANT: KEEP test cohort first!!
else:
    # drop subject with diagnoses irrelevant to the cohort split
    if cohort_split_criteria.strip().lower() == "ad":  # Drop MCI
        dem_df = dem_df[dem_df[cohort_split_column] != "MCI"]
        logger.info("Dropped in demographics data MCI subjects.")
        cohort_split_label = "AD"
        # define cohort labels
        cohort_labels = [cohort_split_label, 'CN']  # IMPORTANT: KEEP test cohort first!!
    elif cohort_split_criteria.strip().lower() == "mci":  # Drop AD
        dem_df = dem_df[dem_df[cohort_split_column] != "AD"]
        logger.info("Dropped in demographics data AD subjects.")
        cohort_split_label = "MCI"
        # define cohort labels
        cohort_labels = [cohort_split_label, 'CN']  # IMPORTANT: KEEP test cohort first!!
    elif cohort_split_criteria.strip().lower() == "mci-ad":  # Drop CN
        dem_df = dem_df[dem_df[cohort_split_column] != "CN"]
        logger.info("Dropped in demographics data CN subjects.")
        cohort_split_label = "AD"
        # define cohort labels
        cohort_labels = [cohort_split_label, 'MCI']  # IMPORTANT: KEEP test cohort first!!
    
    # make diagnosis-split for later validation
    X_train_indices = dem_df[dem_df[cohort_split_column] != cohort_split_label].index.tolist()
    X_test_indices = dem_df[dem_df[cohort_split_column] == cohort_split_label].index.tolist()

# %%
# Load voxel data
gm = load_vox_xarray_to_df(gm_meta, voxel, drop_empty=True)
gm.index.name = "subject_key"
X_train_voxel = gm.loc[X_train_indices].copy()

# %%
# Train OCSVM with (nested) CV
logger.info(f"\n==== Processing voxel: {voxel} ====")
voxel_stats_df, estimators = voxelwise_outer_cv_ocsvm(
    X_voxel=X_train_voxel,
    voxel_name=voxel,
    n_splits_outer=n_splits_outer,
    n_splits_inner=n_splits_inner,
    random_state=random_state,
    grid_search=gridsearch,
    param_grid=param_grid,
    scoring_inner=scoring_inner,
    scoring_outer=scoring_outer,
    preproc_steps=preproc_steps,
)

# Save per-voxel results
with open(vox_sel_out_dir / f"{voxel}_CV_estimators.pkl", "wb") as f:
    pickle.dump(estimators, f)
logger.info(
    f"Saved voxel CV estimators to {vox_sel_out_dir / f'{voxel}_estimators.pkl'}")

voxel_stats_df.to_csv(vox_sel_out_dir / f"{voxel}_CV_summary.csv")
logger.info(f"Saved voxel CV summary to {vox_sel_out_dir / f'{voxel}_CV_summary.csv'}")

# %%
# select median-performing hyperparameters

selection_score = "inlier_count_train"  # 'tightness'  # or 'outlier_rto'  # use HPs of outer fold with the median lowest number of inliers in training set
df_filtered = voxel_stats_df.copy()
if 'gamma' in df_filtered.columns:
        df_filtered = df_filtered[~((df_filtered['kernel'] == 'rbf') & \
                                    (df_filtered['gamma'].isnull()))]
# Determine which hyperparameter columns are valid (non-NA in filtered data)
hp_cols = ['kernel', 'nu']
if 'gamma' in df_filtered.columns and df_filtered['gamma'].notna().any():
    hp_cols.append('gamma')

if df_filtered.empty:
    logger.warning("Warning: No valid hyperparameter settings for voxel "
          f"{voxel}. Skipping.")

 # Find row with score closest to median value of selection score
median_value = df_filtered[selection_score].median()
closest_idx = (df_filtered[selection_score] - median_value).abs().idxmin()
median_row = df_filtered.loc[closest_idx]
hp = {col: median_row[col] for col in hp_cols}

# %%
# retrain all all training subjects

# prepare HPs
svm_args = {
        'kernel': hp['kernel'],
        'nu': hp['nu']
    }
if hp['kernel'] == 'rbf' and 'gamma' in hp and hp['gamma'] is not None:
        svm_args['gamma'] = hp['gamma']
    
logger.info(
        f"== Retraining with median hyperparameters: Voxel: {voxel} ... ==")

# Define and fit the model
preprocessing = get_preproc_steps(preproc_steps)
final_estimator = Pipeline(
    steps=preprocessing + [('ocsvm', OneClassSVM(**svm_args))])
final_estimator.fit(X_train_voxel)  # X_train must be a DataFrame

# Save final estimators
logger.info("Saving retrained final voxel estimators...")
out_name = f"{voxel}_final_estimator(retrain).pkl"
with open(vox_sel_out_dir / out_name, "wb") as f:
    pickle.dump(final_estimator, f)
logger.info(
     f"Saved retrained final voxel estimator to {vox_sel_out_dir / out_name}.")

# %%
# OOS predictions (both cohorts)

logger.info("== Predicting OOS for voxel ... ==")

predictions_test, distances_test = predict_oos_voxels(
    {voxel: final_estimator}, gm_meta, X_test_indices,
    cohort_label=cohort_labels[0])  # cohort_labels[0] is the test cohort (e.g., 'old')
predictions_train, distances_train = predict_oos_voxels(
    {voxel: final_estimator}, gm_meta, X_train_indices,
    cohort_label=cohort_labels[1])

# Convert both cohorts' predictions and distances to DataFrames
pred_test_df = oos_dicts_to_df(
     predictions_test, distances_test, cohort_label=cohort_labels[0])
pred_train_df = oos_dicts_to_df(
     predictions_train, distances_train, cohort_label=cohort_labels[1])

# Combine into one DataFrame
df_oos_voxel_predictions = pd.concat([pred_test_df, pred_train_df], ignore_index=True)

# Save OOS predictions
df_oos_voxel_predictions.to_csv(
     vox_sel_out_dir / f"{voxel}_prediction_oos.csv", index=False)

logger.info(
    f"Saved OOS predictions to {vox_sel_out_dir / f'{voxel}_prediction_oos.csv'}.")