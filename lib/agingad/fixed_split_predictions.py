"""Shared settings and helpers for the fixed-split CN vs AD predictions in ADNI_JD.

Used by (prel/04_prediction_supervised_classifier/04_00_setup_fixed_split_predictions/):
    01_00_define_fixed_split.py
    02_00_generate_fixedsplit_job_tables.py
    03_00_CV_classify_AD.py
    04_00_OOS_classify_AD.py
and by the downstream analysis scripts (N_PERM_USE, output_dir).

CV and OOS build models with the build_pipeline function to ensure identical
confound regression in both stages.

Change N_PERM_USE (1000 or 5000) here to define the size of the null
permutations. The other scripts follow.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from agingad.ConfoundRemover import ConfoundRemover
from agingad.io_utils import VOXELSETS, load_feature_matrix, validate_dataset_index_consistency
from agingad.ml_utils import XGBBalanced

# =============================================================================
# settings
# =============================================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_DIR / "results"
PREPROC_DIR = RESULTS_DIR / "01_preproc_derivatives"
CLF_DIR = RESULTS_DIR / "04_supervised_classification"

PRED_DATASET = "ADNI_JD"
OUTSEL_DATASET = "SALD"
PRED_SPLIT = "AD" # CN vs AD
LABEL_COL = "diagnosis_sc"
AGE_COL = "age_bl"
SEX_COL = "sex"
GLOBGM_COL = "VGM_ml"
TIV_COL = "TIV_ml"

SPLIT_SEED = 42
SPLIT_TAG = "fixedsplit" # used in job table file names
SPLIT_FILE = PREPROC_DIR / f"{PRED_DATASET}_fixed_split_CN-AD_seed{SPLIT_SEED}.csv"

N_PERM_TOTAL = 5000 # existing null voxelsets (folder/mode name null_perm5000)
N_PERM_USE = 1000 # 1000 or 5000: how many nulls are classified / analysed
NULL_MODE = f"null_perm{N_PERM_TOTAL}"

FEATURE_DIRS = {
    "averageGM": "04_02_averageGM_predictions",
    "distances": "04_03_ocsvm_distances_predictions",
}
DIST_DIR = RESULTS_DIR / "02_OCSVM" / "cross_cohort_prediction" / f"{OUTSEL_DATASET}_to_{PRED_DATASET}"

OUTSEL_SPLITS = ["50", "35"]
MINDISTS = ["14", "5"]
VOXELSETS_OBS = ["power", "age_outlier"]
CONFOUNDERS = ["none", "age", "globgm", "age_globgm",
               "tiv", "globgm_tiv", "age_tiv", "full"]

# classification settings 
RANDOM_STATE = 42
N_SPLITS_OUTER = 5
N_SPLITS_INNER = 5
N_ITER_SEARCH = 150
SCORING_OUTER = ["balanced_accuracy", "f1", "roc_auc", "precision", "recall"]  # adapt depending on compute resources ["balanced_accuracy", "f1", "roc_auc", "precision", "recall"]

# results root for all fixed-split predictions (both feature types, all configurations)
FIXEDSPLIT_DIR = CLF_DIR / "04_00_cross_config_fixed_split_predictions" / PRED_DATASET
JOBS_DIR = FIXEDSPLIT_DIR / "jobs"


# =============================================================================
# paths
# =============================================================================

def output_dir(feature, stage, split, mindist, voxelset, confounder,
               scoring_inner="balanced_accuracy", tag=None):
    """Result folder, e.g.
    .../04_00_cross_config_fixed_split_predictions/ADNI_JD/averageGM/CV_predictions/split-AD/
        outsel-split-50/mindist-14/age_outlier/confound-age/inner-balanced_accuracy
    tag: optional suffix of the stage folder (e.g. "hpall" -> OOS_predictions_hpall).
    """
    assert feature in FEATURE_DIRS, feature
    assert stage in ("CV", "OOS"), stage
    stage_dir = f"{stage}_predictions" + (f"_{tag}" if tag else "")
    return (FIXEDSPLIT_DIR / feature / stage_dir
            / f"split-{PRED_SPLIT}" / f"outsel-split-{split}" / f"mindist-{mindist}"
            / voxelset / f"confound-{confounder}" / f"inner-{scoring_inner}")


def log_dir(stage, feature, split, mindist, voxelset, confounder):
    """HTCondor log folder next to the inner-<metric> result folders.
    
    Must match the log_dir line of the submit file.
    """
    return output_dir(feature, stage, split, mindist, voxelset, confounder).parent / "logs"


def perm_suffix(voxelset, perm_id):
    """'0001' for null voxelsets."""
    return f"{int(perm_id):04d}" if "null_perm" in voxelset else ""


def null_perm_ids():
    return list(range(N_PERM_USE))


# =============================================================================
# data loading
# =============================================================================

def confound_columns(confounder):
    """Confounder columns per scenario."""
    mapping = {
        "none": [],
        "age": [AGE_COL],
        "globgm": [GLOBGM_COL],
        "age_globgm": [AGE_COL, GLOBGM_COL],
        "tiv": [TIV_COL],
        "globgm_tiv": [GLOBGM_COL, TIV_COL],
        "age_tiv": [AGE_COL, TIV_COL],
        "full": [AGE_COL, GLOBGM_COL, TIV_COL],
    }
    return mapping[confounder]


def distances_file(voxelset, perm_id, split, mindist):
    d = DIST_DIR / voxelset
    if voxelset == "age_outlier":
        return d / f"Distances_{voxelset}-voxels_mind-dist-{mindist}_split-{split}.csv.gz"
    if voxelset == "power":
        return d / f"Distances_{voxelset}-voxels_split-{split}.csv.gz"
    if "null_perm" in voxelset:
        return (d / f"Distances_{voxelset}-perm-{int(perm_id):04d}_mind-dist-{mindist}"
                    f"_split-{split}.csv.gz")
    raise ValueError(voxelset)


def load_features(feature, voxelset, perm_id, split, mindist):
    """Subjects x voxels feature matrix for one voxelset."""
    if feature == "averageGM":
        X = load_feature_matrix(
            VOXELSETS[voxelset], perm_id=int(perm_id), pred_dataset_name=PRED_DATASET,
            outsel_split_criteria=split, outsel_voxels_mind_dist=mindist)
    elif feature == "distances":
        X = pd.read_csv(distances_file(voxelset, perm_id, split, mindist), index_col=0)
    else:
        raise ValueError(feature)

    if X.empty:
        raise ValueError("Feature matrix is empty.")
    validate_dataset_index_consistency(X, PRED_DATASET)
    if not X.columns.str.contains(PRED_DATASET).all():
        raise ValueError(f"Voxel names do not match dataset name {PRED_DATASET}.")
    if X.shape[1] != 264:
        raise ValueError(f"Expected 264 voxels, got {X.shape[1]}.")
    X.index = X.index.astype(str)
    return X


def load_X_y(feature, voxelset, perm_id, split, mindist, confounder):
    """Feature matrix (voxels + confounder columns at the end), labels, confound cols, n_voxels.

    Global confounds are joined (incl. the resulting row order) only if confounders
    are used; otherwise the row order of the feature file is kept.
    """
    X = load_features(feature, voxelset, perm_id, split, mindist)

    dem = pd.read_csv(PREPROC_DIR / f"{PRED_DATASET}_participants_info.tsv", index_col=0, sep="\t")
    dem.index = dem.index.astype(str)
    cols = confound_columns(confounder)
    if cols:
        glob = pd.read_csv(PREPROC_DIR / f"{PRED_DATASET}_global_confounds.csv", index_col=0)
        glob.index = glob.index.astype(str)
        dem = dem.join(glob, how="inner")
        missing_cols = [c for c in cols if c not in dem.columns]
        if missing_cols:
            raise ValueError(f"Confounder columns not found: {missing_cols}")
    dem = dem[dem[LABEL_COL].isin(["CN", "AD"])]

    common = X.index.intersection(dem.index)      # keep feature-file row order
    y = dem.loc[common, LABEL_COL].map({"CN": 0, "AD": 1}).astype("int64")
    X = X.loc[common]
    X_final = pd.concat([X, dem.loc[common, cols]], axis=1) if cols else X.copy()

    if X_final.isna().any().any():
        X_final = X_final.dropna()
        y = y.loc[X_final.index]
    return X_final, y, cols, X.shape[1]


# =============================================================================
# fixed split
# =============================================================================

def load_fixed_split():
    """(train_ids, test_ids) as lists of str, in fixed (sorted) order."""
    df = pd.read_csv(SPLIT_FILE, dtype={"subject": str})
    return (df.loc[df["set"] == "train", "subject"].tolist(),
            df.loc[df["set"] == "test", "subject"].tolist())


def apply_fixed_split(X_final, y):
    """Split with the fixed subject IDs; fail loudly if any subject is missing."""
    train_ids, test_ids = load_fixed_split()
    X_final = X_final.copy()
    X_final.index = X_final.index.astype(str)
    y = y.copy()
    y.index = y.index.astype(str)
    missing = set(train_ids + test_ids) - set(X_final.index)
    if missing:
        raise ValueError(f"{len(missing)} fixed-split subjects missing in feature matrix "
                         f"(e.g. {sorted(missing)[:5]}).")
    return (X_final.loc[train_ids], X_final.loc[test_ids],
            y.loc[train_ids], y.loc[test_ids])


# =============================================================================
# model
# =============================================================================

def build_pipeline(n_confounds, memory=None):
    """Scaler -> (confound removal -> scaler) -> classifier. Used by CV and OOS.
    
    memory: optional cache folder for fitted transformers (Pipeline(memory=...)).
    None (default) = no caching.
    """
    steps = [("scaler", StandardScaler())]
    if n_confounds > 0:
        steps.append(("deconfounder", ConfoundRemover(n_confounds=n_confounds, drop_confounds=True)))
        steps.append(("post_deconf_scaler", StandardScaler()))
    steps.append(("clf", SVC()))  # placeholder, replaced by search / OOS
    return Pipeline(steps=steps, memory=memory)


def make_classifier(name):
    """Fresh classifier instance by name (as stored in best_params_outer*.json)."""
    if name == "SVC":
        return SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE)
    if name == "XGBBalanced":
        return XGBBalanced(objective="binary:logistic", eval_metric="auc", random_state=RANDOM_STATE)
    if name == "LogisticRegression":
        return LogisticRegression(penalty="elasticnet", solver="saga",
                                  class_weight="balanced", max_iter=5000)
    raise ValueError(f"Unknown classifier {name}")


def param_grid():
    """Hyperparameter search space (identical for both feature types)."""
    return [
        {
            "clf": [make_classifier("SVC")],
            "clf__kernel": ["linear", "rbf"],
            "clf__C": [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100],
            "clf__gamma": ["scale", "auto", 1e-4, 1e-3, 1e-2, 1e-1, 1],
        },
        {
            "clf": [make_classifier("XGBBalanced")],
            "clf__max_depth": [1, 2, 3],
            "clf__learning_rate": [0.005, 0.01, 0.02],
            "clf__n_estimators": [30, 50, 80],
            "clf__subsample": [0.6, 0.7],
            "clf__colsample_bytree": [0.4, 0.6],
            "clf__min_child_weight": [10, 20, 40],
            "clf__reg_lambda": [2.0, 5.0, 10.0],
            "clf__reg_alpha": [0.5, 1.0, 2.0],
        },
        {
            "clf": [make_classifier("LogisticRegression")],
            "clf__C": np.logspace(-5, 1, 10),
            "clf__l1_ratio": [0.1, 0.5, 0.9],
        },
    ]


def check_fitted_pipeline(pipeline, X_sample, n_confounds, n_voxels):
    """Are the confounders properly removed to not be used as features.

    X_sample: a few rows of the input matrix (voxels + confounders) to check.
    """
    names = [n for n, _ in pipeline.steps]
    if n_confounds > 0 and "deconfounder" not in names:
        raise RuntimeError("Confounders present but no deconfounder in pipeline.")
    n_in_clf = Pipeline(pipeline.steps[:-1]).transform(X_sample).shape[1]
    if n_in_clf != n_voxels:
        raise RuntimeError(f"Classifier sees {n_in_clf} features, expected {n_voxels} voxels.")
