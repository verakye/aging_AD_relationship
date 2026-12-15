"""Out-of-sample prediction, CN vs AD, fixed split, both feature types.

Retrains on the fixed 80% training set with the hyperparameters of the median-performing
outer CV fold and predicts the fixed 20% test set.

Build the model with build_pipeline() (same as in CV: 
scaler -> confound removal -> scaler -> classifier), and
check_fitted_pipeline() verify that the classifier only sees the voxel features.

Results go to 04_00_cross_config_fixed_split_predictions/ADNI_JD/<feature>/OOS_predictions/...
(oos_predictions[XXXX].csv, oos_scores[XXXX].csv, ...).

--tag: suffix of the OOS output folder (OOS_predictions_<tag>), default "hpall" (hyperparameters from all five metrics)
"""
# %%
import json
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

from agingad.fixed_split_predictions import (
    CONFOUNDERS, FEATURE_DIRS, N_SPLITS_OUTER, SPLIT_FILE, apply_fixed_split,
    build_pipeline, check_fitted_pipeline, load_X_y, make_classifier, output_dir, perm_suffix)
from agingad.logging_vn import configure_logging, logger

configure_logging()

# %%
# args (same as CV script; --cv_n_repeats accepted for a common submit file, not used)

parser = ArgumentParser()
parser.add_argument("--feature", choices=list(FEATURE_DIRS), required=True)
parser.add_argument("--voxelset", required=True)
parser.add_argument("--perm_id", type=int, default=-1)
parser.add_argument("--outsel_split_criteria", required=True)
parser.add_argument("--outsel_voxels_mind_dist", required=True)
parser.add_argument("--confounder", choices=CONFOUNDERS, default="none")
parser.add_argument("--scoring_inner", choices=["f1", "roc_auc", "balanced_accuracy"],
                    default="balanced_accuracy")
parser.add_argument("--cv_n_repeats", type=int, default=5)  # not used
parser.add_argument("--tag", default="hpall")
args = parser.parse_args()
logger.info(f"Arguments: {args}")

if "null_perm" in args.voxelset:
    assert args.perm_id >= 0
else:
    assert args.perm_id == -1
is_null = "null_perm" in args.voxelset

# %%
# paths and early exit

loc = (args.outsel_split_criteria, args.outsel_voxels_mind_dist, args.voxelset,
       args.confounder, args.scoring_inner)
oos_tag = args.tag or None
cv_dir = output_dir(args.feature, "CV", *loc)
oos_dir = output_dir(args.feature, "OOS", *loc, tag=oos_tag)
SEL_METRICS = ["balanced_accuracy", "f1", "roc_auc", "precision", "recall"]
cv_scores_name = "outer_cv_scores"
oos_dir.mkdir(parents=True, exist_ok=True)
sfx = perm_suffix(args.voxelset, args.perm_id)

pred_file = oos_dir / f"oos_predictions{sfx}.csv"
scores_file = oos_dir / f"oos_scores{sfx}.csv"
meta_file = oos_dir / f"metadata{sfx}.json"
estimator_file = oos_dir / "oos_estimator.joblib"

# early exit if results already exist (to avoid overwriting/waste of compute ressources)
if pred_file.exists() and scores_file.exists():
    logger.info(f"OOS results already exist in {oos_dir}. Skipping.")
    raise SystemExit(0)

# CV not finished yet -> exit code 3 -> HTCondor holds the job and retries later
if not ((cv_dir / f"{cv_scores_name}{sfx}.json").exists()
        and (cv_dir / f"best_params_outer{sfx}.json").exists()):
    logger.warning(f"CV results not yet available in {cv_dir}; exiting with code 3 (retry later).")
    raise SystemExit(3)
# %%
# data (identical loading and split as in CV)

X_final, y, confound_cols, n_voxels = load_X_y(
    args.feature, args.voxelset, args.perm_id,
    args.outsel_split_criteria, args.outsel_voxels_mind_dist, args.confounder)
X_train, X_test, y_train, y_test = apply_fixed_split(X_final, y)
logger.info(f"train {X_train.shape}, test {X_test.shape}, confounders {confound_cols}")

# %%
# hyperparameters of the median-performing outer fold (across SEL_METRICS; identical rule as in
# the original pipeline: per metric rank the folds, take the fold with the smallest summed
# distance to the median ranks; with one metric = fold closest to the median outer BA)

outer_scores = json.loads((cv_dir / f"{cv_scores_name}{sfx}.json").read_text())
best_params = json.loads((cv_dir / f"best_params_outer{sfx}.json").read_text())

rank_df = pd.DataFrame({m: pd.Series(outer_scores[m]["test"]).rank(ascending=False)
                        for m in SEL_METRICS})
dist_from_median = (rank_df - rank_df.median()).abs().sum(axis=1)
sel_idx = int(dist_from_median.idxmin())
rep, fold = divmod(sel_idx, N_SPLITS_OUTER)
sel_params = best_params[f"rep_{rep}_fold_{fold}"]
logger.info(f"Selected outer fold rep {rep} fold {fold}: {sel_params}")


# %%
# build the same pipeline as in CV, set classifier and its hyperparameters

pipeline = build_pipeline(len(confound_cols))
pipeline.set_params(clf=make_classifier(sel_params["clf"]))
pipeline.set_params(**{k: v for k, v in sel_params.items() if k != "clf"})

t0 = time.time()
pipeline.fit(X_train, y_train)
logger.info(f"Retraining took {time.time() - t0:.1f}s")

check_fitted_pipeline(pipeline, X_train.iloc[:5], len(confound_cols), n_voxels)
logger.info(f"Pipeline steps: {[n for n, _ in pipeline.steps]}")

# %%
# deconfounded features (observed voxelsets only, for post-hoc inspection)

if not is_null:
    preproc = Pipeline(pipeline.steps[:-1])
    voxel_names = list(X_final.columns[:n_voxels])
    for name, X_part in (("test", X_test), ("train", X_train)):
        pd.DataFrame(preproc.transform(X_part), index=X_part.index, columns=voxel_names).to_csv(
            oos_dir / (f"deconfounded_features_OOS_{name}_split-{args.outsel_split_criteria}_"
                       f"mindist-{args.outsel_voxels_mind_dist}_confounder-{args.confounder}.csv.gz"),
            compression="gzip")

# %%
# predict and score


def score(y_true, y_pred, y_proba):
    return {
        "roc_auc": roc_auc_score(y_true, y_proba),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=np.nan),
        "recall": recall_score(y_true, y_pred),
    }


y_pred, y_proba = pipeline.predict(X_test), pipeline.predict_proba(X_test)[:, 1]
s_test = score(y_test, y_pred, y_proba)
s_train = score(y_train, pipeline.predict(X_train), pipeline.predict_proba(X_train)[:, 1])

scores_df = pd.DataFrame([{"metric": m, "train": s_train[m], "test": s_test[m],
                           "delta": s_train[m] - s_test[m]} for m in s_test])
print(scores_df.to_string(index=False))

# %%
# save

pd.DataFrame({"y_true": y_test, "y_pred": y_pred, "y_proba(pos_class)": y_proba},
             index=X_test.index).to_csv(pred_file)
scores_df.to_csv(scores_file)
if not is_null:
    joblib.dump(pipeline, estimator_file)

meta = {
    "feature": args.feature, "voxelset": args.voxelset, "perm_id": args.perm_id,
    "outsel_split": args.outsel_split_criteria, "mindist": args.outsel_voxels_mind_dist,
    "confounder": args.confounder, "confound_cols": confound_cols,
    "pipeline_steps": [n for n, _ in pipeline.steps],
    "scoring_inner": args.scoring_inner, "hp_selection": "median_rank_all_metrics",
    "selection_metrics": SEL_METRICS, "selected_outer_fold": sel_idx,
    "selected_params": sel_params,
    "split": str(SPLIT_FILE),
    "n_train": int(X_train.shape[0]), "n_test": int(X_test.shape[0]), "n_voxels": n_voxels,
    "class_balance_test": {"CN": int((y_test == 0).sum()), "AD": int((y_test == 1).sum())},
    "date": datetime.now().isoformat(timespec="seconds"),
    "script": Path(__file__).name if "__file__" in globals() else "interactive",
}
meta_file.write_text(json.dumps(meta, indent=2, default=str))
logger.info(f"Saved OOS results to {oos_dir}")
