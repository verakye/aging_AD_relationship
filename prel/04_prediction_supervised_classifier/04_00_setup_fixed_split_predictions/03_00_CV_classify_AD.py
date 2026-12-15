"""Nested CV, CN vs AD, fixed split, both feature types.

Replaces the separate CV scripts for averageGM (04_02) and OCSVM distances (04_03).
Runs nested CV on the fixed 80% training set (agingad.fixed_split_predictions).
Results go to 04_00_cross_config_fixed_split_predictions/ADNI_JD/<feature>/CV_predictions/... 
(outer_cv_scores[XXXX].json, best_params_outer[XXXX].json).

Caches for confounder scenarios the fitted scaler / ConfoundRemover steps (Pipeline(memory=...)) 
in the job's local scratch folder. Within an inner fold all hyperparameter candidates share the 
same training data, so the transformers are fitted once instead of once per candidate
to save compute time.

--tag writes to <feature>/CV_predictions_<tag>/
"""
# %%
import json
import os
import shutil
import tempfile
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import (RandomizedSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_validate)

from agingad.fixed_split_predictions import (
    CONFOUNDERS, FEATURE_DIRS, N_ITER_SEARCH, N_SPLITS_INNER, N_SPLITS_OUTER, RANDOM_STATE,
    SCORING_OUTER, SPLIT_FILE, apply_fixed_split, build_pipeline, load_X_y,
    output_dir, param_grid, perm_suffix)
from agingad.logging_vn import configure_logging, logger

configure_logging()

# %%
# args

parser = ArgumentParser()
parser.add_argument("--feature", choices=list(FEATURE_DIRS), required=True)
parser.add_argument("--voxelset", required=True)  # power # age_outlier # null_perm5000
parser.add_argument("--perm_id", type=int, default=-1)
parser.add_argument("--outsel_split_criteria", required=True)
parser.add_argument("--outsel_voxels_mind_dist", required=True)
parser.add_argument("--confounder", choices=CONFOUNDERS, default="none")
parser.add_argument("--scoring_inner", choices=["f1", "roc_auc", "balanced_accuracy"],
                    default="balanced_accuracy")
parser.add_argument("--cv_n_repeats", type=int, default=5)
parser.add_argument("--tag", default=None)  # e.g. "cachetest"
args = parser.parse_args()
logger.info(f"Arguments: {args}")

if "null_perm" in args.voxelset:
    assert args.perm_id >= 0
else:
    assert args.perm_id == -1

# %%
# output and early exit

tag = args.tag
out_dir = output_dir(args.feature, "CV", args.outsel_split_criteria, args.outsel_voxels_mind_dist,
                     args.voxelset, args.confounder, args.scoring_inner, tag=tag)
out_dir.mkdir(parents=True, exist_ok=True)
sfx = perm_suffix(args.voxelset, args.perm_id)
scores_file = out_dir / f"outer_cv_scores{sfx}.json"
params_file = out_dir / f"best_params_outer{sfx}.json"
meta_file = out_dir / f"metadata{sfx}.json"

if scores_file.exists() and params_file.exists():
    logger.info(f"CV results already exist in {out_dir}. Skipping.")
    raise SystemExit(0)

# %%
# data

X_final, y, confound_cols, n_voxels = load_X_y(
    args.feature, args.voxelset, args.perm_id,
    args.outsel_split_criteria, args.outsel_voxels_mind_dist, args.confounder)
logger.info(f"X_final {X_final.shape}, confounders {confound_cols}")

X_train, X_test, y_train, y_test = apply_fixed_split(X_final, y)
logger.info(f"train {X_train.shape}, test {X_test.shape}")

# %%
# nested CV

outer_cv = RepeatedStratifiedKFold(n_splits=N_SPLITS_OUTER, n_repeats=args.cv_n_repeats,
                                   random_state=RANDOM_STATE)
inner_cv = StratifiedKFold(n_splits=N_SPLITS_INNER, shuffle=True, random_state=RANDOM_STATE)

# cache fitted transformers (only useful with confounders); local scratch of the job
cache_dir = None
if confound_cols:
    cache_dir = tempfile.mkdtemp(prefix="skcache_",
                                 dir=os.environ.get("_CONDOR_SCRATCH_DIR", tempfile.gettempdir()))
    logger.info(f"Transformer cache: {cache_dir}")

random_search = RandomizedSearchCV(
    estimator=build_pipeline(len(confound_cols), memory=cache_dir),
    param_distributions=param_grid(),
    n_iter=N_ITER_SEARCH,
    scoring=args.scoring_inner,
    cv=inner_cv,
    random_state=RANDOM_STATE,
    n_jobs=1,
    verbose=0,
)

t0 = time.time()
cv_scores = cross_validate(random_search, X_train, y_train, cv=outer_cv,
                           scoring=SCORING_OUTER, return_train_score=True,
                           return_estimator=True, n_jobs=1)
logger.info(f"Nested CV took {time.time() - t0:.1f}s")
if cache_dir:
    shutil.rmtree(cache_dir, ignore_errors=True)
print("Mean test scores:", {m: round(np.mean(cv_scores[f'test_{m}']), 3) for m in SCORING_OUTER})

# %%
# save outer scores

outer_results = {}
for m in SCORING_OUTER:
    tr, te = cv_scores[f"train_{m}"], cv_scores[f"test_{m}"]
    outer_results[m] = {
        "train": tr.tolist(), "test": te.tolist(), "delta": (tr - te).tolist(),
        "mean": {"train": float(np.mean(tr)), "test": float(np.mean(te)),
                 "delta": float(np.mean(tr - te))},
        "std": {"train": float(np.std(tr)), "test": float(np.std(te)),
                "delta": float(np.std(tr - te))},
    }
scores_file.write_text(json.dumps(outer_results, indent=2))

# %%
# save best params per outer fold (classifier stored by name)

best_params = {}
for i, est in enumerate(cv_scores["estimator"]):
    rep, fold = divmod(i, N_SPLITS_OUTER)
    best_params[f"rep_{rep}_fold_{fold}"] = {
        k: (type(v).__name__ if k == "clf" else
            (v.item() if isinstance(v, np.generic) else v))
        for k, v in est.best_params_.items()
    }
params_file.write_text(json.dumps(best_params, indent=2))

# models only for observed voxelsets (disk space)
if "null_perm" not in args.voxelset:
    models_dir = out_dir / "models"
    models_dir.mkdir(exist_ok=True)
    for i, est in enumerate(cv_scores["estimator"]):
        rep, fold = divmod(i, N_SPLITS_OUTER)
        joblib.dump(est.best_estimator_, models_dir / f"best_estimator_rep_{rep}_fold_{fold}.joblib")
        joblib.dump({"best_params": est.best_params_, "best_inner_score": est.best_score_},
                    models_dir / f"model_metadata_rep_{rep}_fold_{fold}.joblib")

# %%
# metadata

meta = {
    "feature": args.feature, "voxelset": args.voxelset, "perm_id": args.perm_id,
    "outsel_split": args.outsel_split_criteria, "mindist": args.outsel_voxels_mind_dist,
    "confounder": args.confounder, "confound_cols": confound_cols,
    "scoring_inner": args.scoring_inner, "scoring_outer": SCORING_OUTER,
    "cv_n_repeats": args.cv_n_repeats, "transformer_cache": bool(cache_dir), "n_outer": N_SPLITS_OUTER, "n_inner": N_SPLITS_INNER,
    "n_iter_search": N_ITER_SEARCH, "random_state": RANDOM_STATE,
    "split": str(SPLIT_FILE),
    "n_train": int(X_train.shape[0]), "n_test": int(X_test.shape[0]), "n_voxels": n_voxels,
    "class_balance_train": {"CN": int((y_train == 0).sum()), "AD": int((y_train == 1).sum())},
    "date": datetime.now().isoformat(timespec="seconds"),
    "script": Path(__file__).name if "__file__" in globals() else "interactive",
}
meta_file.write_text(json.dumps(meta, indent=2))
logger.info(f"Saved CV results to {out_dir}")
