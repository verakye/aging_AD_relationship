"""Functions for OCSVM training and evaluation (model selection, HPO etc.).
"""

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, ks_2samp
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.svm import OneClassSVM

from agingad.ml_utils import get_preproc_steps

# =============================== inner CV scorers =============================

# minimize the variance of the distances from the hyperplane  # DO NOT USE! 
def ocsvm_tightness_score(estimator, X, y=None):  # noqa: N803
    """Minimize variance of decision scores (custom scorer) for One-Class SVM.

    Parameters
    ----------
        estimator: sklearn.svm.OneClassSVM or pipeline
            A OneClassSVM model or pipeline used to compute decision scores.
        X: array-like of shape (n_samples, n_features)
            Input single-class data for which the decision scores are computed.
        y: None or ignored
            This parameter is ignored and included only for compatibility 
            with GridSearchCV.

    Returns
    -------
        float: Negative variance of decision scores (lower variance is better).

    """
    # Compute decision function scores
    decision_scores = estimator.decision_function(X)
    
    # Compute variance of the decision scores
    score_variance = np.var(decision_scores)
    
    # Return negative variance because GridSearchCV maximizes scoring function
    return -score_variance

# ATTENTION - not gridsearch compatible!
def ocsvm_outlier_ratio(predictions_train, predictions_validate):
    """Calculate the outlier ratio score for One-Class SVM.

    Parameters
    ----------
        estimator: Fitted OneClassSVM model or pipeline.
        X (array-like): Input single-class data.
        y: Ignored (needed for GridSearchCV compatibility).

    Returns
    -------
        float: Negative deviation of the outlier ratio from 1 (lower is better).

    """
    # Predict outliers (-1) and inliers (1)
    # predictions_train = estimator.predict(X_train)
    # predictions_validate = estimator.predict(X_validate)
    
    # get number of outliers
    train_outliers = np.mean(predictions_train == -1)
    val_outliers = np.mean(predictions_validate == -1)

    # get respective outlier rates
    train_outlier_ratio = (
        train_outliers / len(predictions_train) \
            if len(predictions_train) > 0 else np.nan)
    val_outlier_ratio = (
        val_outliers / len(predictions_validate) \
            if len(predictions_validate) > 0 else np.nan)
    
    # calculate ratio in outlier rates for fold
    ratio = val_outlier_ratio / train_outlier_ratio
    # deviation of ratio from 1
    score_ratio = -abs(1 - ratio)  # minus to minimize

    return score_ratio


def get_distance_distribution_similarity(
          estimator, X_train, X_validate, test_type=None):  # noqa: N803
    """Compare distribution decision functions between train and validation set.

    Parameters
    ----------
    estimator : sklearn.svm.OneClassSVM or pipeline
        A fitted OneClassSVM model or pipeline for wich to compute
        decision scores.
    X_train : array-like of shape (n_samples_train, n_features)
        Training data for which the decision scores are computed.
    X_validate : array-like of shape (n_samples_validate, n_features)
        Validation data for which the decision scores are computed.
    test_type : str, optional
        Statistical test to use for distribution comparison. Options are 'ks' 
        for Kolmogorov-Smirnov test or 't' for independent t-test. 
        Defaults to 'ks'.

    Returns
    -------
    stat : float
        Test statistic from the chosen statistical test.
    p_val : float
        P-value from the chosen statistical test.

    """
    if test_type is None:
        test_type = 'ks'  # Options: 'ks' for Kolmogorov-Smirnov test, 't' for independent t-test, etc.
    
    dists_tr = estimator.decision_function(X_train).flatten()
    dists_val = estimator.decision_function(X_validate).flatten()

    if test_type == 't':
        # Perform independent t-test
        stat, p_val = ttest_ind(dists_tr, dists_val, equal_var=False)
    elif test_type == 'ks':
        stat, p_val = ks_2samp(dists_tr, dists_val)

    return stat, p_val


def ocsvm_inlier_count_score(estimator, X):  # noqa: N803
    """Custom scoring function for OneClassSVM.

    Maximize the number of inliers (predicted +1) on the training set.
    """  # noqa: D401
    predictions = estimator.predict(X)
    inlier_count = np.sum(predictions == 1)  # Count of inliers
    
    return inlier_count  # grid search maximises this score


# ================================== GridSearch ================================

def define_param_grid(
        kernel_options=None, nus=None, gammas=None, prefix='ocsvm__'):
    """Define the parameter grid for OCSVM hyperparameter optimization."""
    if kernel_options is None:
        kernel_options = ['linear', 'rbf']
    if nus is None:
        nus = [0.01, 0.05, 0.1]
    if gammas is None:
        gammas = ['scale', 0.01, 0.1]

    param_grid = []
    for kernel in kernel_options:
        base_grid = {
            f'{prefix}kernel': [kernel],
            f'{prefix}nu': nus,
        }
        # Only include gamma if the kernel requires it
        if kernel in ['rbf', 'poly', 'sigmoid']:
            base_grid[f'{prefix}gamma'] = gammas
        param_grid.append(base_grid)

    return param_grid


def gridsearch_ocsvm_pipeline(
        pipeline, X, param_grid=None, n_splits=None, scoring_function=None):  # noqa: N803
    """Perform a grid search over all steps of a scikit-learn pipeline.

    Parameters
    ----------
    pipeline : sklearn.pipeline.Pipeline
        The scikit-learn pipeline (e.g., with preprocessing and OneClassSVM).
    X : array-like of shape (n_samples, n_features)
        Training data used for fitting the pipeline and performing grid search.
    param_grid : dict, optional
        Hyperparameter grid to search over. Keys shuld correspond to parameter
        names in the pipeline (ocsvm__kernel, ocsvm__nu and ocsvm__gamma). 
        If None, a default grid is used.
    n_splits : int, optional
        Number of splits for cross-validation. If None, defaults to 5.
    scoring_function : callable or str, optional
        Custom scoring function to evaluate the pipeline. It can be a callable 
        that takes `(estimator, X)` as inputs or a string specifying a predefined 
        scoring method. If None, defaults to `ocsvm_inlier_count_score` 
        (`inlier_count`) (maximize positive predictions).

    Returns
    -------
    GridSearchCV
        A trained `GridSearchCV` object containing the best estimator (pipeline) 
        and the results of the grid search.

    """
    # Define default parameter grid if not provided
    if param_grid is None:
        print("No parameter grid was provided. Using default grid for OCSVM.")
        param_grid = {
            'ocsvm__kernel': ['linear'],  # Ensure kernel is set to RBF
            'ocsvm__nu': [0.01, 0.05, 0.1, 0.25, 0.5],  # Tuning nu for OneClassSVM
        }
    
    if n_splits is None:
        n_splits = 5

    # define scoring function
    if scoring_function is None or scoring_function == "inlier_count":
        scoring_function = ocsvm_inlier_count_score
    elif scoring_function == "tightness":
        scoring_function = ocsvm_tightness_score
    elif scoring_function == "outlier_ratio": #TODO implement
        print("To be implemented. Use 'tightness' for now.")
        scoring_function = ocsvm_tightness_score
    elif scoring_function == "distances": # TODO implement
        print("To be implemented. Use 'tightness' for now.")
        scoring_function = ocsvm_tightness_score

    # Create GridSearchCV object
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring_function,
        cv=n_splits,
        # verbose=5,
        n_jobs=1,
        )

    # Fit grid search on the training data
    grid_search.fit(X)

    return grid_search

# ================================== Outer CV ================================

def prepare_pipeline(preproc_steps):
    """Prepare a scikit-learn pipeline with preprocessing steps and OneClassSVM.

    Parameters
    ----------
    preproc_steps : list of str
        List of preprocessing steps to include in the pipeline.

    Returns
    -------
    sklearn.pipeline.Pipeline
        A scikit-learn pipeline with the specified preprocessing steps and OneClassSVM.

    """
    preprocessing = get_preproc_steps(preproc_steps)
    pipeline = Pipeline(steps=preprocessing + [('ocsvm', OneClassSVM(max_iter=10000))])
    
    return pipeline


def select_estimator(X_tr, pipeline, grid_search, param_grid,  # noqa: N803
                     kernel_options=None, nus=None, gammas=None,
                     n_splits_inner=5, scoring_inner=None):

    if grid_search:
        best_estimator = gridsearch_ocsvm_pipeline(
            pipeline=pipeline,
            X=X_tr,
            param_grid=param_grid,
            n_splits=n_splits_inner,
            scoring_function=scoring_inner,
        )
        return best_estimator.best_estimator_, best_estimator.best_params_
    else:
        pipeline.set_params(**{
            'ocsvm__kernel': kernel_options[0],
            'ocsvm__nu': nus[0],
            'ocsvm__gamma': gammas[0] if kernel_options[0] == 'rbf' else 'scale'
        })
        est = pipeline.fit(X_tr)
        return est, pipeline.get_params()
    

def evaluate_fold(estimator, X_tr, X_val, scoring_outer):  # noqa: N803
    """Evaluate one fold of voxelwise OCSVM and return results as a DataFrame."""
    results = {}
    
    # Predict
    pred_tr = estimator.predict(X_tr)
    pred_val = estimator.predict(X_val)
    
    # Inlier / outlier counts
    results['inlier_count_train'] = np.sum(pred_tr == 1)
    results['outlier_count_train'] = np.sum(pred_tr == -1)
    results['inlier_count_validation'] = np.sum(pred_val == 1)
    results['outlier_count_validation'] = np.sum(pred_val == -1)
    print(
        f"Train in-/outliers: {results['inlier_count_train']}/"
        f"{results['outlier_count_train']}")
    print(
        f"Val in-/outliers: {results['inlier_count_validation']}/"
        f"{results['outlier_count_validation']}")
    
    # Scores
    if "outlier_ratio" in scoring_outer:
        # calculate outlier ratio deviation from 1 (maximize)
        results['outlier_ratio_score'] = ocsvm_outlier_ratio(pred_tr, pred_val)
        print(
            "Outlier score (deviation of ratio from 1): "
            f"{results['outlier_ratio_score']}")
    
    if "distance" in scoring_outer:
        # evaluate distances from hyperplane
        test_type = 'ks'
        dist_stats, p_val = get_distance_distribution_similarity(
            estimator, X_tr, X_val, test_type=test_type,
        )
        results['distance_stat'] = dist_stats
        results['distance_pval'] = p_val
        print(
            f"Statistical comparison (test: {test_type}) of distance from "
            f"hyperplane (train vs. validate) - p_val: {p_val}")
    
    if "tightness" in scoring_outer:
        # evaluate tightness of decision function
        results['tightness_score'] = ocsvm_tightness_score(estimator, X_tr)
        print(f"Tightness score decision function: {results['tightness_score']}")

    if "inlier_count" in scoring_outer:
        # evaluate inlier count
        results['inlier_count_score'] = ocsvm_inlier_count_score(estimator, X_tr)
        print(f"Inlier count score: {results['inlier_count_score']}")
    
    # Decision function distributions
    dists_tr = estimator.decision_function(X_tr).flatten()
    dists_val = estimator.decision_function(X_val).flatten()
    results['distribution_train'] = dists_tr
    results['distribution_validation'] = dists_val
    
    return pd.DataFrame([results])


def voxelwise_outer_cv_ocsvm(
        X_voxel, voxel_name, n_splits_outer=10, n_splits_inner=5,  # noqa: N803
        random_state=42, param_grid=None, grid_search=True, scoring_inner=None,
        preproc_steps=None, scoring_outer=None):
    """Outer CV loop with optional HPO, returning results as DataFrame."""
    if voxel_name is None:
        raise ValueError("voxel_name must be provided.")
    if preproc_steps is None:
        preproc_steps = ['standardscaler']
    if scoring_inner is None:
        scoring_inner = 'inlier_count'
    if scoring_outer is None:
        scoring_outer = ['tightness', 'outlier_ratio', 'distance']

    kernel_options = ['linear'] if not grid_search else None
    nus = [0.01] if not grid_search else None
    gammas = ['scale'] if not grid_search else None
        
    print(f"\n==== Outer CV for voxel: {voxel_name} ====")

    # Build the pipeline
    pipeline = prepare_pipeline(preproc_steps)
    
    # Outer CV splitter
    outer_cv = KFold(
        n_splits=n_splits_outer, shuffle=True, random_state=random_state)
    
    # Prepare to collect results
    all_folds = []
    estimators = {}

    # Computations
    for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X_voxel)):
        print(f"# Outer Fold {fold_idx + 1}/{n_splits_outer} for voxel: {voxel_name}")
        
        X_tr, X_val = X_voxel.iloc[train_idx], X_voxel.iloc[val_idx]  # noqa: N806

        # # for debugging (for constant voxel values across trainig set kernel matrix can get singular)
        # if X_tr.nunique().min() == 1:
        #     print(f"Voxel {voxel_name} has constant feature in fold {fold_idx}")
        #     continue  # Skip this fold
        
        estimator, best_params = select_estimator(
                X_tr, pipeline, grid_search, param_grid,
                kernel_options, nus, gammas,
                n_splits_inner, scoring_inner
            )
        # Save estimator for this fold
        estimators[f"fold{fold_idx}"] = estimator
        
        # check from here
        fold_df = evaluate_fold(estimator, X_tr, X_val, scoring_outer)
        fold_df['fold'] = fold_idx
        fold_df['voxel'] = voxel_name
        fold_df['kernel'] = best_params.get('ocsvm__kernel')
        fold_df['nu'] = best_params.get('ocsvm__nu')
        fold_df['gamma'] = best_params.get('ocsvm__gamma') if 'ocsvm__gamma' in best_params else None
        # fold_df['params'] = str(best_params)  # store as string for DataFrame compatibility
        
        all_folds.append(fold_df)
    
    df_results = pd.concat(all_folds, ignore_index=True)
    df_results.set_index(['fold'], inplace=True)
    return df_results, estimators