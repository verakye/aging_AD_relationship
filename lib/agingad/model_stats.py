"""Utility functions for analyzing voxel-wise outlier group differences."""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact
from statsmodels.stats.multitest import multipletests


def test_voxelwise_outlier_group_differences(df_voxel_predictions, cohort_labels):
    """Analyze voxel-wise outlier group (e.g. old-young) differences.

    Computes Chi2 and Fisher tests for outlier proportions between groups for
    each voxel in the provided DataFrame. It returns a DataFrame with 
    statistical results, corrected p-values, and additional metrics for 
    plotting for each voxel.

    Parameters
    ----------
    df_voxel_predictions : pd.DataFrame
        Dataframe containing predictions for each voxel with cohort labels and 
        outlier flags.
    cohort_labels : list of str
        List of cohort labels to compare (e.g., ['old', 'young']). Attention: 
        Test cohort needs to come first!

    Returns
    -------
    pd.DataFrame
        Dataframe with statistical results, corrected p-values, and 
        additional metrics for each voxel.

    """
    results = []
    for voxel, g in df_voxel_predictions.groupby("voxel"):
        stats = voxelwise_contingency_stats(g, cohort_labels)
        stats["voxel"] = voxel
        results.append(stats)

    df_voxels_stats = pd.DataFrame(results)
    df_voxels_stats = multiple_comparison_correction(df_voxels_stats)
    df_voxels_stats = compute_plot_metrics(
        df_voxel_predictions, df_voxels_stats, cohort_labels)
    df_voxels_stats = df_voxels_stats.set_index("voxel")
    return df_voxels_stats


# --- Helper functions ---
def voxelwise_contingency_stats(df_voxel_predictions, cohort_labels):
    """Compute chi2 and Fisher tests per prediction dataframe of one voxel."""
    # Build contingency table
    contingency = pd.crosstab(
        df_voxel_predictions["cohort_label"],
        df_voxel_predictions["is_outlier"],
        )
    for col in [False, True]:
        if col not in contingency.columns:
            contingency[col] = 0
    # contingency = contingency[[True, False]]  # rows=cohorts, cols=[outlier, inlier]

    # Counts for reporting
    test_outliers = int(contingency.at[cohort_labels[0], True] if cohort_labels[0] in contingency.index else 0)
    test_inliers = int(contingency.at[cohort_labels[0], False] if cohort_labels[0] in contingency.index else 0)
    train_outliers = int(contingency.at[cohort_labels[1], True] if cohort_labels[1] in contingency.index else 0)
    train_inliers = int(contingency.at[cohort_labels[1], False] if cohort_labels[1] in contingency.index else 0)

    # Statistical tests
    chi2, p_chi2, _, _ = chi2_contingency(contingency.values, correction=False)
    try:
        oddsratio, p_fisher = fisher_exact(contingency.values, alternative='two-sided')
    except ValueError:
        oddsratio, p_fisher = np.nan, np.nan

    # Effect size: Cramér's V for chi2
    n = contingency.values.sum()
    n_rows, n_cols = contingency.shape
    cramer_v = np.sqrt(chi2 / (n * (min(n_rows, n_cols) - 1))) if n > 0 else np.nan

    # Effect size for Fisher: log odds ratio
    # Avoid division by zero
    def safe_log_odds(a, b, c, d):
        # Add 0.5 to all counts if any are zero (Haldane-Anscombe correction)
        if min(a,b,c,d) == 0:
            a += 0.5
            b += 0.5
            c += 0.5
            d += 0.5
        return np.log((a * d) / (b * c))

    log_odds = safe_log_odds(test_outliers, test_inliers, train_outliers, train_inliers)

    return {
        "test_outliers": test_outliers,
        "test_inliers": test_inliers,
        "train_outliers": train_outliers,
        "train_inliers": train_inliers,
        "chi2": chi2,
        "p_chi2": p_chi2,
        "cramer_v": cramer_v,
        "fisher_oddsratio": oddsratio,  # centred at 1
        "p_fisher": p_fisher,
        "log_odds_ratio": log_odds,  # centred at 0 (positive = test outliers > train outliers), better for plotting (e.g. forst plots) and approx. normally distributed
    }


def multiple_comparison_correction(df_stats, p_cols=None, method=None):
    """Apply multiple comparison correction to p-values in a dataframe.

    Concatenate the corrected p-values and rejection decisions to the input
    DataFrame.

    Parameters
    ----------
    df_stats : pd.DataFrame
        Dataframe containing statistical results with p-values.
    p_cols : list of str, optional
        List of column names containing p-values to correct.
        Defaults to ["p_chi2", "p_fisher"].
    method : str, optional
        Correction method to use (e.g., 'fdr_bh'). Defaults to 'fdr_bh'.

    Returns
    -------
    pd.DataFrame
        Input Dataframe with additional columns for corrected p-values and
        rejection decisions.

    """
    if p_cols is None:
        p_cols = ["p_chi2", "p_fisher"]
    if method is None:
        method = 'fdr_bh'

    for col in p_cols:
        reject, p_corrected, _, _ = multipletests(df_stats[col], method=method)
        df_stats[col + "_fdr"] = p_corrected
        df_stats[col + "_reject"] = reject
    return df_stats


def compute_plot_metrics(df_voxel_predictions, df_stats, cohort_labels):
    """Compute and add plot metrics to the dataframe with statistics results.

    This function calculates outlier proportions per voxel and cohort, 
    computes the difference in proportions, and generates signed log-p 
    metrics for Fisher and Chi-squared tests.

    Parameters
    ----------
    df_voxel_predictions : pd.DataFrame
        Dataframe containing voxel predictions with cohort labels and 
        outlier flags.
    df_stats : pd.DataFrame
        Dataframe containing statistical results for each voxel.
    cohort_labels : list of str
        List of cohort labels to compare (e.g., ['old', 'young']). Attention: 
        Test cohort needs to come first!

    Returns
    -------
    pd.DataFrame
        Updated dataframe with additional columns for plot metrics.

    """
    # Compute outlier proportions per voxel & cohort
    prop_df = df_voxel_predictions.groupby(
        ["voxel", "cohort_label"])["is_outlier"].mean().unstack()
    prop_df = prop_df.rename(
        columns={cohort_labels[0]: "prop_test_outliers",
        cohort_labels[1]: "prop_train_outliers"})
    df_stats = df_stats.merge(prop_df, on="voxel")

    # Difference and signed log-p metrics
    df_stats["prop_diff"] = (
        df_stats["prop_test_outliers"] - df_stats["prop_train_outliers"])
    df_stats["signed_logp_fisher"] = (
        np.sign(df_stats["prop_diff"]) * -np.log10(df_stats["p_fisher"]))
    df_stats["signed_logp_chi2"] = (
        np.sign(df_stats["prop_diff"]) * -np.log10(df_stats["p_chi2"]))
    
    return df_stats



