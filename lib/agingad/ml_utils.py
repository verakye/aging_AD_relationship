"""Helper functions supporting the ML pipeline definitions."""

from sklearn.preprocessing import RobustScaler, StandardScaler
from xgboost import XGBClassifier

from agingad.io_utils import load_vox_xarray_to_df


def get_preproc_steps(preproc_steps=None, X=None):  # noqa: N803
    """Define steps of the OCSVM pipeline."""
    if preproc_steps is None:
        preproc_steps = []
    if not isinstance(preproc_steps, list) or len(preproc_steps) == 0:
        raise ValueError("steps must be a non-empty list of preprocessing steps.")
    
    pipeline_steps = []
    for step in preproc_steps:
        if step == 'standardscaler':
            pipeline_steps.append(('scaler', StandardScaler()))
        elif step == 'robustscaler':
            pipeline_steps.append(('scaler', RobustScaler()))
        else:
            raise(f'unknown step: {step}')

    return pipeline_steps


def predict_oos_voxels(final_voxel_estimators, gm_meta, subject_indices, cohort_label):
    """Run OOS predictions and get distances for each voxels."""
    predictions = {}
    distances = {}

    total_voxels = len(final_voxel_estimators)
    for vox_count, (voxel, model) in enumerate(final_voxel_estimators.items(), start=1):
        print(f"== Predicting on {cohort_label} subjects: "
                    f"Voxel ({vox_count}/{total_voxels}): {voxel} ... ==")

        gm = load_vox_xarray_to_df(gm_meta, voxel, drop_empty=True)
        gm.index.name = "subject_key"
        X_input = gm.loc[subject_indices]  # no copy unless needed  # noqa: N806

        predictions[str(voxel)] = model.predict(X_input)
        distances[str(voxel)] = model.decision_function(X_input)

    return predictions, distances


class XGBBalanced(XGBClassifier):
    """XGBoost classifier that computes scale_pos_weight per fit.
    
    Use for imbalanced datasets.
    """
    
    def fit(self, X, y, **kwargs):
        # compute scale_pos_weight for imbalanced classes
        n_neg = sum(y == 0)
        n_pos = sum(y == 1)
        self.set_params(scale_pos_weight=n_neg / n_pos)
        return super().fit(X, y, **kwargs)