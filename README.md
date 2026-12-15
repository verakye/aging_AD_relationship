# Relationship between Aging and Alzheimer's Disease (AD)
Voxel-level framework for investigating shared structural vulnerability between 
healthy aging and Alzheimer's disease using T1w MRI data.

## Overview
This repository contains the code for the analyses described in "Komeyer et al. (2026) - Disentangling the structural vulnerability between healthy aging and Alzheimer's disease: a voxel-level, data-driven machine learning investigation"

## Datasets used
- SALD (Southwest University Adult Lifespan Dataset): healthy lifespan cohort used for aging hotspot definition (see: Wei, D. et al. Structural and functional brain scans from the cross-sectional Southwest University adult lifespan dataset. Sci. Data 5, 180134 (2018).)
- ADNI (Alzheimer's Disease Neuroimaging Initiative): independent clinical cohort used for CN vs. AD classification (see: http://adni.loni.usc.edu/)

The data are not part of this repository. ADNI data have to be requested from ADNI; SALD is openly available (see reference above). Both datasets were preprocessed with CAT12.8.1.

## Conceptual framework
The analysis proceeds in four steps:
1. Aging hotspot definition (SALD): Voxel-wise one-class support vector machines (OCSVMs) are trained on multivariate GMV patterns within a 5mm neighborhood of young adults, learning a local structural reference of youth. When applied to older individuals, voxels disproportionately classified as outliers identify locations of pronounced structural senescence — aging hotspots.
2. Voxelset construction: Aging hotspots are selected via greedy effect-size-ranked selection under two spatial scales (distributed ≥14mm; focal ≥5mm) and two lifespan reference windows (split-35: <35 years; split-50: <50 years), yielding four age-outlier voxelset configurations. Age-uninformed functional coordinates (Power et al., 2011) and permuted null voxelsets serve as comparison baselines.
3. Feature extraction (SALD and ADNI): Two feature types are derived per voxelset: conventional average GMV within a 5mm sphere (GMV_mean) and cross-cohort OCSVM decision distances reflecting each individual's multivariate structural divergence from the young SALD reference (OCSVM_dist).
4. Supervised AD classification (ADNI): Nested cross-validation and out-of-sample prediction evaluate CN vs. AD classification utility across all combinations of voxelset, feature type, and confounder correction, benchmarked against empirical null distributions.

## Setup

### Environment

```
mamba env create --name agingAD --file agingAD_environment.yml
mamba activate agingAD
```

### Library

Install the library of this repository in editable mode (see `lib/README_LIB.md`):
```
pip install -e lib
```
The editable install is required: all scripts locate the repository root (and with it data/ and results/) relative to the location of the code.

## Data and results folders
All scripts read from `data/` and write to `results/` in the repository root (`aging_AD_relationship/data, aging_AD_relationship/results`). Both folders are excluded from version control.
The CAT12-preprocessed images are retrieved with DataLad from RIA stores. Before running the preprocessing, replace the placeholder ria_store_url entries in `_dataset_info` in `lib/agingad/dataset_utils.py` with the location of your copy of the data.
`11_extract_adni_acqusition_metadata.py` additionally requires the ADNIMERGE table from ADNI.

## Cluster jobs (optional)
Compute-heavy steps were run with HTCondor. The .submit files list the arguments of each job. Run condor_submit from the folder of the respective .submit file (all paths in it are relative to that folder); run_in_venv.sh activates the agingAD environment. All Python scripts can also be run directly with the arguments given in the .submit files.

## Execution order and paper outputs
Scripts are numbered in execution order within each folder. Across folders, run the steps
below in this order. Figure and table numbers refer to the published article and its
supplement (S-).

| Step | Script(s) | Output |
|---|---|---|
| **1 Preprocessing** (`prel/01_preprocessing`) | | |
| 1.1 | `01_run_generate_submit.py --dataset SALD ADNI_JD` (calls `02_generate_submit_maskVBM_locality.py` per dataset) | DAG and submit file per dataset |
| 1.2 | `condor_submit_dag 03_maskVBM_locality_<dataset>.dag` → `05_maskVBM_locality.py` per subject; run `07_02_continous_merge_delete.py` in parallel | voxel-wise GM neighbourhoods per subject, merged |
| 1.3 | `07_04_average_locality_all_voxels.submit` → `07_03_average_locality_all_voxels.py` | averaged GM neighbourhoods |
| 1.4 | `08_get_demographic_data.py`, `10_extract_global_confounds.py`, `11_extract_adni_acqusition_metadata.py` | demographics, global GM and TIV, acquisition information |
| **2 Voxel-wise OCSVMs, SALD** (`prel/02_prediction_OCSVM`) | | |
| 2.1 | `02_prepare_voxelwise_jobs.py` (once per split); `condor_submit_dag 03_voxelwise_ocsvm_SALD_All-voxels_split-<35\|50>.dag` → `05_ocsvm_single_voxel.py` per voxel | voxel-wise OCSVMs (split-35, split-50) |
| 2.2 | `06_00_merge_voxelwise_results.submit` → `06_merge_voxelwise_results.py`; `06_02_clean_up_voxelwise_results.py` | merged voxel-wise results |
| 2.3 | `07_perform_model_stats.py`, then `07_01_get_PowerNodes_from_AllVoxels.py` | voxel-wise young vs. old outlier statistics (Cramér's V, FDR); Power-node subset of the results |
| 2.4 | `08_visualize_predictions.py` | Fig. 2a,b |
| 2.5 | `09_00_split_condition_dependencies.py` | S-Fig. 1, S-Table 2 |
| **3 Voxelsets** (`prel/03_computations_age_outlier_nodes`) | | |
| 3.1 | `01_select_age_outlier_nodes.py` | aging hotspots; Fig. 2c,d, Table 1 |
| 3.2 | `07_01_select_age_outlier_nodes_null.submit` → `07_00_select_age_outlier_nodes_null.py` | null voxelsets |
| 3.3 | `08_00_calculate_overlapping_voxels.py` | S-Table 1 |
| 3.4 | `09_00_spatialDensity_voxelselections.py` | spatial density of the voxelsets |
| **4 Features, ADNI** (`prel/04_prediction_supervised_classifier`) | | |
| 4.1 | `04_02_averageGM_predictions/01_average_voxel_locality.py` | GMV_mean features |
| 4.2 | `04_03_OCSVM_decision_distance/01_00_generate_job_table.py`; `01_01_OCSVM_crosscohort_prediction.submit` → `01_02_OCSVM_crosscohort_prediction.py` | OCSVM_dist features (observed and null voxelsets) |
| 4.3 | `04_03_OCSVM_decision_distance/01_04_crosscohort_outlier_rate_comparison.py` | S-Figs. 3–5, S-Table 4 |
| 4.4 | `04_03_OCSVM_decision_distance/01_05_acquistion_effects_on_OCSVMdist.py` | S-Figs. 6–7, S-Table 5 |
| 4.5 | `04_04_age_influences/01_00_check_ftr_age_correlations.py` | S-Fig. 2 |
| **5 Classification, ADNI** (`prel/04_prediction_supervised_classifier/04_00_setup_fixed_split_predictions`) | | |
| 5.1 | `01_00_define_fixed_split.py` | fixed train-test split |
| 5.2 | `02_00_generate_fixedsplit_job_tables.py` | job tables |
| 5.3 | `05_00_classify_AD_fixed_split.submit` → `03_00_CV_classify_AD.py` (nested CV), then `04_00_OOS_classify_AD.py` (held-out test set); `06_00_check_completeness_CV_OOS.py` lists missing jobs for resubmission | CV and test-set predictions |
| 5.4 | `07_00_CV_OOS_null_comparisons.py` | Fig. 3a,b; S-Tables 7, 9 |
| 5.5 | `08_00_comparison_summaries.py` | S-Figs. 10, 11 |
| 5.6 | `09_00_featureset_CV_comparison.py` | Fig. 3c,d; S-Table 8 |
| 5.7 | `10_00_stratified_performance_sex_fieldstrength.py` | S-Table 11 |
| 5.8 | `11_00_confounder_label_association.py` | S-Table 3 |
| 5.9 | `12_00_distance_directionality_aging_AD.py`, `12_01_visualize_distance_directionylities.py` | S-Table 6, S-Fig. 8 |
| 5.10 | `16_00_plot_deconfounded_features.py`, `16_01_plot_effectsizes_differences_detailed.py` | S-Table 10, S-Fig. 12 |
| 5.11 | `17_00_fold_level_null_comparison.py` | S-Fig. 9 |
| 5.12 | `18_summary_figure_schematic.py` | Fig. 4 |

## Repository structure
```
aging_AD_relationship/
├── lib/
│   ├── agingad/                          # core Python package
│   ├── README_LIB.md                     # installing and using the library
│   └── setup.py
├── prel/                                 # analysis scripts (see execution order above)
│   ├── 01_preprocessing/                 # GM neighbourhoods, demographics, confounds, acquisition info
│   ├── 02_prediction_OCSVM/              # voxel-wise OCSVMs (SALD)
│   ├── 03_computations_age_outlier_nodes/# aging hotspot and null voxelset selection
│   └── 04_prediction_supervised_classifier/
│       ├── 04_00_setup_fixed_split_predictions/  # CN vs. AD classification and summaries
│       ├── 04_02_averageGM_predictions/          # GMV_mean features
│       ├── 04_03_OCSVM_decision_distance/        # OCSVM_dist features (SALD → ADNI)
│       └── 04_04_age_influences/                 # feature-age correlations
├── data/                                 # input data (not version-controlled)
├── results/                              # outputs (not version-controlled)
├── agingAD_environment.yml               # environment used for the computations
├── pyproject.toml
├── LICENSE
└── README.md
```