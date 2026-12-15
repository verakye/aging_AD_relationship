# Library AgingAD

## Installing

In the activated `agingAD` environment, install the library in editable mode from the
repository root:

```
pip install -e lib
```

Check the installation:

```
python -c "import agingad.io_utils as io; print(io.results_dir)"
```

This should print `<path to>/aging_AD_relationship/results`.

## Modules

| Module | Content |
|---|---|
| `dataset_utils` | dataset definitions (`_dataset_info`) and data retrieval with DataLad |
| `preproc_utils` | GM mask and voxel neighbourhood (locality) extraction |
| `data_selection_utils` | voxel selection, coordinates, greedy minimum-distance selection |
| `ocsvm_utils`, `ml_utils` | voxel-wise OCSVM training and prediction |
| `model_stats` | voxel-wise outlier group comparisons |
| `io_utils` | paths, loading and merging of results and feature matrices |
| `ConfoundRemover` | confound removal fitted within cross-validation folds |
| `fixed_split_predictions` | settings and helpers for the fixed-split CN vs. AD classification |
| `plotting_utils` | plotting helpers |
| `logging_vn` | logging |

## Logging

First, set up logging (to stdout):

```Python
from agingad.logging_vn import configure_logging, log_versions

configure_logging()
log_versions()
```

Then use the logger:

```Python
from agingad.logging_vn import logger

logger.debug('This is a debug message')
logger.info('This is an info message')
logger.warning('This is a warning')
```

To raise an error:

```Python
from agingad.logging_vn import raise_error

raise_error('This is an error message')
```

