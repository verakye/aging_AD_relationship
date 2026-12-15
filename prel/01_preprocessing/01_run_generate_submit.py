# script to run 02_generate_submit_maskVBM_locality.py for all datasets available
# as specified in dataset_utils.py
# use e.g. like this: python ./prel/01_preprocessing/01_run_generate_submit.py --dataset ADNI_JD
from pathlib import Path
from agingad.dataset_utils import _dataset_info
import subprocess
import argparse
from agingad.logging_vn import logger, log_versions, configure_logging

configure_logging()
log_versions()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run 02_generate_submit_maskVBM_locality.py for one or more datasets."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--all",
        action="store_true",
        help="Run for all datasets in _dataset_info",
    )
    group.add_argument(
        "--dataset",
        nargs="+",
        help="Specify one or more datasets to run (e.g. --dataset ADNI_JD SALD)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    # Path to generate submit script
    project_dir = Path(__file__).resolve().parents[2]
    preproc_dir = project_dir / 'prel' / '01_preprocessing'
    submit_fname = preproc_dir / "02_generate_submit_maskVBM_locality.py"

    if args.all:
        dataset_names = _dataset_info.keys()
    else:
        dataset_names = args.dataset
        unknown = set(dataset_names) - _dataset_info.keys()
        if unknown:
            raise ValueError(f"Unknown dataset(s): {', '.join(unknown)}")

    for dataset_name in dataset_names:
        logger.info(
            f"Generating submit and dag file for dataset: {dataset_name}...")
        subprocess.run(["python", submit_fname, dataset_name], check=True)


if __name__ == "__main__":
    main()

