"""Generate job table for cross-cohort OCSVM on different voxelsets."""
from pathlib import Path
import itertools
import numpy as np

outsel_dataset_name = "SALD"
pred_dataset_name = "ADNI_JD"
voxelsets = ["power", "age_outlier"]
n_perm = 5000
outsel_split_criteria = [50, 35]
outsel_voxels_mind_dist = [5, 14]

project_dir = Path(__file__).resolve().parents[3]
results_dir = project_dir / "results"
predictions_dir = (
    results_dir
    / "02_OCSVM"
    / "cross_cohort_prediction"
    / f"{outsel_dataset_name}_to_{pred_dataset_name}"
)
predictions_dir.mkdir(parents=True, exist_ok=True)
jobtable_fname = predictions_dir / f"jobs_nperm{n_perm}.txt"

with open(jobtable_fname, "w") as f:
    for v, s, d in itertools.product(voxelsets, outsel_split_criteria, outsel_voxels_mind_dist):
        f.write(f"{v} {s} {d} -1\n")  # no permutation indicated by -1

    # permutations
    for s, d in itertools.product(outsel_split_criteria, outsel_voxels_mind_dist):
        for i in range(n_perm):
            f.write(f"null_perm{n_perm} {s} {d} {i:04d}\n")

print(f"Jobtable created: {jobtable_fname}")

# ---- create required logs directories BEFORE submitting ----
for v in voxelsets + [f"null_perm{n_perm}"]:
    # for permuted data use the same directory as the base
    logs_dir = predictions_dir / v / "logs"
    if logs_dir.exists():
        print(f"Directory {logs_dir} already exists, skipping creation.")
    else:
        logs_dir.mkdir(parents=True, exist_ok=True)

# ---- check length of jobtable, if > 20k lines (max number of submittable jobs), split in multiple files
with open(jobtable_fname, "r") as f:
    lines = f.readlines()

total_jobs = len(lines)
print(f"Total number of jobs in jobtable: {total_jobs}")
max_jobs_cluster = 20000

if total_jobs > max_jobs_cluster:
    n_splits = int(np.ceil(total_jobs / max_jobs_cluster))  # split into equal parts of max 20k lines
    chunk_size = int(np.ceil(total_jobs / n_splits))  # number of lines per chunk

    print(f"Jobtable has {total_jobs} jobs. Splitting into {n_splits} parts...")

    for i in range(n_splits):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, total_jobs)

        part_fname = predictions_dir / f"jobs_part{i+1}_nperm{n_perm}.txt"

        with open(part_fname, "w") as f_part:
            f_part.writelines(lines[start_idx:end_idx])
        
        print(f"Created: {part_fname} ({end_idx - start_idx} lines)")
else:
    print("Jobtable length is within limits. No split needed.")