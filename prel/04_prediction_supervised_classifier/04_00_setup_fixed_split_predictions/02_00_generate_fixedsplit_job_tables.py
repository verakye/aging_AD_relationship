"""Generate job tables to pass to .submit files for the fixed-split runs (CV / OOS).

Usage:
    python 02_00_generate_fixedsplit_job_tables.py CV
    python 02_00_generate_fixedsplit_job_tables.py OOS

One table covers both feature types, both splits, both mindists, all 8 confounders,
observed (age_outlier, power) and N_PERM_USE null voxelsets. Lines:
    <feature> <outsel_split> <mindist> <voxelset> <confounder> <perm_id>
Split into parts of <= 20,000 jobs in JOBS_DIR. Creates all HTCondor log folders.
"""
import itertools
import sys

from agingad.fixed_split_predictions import (CONFOUNDERS, FEATURE_DIRS, JOBS_DIR, log_dir,
                                             MINDISTS, N_PERM_USE, NULL_MODE, OUTSEL_SPLITS,
                                             SPLIT_TAG, VOXELSETS_OBS)

stage = sys.argv[1]
assert stage in ("CV", "OOS"), "usage: python 02_00_generate_fixedsplit_job_tables.py CV|OOS"
max_jobs = 20000

lines = []
configs = list(itertools.product(FEATURE_DIRS, OUTSEL_SPLITS, MINDISTS, CONFOUNDERS))
# observed voxelsets first (fast feedback), then nulls
for feat, s, md, c in configs:
    for v in VOXELSETS_OBS:
        lines.append(f"{feat} {s} {md} {v} {c} -1\n")
for feat, s, md, c in configs:
    for i in range(N_PERM_USE):
        lines.append(f"{feat} {s} {md} {NULL_MODE} {c} {i:04d}\n")

# log folders
for feat, s, md, c in configs:
    for v in VOXELSETS_OBS + [NULL_MODE]:
        log_dir(stage, feat, s, md, v, c).mkdir(parents=True, exist_ok=True)

# write parts
JOBS_DIR.mkdir(parents=True, exist_ok=True)
base = f"jobs_{stage}_nperm{N_PERM_USE}_{SPLIT_TAG}"
n_parts = -(-len(lines) // max_jobs)
chunk = -(-len(lines) // n_parts)
for p in range(n_parts):
    part = lines[p * chunk:(p + 1) * chunk]
    f = JOBS_DIR / f"{base}_part{p + 1}.txt"
    f.write_text("".join(part))
    print(f"{f}  ({len(part)} jobs)")
print(f"Total: {len(lines)} jobs in {n_parts} part(s)")
