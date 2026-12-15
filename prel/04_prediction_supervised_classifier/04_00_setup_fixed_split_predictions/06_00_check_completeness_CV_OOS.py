"""Check if any CV / OOS jobs of the fixed-split runs are missing.

Usage:
    python 06_00_check_completeness.py CV
    python 06_00_check_completeness.py OOS

Go through all job tables of the respective stage (JOBS_DIR) and check whether the expected
output exists (CV: outer_cv_scores[XXXX].json; OOS: oos_predictions[XXXX].csv and
oos_scores[XXXX].csv). Missing jobs are written to a resubmit table in the same
format as the job tables to use as job_file in the submit command.
"""
import sys
import pandas as pd
from agingad.fixed_split_predictions import (JOBS_DIR, N_PERM_USE, SPLIT_TAG, output_dir,
                                             perm_suffix)

stage = sys.argv[1]
assert stage in ("CV", "OOS"), "usage: python 06_00_check_completeness.py CV|OOS"

job_files = sorted(JOBS_DIR.glob(f"jobs_{stage}_nperm{N_PERM_USE}_{SPLIT_TAG}_part*.txt"))
assert job_files, f"No job tables found for {stage} in {JOBS_DIR}"

missing, n_total = [], 0
for jf in job_files:
    for line in jf.read_text().splitlines():
        if not line.strip():
            continue
        n_total += 1
        feat, split, md, vox, conf, perm = line.split()
        sfx = perm_suffix(vox, int(perm))
        d = output_dir(feat, stage, split, md, vox, conf)
        if stage == "CV":
            done = (d / f"outer_cv_scores{sfx}.json").exists()
        else:
            done = (d / f"oos_predictions{sfx}.csv").exists() and (d / f"oos_scores{sfx}.csv").exists()
        if not done:
            missing.append(line.split())

print(f"{stage}: {n_total - len(missing)} / {n_total} jobs complete, {len(missing)} missing")
if missing:
    df = pd.DataFrame(missing, columns=["feature", "split", "mindist", "voxelset", "confounder", "perm_id"])
    print(df.groupby(["feature", "split", "mindist", "voxelset"]).size().to_string())
    out = JOBS_DIR / f"resubmit_{stage}_nperm{N_PERM_USE}_{SPLIT_TAG}.txt"
    out.write_text("".join(" ".join(r) + "\n" for r in missing))
    print(f"Resubmit table: {out}")
