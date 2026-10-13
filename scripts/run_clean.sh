#!/bin/bash
# 2026-10-09: retrain the current recipes on the cleaned dataset (default load_dataset now also drops
# splits/su_picker_v1_exclude_far.csv: ComCat explosion uw61898676 + events whose first pick is > 50 km
# from every volcano, 251 traces). Same args as v4_scratch_eqclass_gaussian / v4s_s1 /
# v3_scratch_eqpeak01_gaussian / v3s_s1. Comparison: scripts/su_clean_compare.py.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate seisbench-310
cd ~/surfcat
job() {  # name kind(v3|v4) seed
    name=$1; kind=$2; seed=$3
    if [ $kind = v4 ]; then base="--eq-class"; else base="--eq-peak-weight 0.1 --eq-peak-warmup 5"; fi
    python -m surfcat.pick.train --run $name $base --seed $seed --workers 10 > logs/train_$name.log 2>&1 \
        && echo "done $name" || echo "FAIL $name"
}
export -f job
cat <<JOBS | xargs -P 4 -L 1 bash -c 'job "$@"' _
v4c_s0 v4 0
v4c_s1 v4 1
v3c_s0 v3 0
v3c_s1 v3 1
JOBS
touch logs/clean.done
