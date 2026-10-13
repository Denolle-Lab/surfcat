#!/bin/bash
# 2026-10-12 (Marine): Rainier-matched augmentation (config/su_picker_augment_rainier.yaml), augmented dev.
# R = Mt Rainier only; A = all volcanoes, volcano-balanced draws. v4 (E class) and v3 (eq peak 0.1), seeds 0-2.
# Evaluation: scripts/su_xvolc_eval.py (per-volcano test, clean + augmented windows).
source ~/miniconda3/etc/profile.d/conda.sh; conda activate seisbench-310
cd ~/surfcat
job() {  # name kind(v3|v4) data(R|A) seed
    name=$1; kind=$2; data=$3; seed=$4
    if [ $kind = v4 ]; then base="--eq-class"; else base="--eq-peak-weight 0.1 --eq-peak-warmup 5"; fi
    if [ $data = R ]; then sel="--volcanoes Mt_Rainier"; else sel="--balance-volcano"; fi
    python -m surfcat.pick.train --run $name $base $sel --seed $seed --workers 8 --dev-augment \
        --augment-config config/su_picker_augment_rainier.yaml > logs/train_$name.log 2>&1 \
        && echo "done $name" || echo "FAIL $name"
}
export -f job
cat <<JOBS | xargs -P 4 -L 1 bash -c 'job "$@"' _
a4_s0 v4 A 0
a3_s0 v3 A 0
r4_s0 v4 R 0
r3_s0 v3 R 0
a4_s1 v4 A 1
a3_s1 v3 A 1
r4_s1 v4 R 1
r3_s1 v3 R 1
a4_s2 v4 A 2
a3_s2 v3 A 2
r4_s2 v4 R 2
r3_s2 v3 R 2
JOBS
touch logs/xvolc.done
