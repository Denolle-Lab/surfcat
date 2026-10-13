#!/bin/bash
# Marine item 2 (2026-10-06): batch size, dropout, longer training, seed noise. All from scratch.
# 7 runs, 3 at a time on the one GPU (15 loader workers each, 48 cores); each run's dev sweep follows it.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate seisbench-310
cd ~/surfcat
TH="0.01 0.02 0.03 0.05 0.07 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.85 0.9 0.95"
job() {  # name kind(v3|v4) extra-args...
    name=$1; kind=$2; shift 2
    if [ $kind = v4 ]; then base="--eq-class"; else base="--eq-peak-weight 0.1 --eq-peak-warmup 5"; fi
    python -m surfcat.pick.train --run $name $base --workers 15 "$@" > logs/train_$name.log 2>&1 || { echo "FAIL $name"; return; }
    if [ $kind = v4 ]; then python scripts/su_v4_veto_sweep.py $name > logs/sweep_$name.log 2>&1
    else flock logs/.sweep.lock python scripts/su_threshold_sweep.py --runs $name --thresholds $TH > logs/sweep_$name.log 2>&1; fi
    echo "done $name"
}
export -f job; export TH
cat <<JOBS | xargs -P 3 -L 1 bash -c 'job "$@"' _
v4s_bs128 v4 --seed 0 --batch-size 128 --lr 1.4e-3
v4s_bs256 v4 --seed 0 --batch-size 256 --lr 2e-3
v4s_do01 v4 --seed 0 --dropout 0.1
v3s_ep200 v3 --seed 0 --epochs 200
v4s_do02 v4 --seed 0 --dropout 0.2
v4s_s1 v4 --seed 1
v3s_s1 v3 --seed 1
JOBS
touch logs/diag.done
