#!/bin/bash
# Marine 2026-10-07 item 2: is the bs256 jumpiness from the raised lr (2e-3)? Same batch, lr 1e-3 and 5e-4.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate seisbench-310
cd ~/surfcat
job() {
    name=$1; shift
    python -m surfcat.pick.train --run $name --eq-class --workers 12 --seed 0 --batch-size 256 "$@" > logs/train_$name.log 2>&1 || { echo "FAIL $name"; return; }
    python scripts/su_v4_veto_sweep.py $name > logs/sweep_$name.log 2>&1
}
job v4s_bs256_lr1e3 --lr 1e-3 &
job v4s_bs256_lr5e4 --lr 5e-4 &
wait
touch logs/bs_lr.done
