#!/bin/bash
# Real fix for the noisy v4 dev loss (2026-10-07): EMA weights + lr warmup + grad clipping, seeds 0 and 1, from scratch.
# Same recipe as v4_scratch_eqclass_gaussian / v4s_s1 otherwise; each run is followed by its veto sweep.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate seisbench-310
cd ~/surfcat
job() {
    name=$1; shift
    python -m surfcat.pick.train --run $name --eq-class --workers 15 --ema 0.999 --warmup-epochs 3 --clip-grad 1.0 "$@" > logs/train_$name.log 2>&1 || { echo "FAIL $name"; return; }
    python scripts/su_v4_veto_sweep.py $name > logs/sweep_$name.log 2>&1
    echo "done $name"
}
export -f job
printf '%s\n' "v4s_ema_s0 --seed 0" "v4s_ema_s1 --seed 1" | xargs -P 2 -L 1 bash -c 'job "$@"' _
touch logs/ema.done
