#!/bin/bash
# v3 (eq peak loss w0.1) and v4 (eq class) trained FROM SCRATCH, seed 0, same default recipe as v2
# (lr 1e-3, default epochs/patience) -> fair comparison with v2_eq_gaussian (also scratch, seed 0). Then dev sweeps.
set -e
source ~/miniconda3/etc/profile.d/conda.sh; conda activate seisbench-310
cd ~/surfcat
python -m surfcat.pick.train --run v3_scratch_eqpeak01_gaussian \
    --eq-peak-weight 0.1 --eq-peak-warmup 5 --seed 0 > logs/train_v3_scratch_eqpeak01_gaussian.log 2>&1
python -m surfcat.pick.train --run v4_scratch_eqclass_gaussian \
    --eq-class --seed 0 > logs/train_v4_scratch_eqclass_gaussian.log 2>&1
TH="0.01 0.02 0.03 0.05 0.07 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.85 0.9 0.95"
python scripts/su_threshold_sweep.py --runs v3_scratch_eqpeak01_gaussian --thresholds $TH
python scripts/su_v4_veto_sweep.py v4_scratch_eqclass_gaussian
touch logs/scratch.done
