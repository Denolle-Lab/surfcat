#!/bin/bash
# Second seed (seed 1) of v3 w0.1 and v4, same recipes and v2 init as seed 0; then dev sweeps.
set -e
source ~/miniconda3/etc/profile.d/conda.sh; conda activate seisbench-310
cd ~/surfcat
python -m surfcat.pick.train --run v3_ft_eqpeak01_gaussian_s1 --init v2_eq_gaussian/best --lr 3e-4 \
    --eq-peak-weight 0.1 --eq-peak-warmup 5 --epochs 40 --seed 1 > logs/train_v3_ft_eqpeak01_gaussian_s1.log 2>&1
python -m surfcat.pick.train --run v4_eqclass_gaussian_s1 --init v2_eq_gaussian/best --lr 3e-4 \
    --eq-class --epochs 40 --seed 1 > logs/train_v4_eqclass_gaussian_s1.log 2>&1
TH="0.01 0.02 0.03 0.05 0.07 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.85 0.9 0.95"
python scripts/su_threshold_sweep.py --runs v3_ft_eqpeak01_gaussian_s1 --thresholds $TH
python scripts/su_v4_veto_sweep.py v4_eqclass_gaussian_s1
touch logs/seed1.done
