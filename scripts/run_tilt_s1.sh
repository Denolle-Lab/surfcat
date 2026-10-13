#!/bin/bash
# Seed 1 of the spectral-tilt run (2026-10-07), so tilt vs v4 can be judged against seed noise (~3 pts).
source ~/miniconda3/etc/profile.d/conda.sh; conda activate seisbench-310
cd ~/surfcat
python -m surfcat.pick.train --run v4s_tilt_s1 --eq-class --workers 15 --seed 1 --augment-config config/su_picker_augment_hf.yaml > logs/train_v4s_tilt_s1.log 2>&1 \
  && python scripts/su_v4_veto_sweep.py v4s_tilt_s1 > logs/sweep_v4s_tilt_s1.log 2>&1
touch logs/tilt_s1.done
