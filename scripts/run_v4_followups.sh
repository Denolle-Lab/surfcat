#!/bin/bash
# After v4_eqclass_gaussian finishes: dev threshold sweep, then the eq-like su flagging.
cd ~/surfcat
P=~/miniconda3/envs/seisbench-310/bin/python
while pgrep -f "train.py --run v4_eqclass_gaussian" > /dev/null; do sleep 20; done
$P scripts/su_threshold_sweep.py --runs v4_eqclass_gaussian --thresholds 0.01 0.02 0.03 0.05 0.07 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.7 0.8 0.9 > logs/threshold_sweep_dev_v4.log 2>&1
$P scripts/su_eq_like.py --run v4_eqclass_gaussian > logs/eq_like_v4.log 2>&1
echo done > logs/v4_followups.done
