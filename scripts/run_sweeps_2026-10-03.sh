#!/bin/bash
cd ~/surfcat
P=~/miniconda3/envs/seisbench-310/bin/python
$P scripts/su_threshold_sweep.py --runs v3_ft_eqpeak01_gaussian --thresholds 0.01 0.02 0.03 0.05 0.07 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.6 0.7 0.8 0.9 > logs/threshold_sweep_dev_v3_w01.log 2>&1
$P scripts/su_phasenet_baseline.py --weights original stead instance scedc ethz volpick jma_wc v7 > logs/phasenet_baseline_dev.log 2>&1
echo done > logs/sweeps_2026-10-03.done
