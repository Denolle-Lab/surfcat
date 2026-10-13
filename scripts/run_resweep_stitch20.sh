#!/bin/bash
# Re-run every dev threshold sweep with the 20 s / 10 s stitching (old 60 s results kept as *_grid60.csv).
set -e
source ~/miniconda3/etc/profile.d/conda.sh; conda activate seisbench-310
cd ~/surfcat
TH="0.01 0.02 0.03 0.05 0.07 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.85 0.9 0.95"
python scripts/su_threshold_sweep.py --runs v1_gaussian v1_triangle v2_eq_gaussian v2_eq_triangle \
    v3_ft_eqpeak01_gaussian v3_ft_eqpeak03_gaussian v4_eqclass_gaussian --thresholds $TH
python scripts/su_v4_veto_sweep.py
python scripts/su_phasenet_baseline.py --weights instance ethz volpick scedc jma_wc original v7 stead
touch logs/resweep_stitch20.done
