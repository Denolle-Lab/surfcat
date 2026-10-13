#!/bin/bash
# waits for run_clean.sh (logs/clean.done) and the old-run scoring, then scores the cleaned runs and
# writes data/qc/clean_compare/summary.csv for all runs; marker logs/clean_compare.done
source ~/miniconda3/etc/profile.d/conda.sh; conda activate seisbench-310
cd ~/surfcat
while [ ! -f logs/clean.done ] || pgrep -f "[s]u_clean_compare.py score v4_scratch" >/dev/null; do sleep 60; done
python scripts/su_clean_compare.py score v4c_s0 v4c_s1 v3c_s0 v3c_s1 > logs/clean_compare_new.log 2>&1
python scripts/su_clean_compare.py summary v4_scratch_eqclass_gaussian v4s_s1 v3_scratch_eqpeak01_gaussian v3s_s1 v4_eqclass_gaussian v4c_s0 v4c_s1 v3c_s0 v3c_s1 > logs/clean_compare_summary.log 2>&1
touch logs/clean_compare.done
