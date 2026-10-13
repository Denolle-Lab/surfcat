#!/bin/bash
# GPU is full during run_diag.sh; score clean train loss once it is done.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate seisbench-310
cd ~/surfcat
while [ ! -f logs/diag.done ]; do sleep 60; done
python scripts/su_clean_train_loss.py v2_eq_gaussian v3_scratch_eqpeak01_gaussian v4_scratch_eqclass_gaussian \
    v4s_bs128 v4s_bs256 v4s_do01 v4s_do02 v4s_s1 v3s_ep200 v3s_s1 > logs/clean_loss.log 2>&1
touch logs/clean_loss.done
