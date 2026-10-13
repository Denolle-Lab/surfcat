#!/bin/bash
# Marine 2026-10-07 item 1: split train-vs-dev loss gap by augmentation step.
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate seisbench-310
cd ~/surfcat
python scripts/su_aug_loss_ablation.py v4_scratch_eqclass_gaussian v3_scratch_eqpeak01_gaussian v2_eq_gaussian --n 3000 --passes 2 > logs/aug_loss.log 2>&1
touch logs/aug_loss.done
