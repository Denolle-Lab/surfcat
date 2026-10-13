#!/bin/bash
# Marine 2026-10-07 items 4-5: retrain v4 (scratch, eq-class) with time-stretch, 2 seeds; then
# finish the bs256 lr test and the per-band dev eval. Waits for the loss ablation to free the GPU.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate seisbench-310
cd ~/surfcat
until [ -f logs/aug_loss.done ]; do sleep 60; done
job() {
    name=$1; shift
    python -m surfcat.pick.train --run $name --eq-class --workers 12 "$@" > logs/train_$name.log 2>&1 || { echo "FAIL $name"; return; }
    python scripts/su_v4_veto_sweep.py $name > logs/sweep_$name.log 2>&1
}
job v4s_stretch --seed 0 --augment-config config/su_picker_augment_stretch.yaml &
job v4s_stretch_s1 --seed 1 --augment-config config/su_picker_augment_stretch.yaml &
until [ -f logs/bs_lr.done ] || ! pgrep -f "[r]un v4s_bs256_lr1e3" >/dev/null; do sleep 60; done
job v4s_bs256_lr5e4 --seed 0 --batch-size 256 --lr 5e-4 &
wait
python scripts/su_hf_eval.py v4s_tilt v4s_hfos v4s_tilt_hfos v4s_tilt_s1 v4s_stretch v4s_stretch_s1 > logs/hf_eval_stretch.log 2>&1
touch logs/stretch.done
