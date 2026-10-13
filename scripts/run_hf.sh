#!/bin/bash
# Marine item 3 (2026-10-07): high-frequency augmentation. v4 scratch recipe (no EMA), seed 0:
# spectral tilt only, oversampling of >8 Hz traces x3 only, and both. Waits for the EMA runs to free the GPU.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate seisbench-310
cd ~/surfcat
while [ ! -f logs/ema.done ]; do sleep 60; done
job() {
    name=$1; shift
    python -m surfcat.pick.train --run $name --eq-class --workers 15 --seed 0 "$@" > logs/train_$name.log 2>&1 || { echo "FAIL $name"; return; }
    python scripts/su_v4_veto_sweep.py $name > logs/sweep_$name.log 2>&1
    echo "done $name"
}
export -f job
HF=config/su_picker_augment_hf.yaml
printf '%s\n' "v4s_tilt --augment-config $HF" "v4s_hfos --hf-oversample 3" "v4s_tilt_hfos --augment-config $HF --hf-oversample 3" \
  | xargs -P 3 -L 1 bash -c 'job "$@"' _
touch logs/hf.done
