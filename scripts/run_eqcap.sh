#!/bin/bash
# v2 -> v4 retrain with the EqOverlay noise cap (config/su_picker_augment_eqcap.yaml).
# Same recipe as v2_eq_gaussian (scratch) and v4_eqclass_gaussian (FT, lr 3e-4, --eq-class).
set -e
source ~/miniconda3/etc/profile.d/conda.sh; conda activate seisbench-310
cd ~/surfcat
AUG=config/su_picker_augment_eqcap.yaml
python -m surfcat.pick.train --run v2cap_eq_gaussian --augment-config $AUG > logs/train_v2cap_eq_gaussian.log 2>&1
python -m surfcat.pick.train --run v4cap_eqclass_gaussian --augment-config $AUG --init v2cap_eq_gaussian/best \
    --lr 3e-4 --eq-class > logs/train_v4cap_eqclass_gaussian.log 2>&1
touch logs/eqcap.done
