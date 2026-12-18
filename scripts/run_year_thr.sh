#!/bin/bash
# year_thr.py end to end: fetch + 4 pick shards, then GaMMA per (set, threshold), then the QX v2 compare.
cd ~/surfcat
S=~/miniconda3/envs
$S/surface/bin/python scripts/year_thr.py fetch > logs/year_thr_fetch.log 2>&1 &
for i in 0 1 2 3; do
  SHARD=$i NSHARD=4 PYTHONPATH=src $S/seisbench-310/bin/python scripts/year_thr.py pick > logs/year_thr_pick$i.log 2>&1 &
done
wait
$S/assoc/bin/python scripts/year_thr.py assoc > logs/year_thr_assoc.log 2>&1
QXCAT=v2 $S/surface/bin/python scripts/year_thr.py compare > logs/year_thr_compare.log 2>&1
echo ALL DONE >> logs/year_thr_compare.log
