#!/bin/bash
# Wait for year_pick.py to finish every day, then associate (real + 5 nulls), locate,
# station corrections, relocate with corrections. YEAR from env.
set -e
cd "$(dirname "$0")/.."
A=~/miniconda3/envs/assoc/bin/python
S=~/miniconda3/envs/surface/bin/python
N=$(( $(date -d "$((YEAR+1))-01-01" +%j) == 1 ? $(date -d "$YEAR-12-31" +%j) : 365 ))
until [ "$(ls data/year/$YEAR/picks/*.csv 2>/dev/null | wc -l)" -ge "$N" ]; do sleep 120; done
for k in real null1 null2 null3 null4 null5; do NPROC=40 $A scripts/year_assoc.py assoc $k; done
rm -f data/year/$YEAR/stacorr.csv
for k in real null1 null2 null3 null4 null5; do NPROC=40 $S scripts/year_assoc.py locate $k; done
$S scripts/year_assoc.py stacorr
for k in real null1 null2 null3 null4 null5; do NPROC=40 $S scripts/year_assoc.py locate $k; done
echo ALL DONE
