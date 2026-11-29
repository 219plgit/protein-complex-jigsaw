#!/bin/bash
# the largest, densest network again with 100 minutes of training instead of 15 (as on 7ARC)
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1
for b in 1 3; do python3 -W ignore sweep.py --kind gfn --n 16 --dens 2 --beta $b --g 0 --minutes 100 --outdir results_long >> long.log 2>&1 & done; wait
echo "LONG DONE"; ls results_long
