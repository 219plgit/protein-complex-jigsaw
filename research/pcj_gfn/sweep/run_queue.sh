#!/bin/bash
# runs every job of queue.txt that has no result yet, two at a time; safe to start again after an interruption
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1
xargs -P 2 -L 1 sh -c 'python3 -W ignore sweep.py "$@" >> queue.log 2>&1' _ < queue.txt
echo "QUEUE DONE $(ls results/*.json | wc -l) results"
