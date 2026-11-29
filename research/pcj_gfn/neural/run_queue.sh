#!/bin/bash
# runs every job of queue.tsv that has no result yet, two at a time; safe to start again after an interruption
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1
one() { out="$1"; shift; [ -f "results/$out.json" ] && exit 0; echo "$(date +%H:%M) start $out" >> queue.log
  python3 -u $@ 2>&1 | grep --line-buffered -E "^(recursive_|flow_|distill_)|resumed|Traceback|Error" >> queue.log; }
export -f one
tr '\t' ' ' < queue.tsv | xargs -P 2 -L 1 bash -c 'one $0 $@'
echo "QUEUE DONE $(ls results/*.json | wc -l) results"
