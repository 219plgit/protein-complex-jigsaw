#!/bin/bash
cd "$(dirname "$0")"
( for seed in 19 21; do python3 -u train_recursive.py --mode flow --seed $seed --steps 1500 --batch 4 2>&1 | grep --line-buffered -E "recursive_|step (0|250|500|750|1000|1250|1499) |Traceback|Error"; done ) > queueE.log 2>&1 &
( for seed in 19 20 21; do python3 -u train_recursive.py --mode distill --seed $seed --steps 3000 2>&1 | grep --line-buffered -E "recursive_|Traceback|Error"; done
  python3 -u train_recursive.py --mode flow --seed 20 --steps 1500 --batch 4 2>&1 | grep --line-buffered -E "recursive_|step (0|250|500|750|1000|1250|1499) |Traceback|Error" ) > queueF.log 2>&1 &
wait
echo RECURSIVE DONE
