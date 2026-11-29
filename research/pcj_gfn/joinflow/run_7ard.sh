#!/bin/bash
cd "$(dirname "$0")"
for s in 22 23; do python3 -W ignore joinflow.py --problem 7ARD --minutes 105 --seed $s --eval 4000 --batch 32 >> log_7ard.txt 2>&1 & done; wait; tail -2 log_7ard.txt
