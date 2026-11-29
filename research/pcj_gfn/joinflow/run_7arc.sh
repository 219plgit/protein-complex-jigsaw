#!/bin/bash
cd "$(dirname "$0")"
for s in 22 23; do python3 -W ignore joinflow.py --problem 7ARC --minutes 75 --seed $s >> log_7arc.txt 2>&1 & done; wait; tail -2 log_7arc.txt
