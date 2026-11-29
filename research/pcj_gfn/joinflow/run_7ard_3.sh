#!/bin/bash
cd "$(dirname "$0")"
python3 -W ignore joinflow.py --problem 7ARD --minutes 213 --seed 23 --eval 4000 --batch 32 >> log_7ard.txt 2>&1 &
python3 -W ignore joinflow.py --problem 7ARD --minutes 108 --seed 23 --eval 4000 --batch 32 --equal --tag _equal >> log_7ard_equal.txt 2>&1 &
wait; tail -n 1 log_7ard.txt log_7ard_equal.txt
