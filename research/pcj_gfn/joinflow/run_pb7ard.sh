#!/bin/bash
# one stage (at most 110 minutes) of the backward-policy runs on 7ARD: both seeds of "orders" until finished, then both seeds of "learned"
cd "$(dirname "$0")"
pb=orders; [ -f results_pb7ard/7ARD_pb_orders_s22.json ] && [ -f results_pb7ard/7ARD_pb_orders_s23.json ] && pb=learned
for s in 22 23; do [ -f results_pb7ard/7ARD_pb_${pb}_s$s.json ] || python3 -W ignore joinflow_pb7ard.py --pb $pb --seed $s --stage-minutes 110 >> log_pb7ard.txt 2>&1 & done; wait
tail -4 log_pb7ard.txt
