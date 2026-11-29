#!/bin/bash
# three backward policies and the forward policy without the weight prior, two seeds each, 25 minutes per run, two runs at a time
cd "$(dirname "$0")"
for cfg in "--pb parts" "--pb orders" "--pb learned" "--pb parts --no-prior"; do
  for s in 22 23; do python3 -W ignore joinflow_pb.py $cfg --seed $s --minutes 25 >> log_pb.txt 2>&1 & done; wait
done
grep DONE log_pb.txt
