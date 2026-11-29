#!/bin/bash
cd "$(dirname "$0")"
( for seed in 19 20 21; do for arch in hier flat; do python3 train_distill.py --arch $arch --protocol released --seed $seed; done; done
  for seed in 19 20 21; do for arch in hier flat; do python3 train_distill.py --arch $arch --protocol large --seed $seed; done; done
  for seed in 19 20 21; do python3 train_flow.py --objective tb --seed $seed --steps 2000 --batch 8 | grep -E "flow_|step (0|500|1000|1500|1999) "; done ) > queueA.log 2>&1 &
( for seed in 19 20 21; do python3 train_flow.py --objective db --seed $seed --steps 2000 --batch 8 | grep -E "flow_|step (0|500|1000|1500|1999) "; done ) > queueB.log 2>&1 &
wait
echo ALL DONE
