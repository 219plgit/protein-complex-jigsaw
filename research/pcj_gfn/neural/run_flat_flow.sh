#!/bin/bash
cd "$(dirname "$0")"
# start when the trajectory-balance queue has finished (three result lines), so that only two processes run at once
until [ "$(grep -c '^flow_tb_' queueA.log)" -ge 3 ]; do sleep 20; done
( for seed in 19 20; do python3 train_flow_v2.py --arch flat --objective db --seed $seed --steps 600 --batch 4 | grep -E "flow_|step (0|300|599) |Traceback|Error"; done ) > queueC.log 2>&1 &
until [ "$(grep -c '^flow_db_' queueB.log)" -ge 3 ]; do sleep 20; done
( python3 train_flow_v2.py --arch flat --objective db --seed 21 --steps 600 --batch 4 | grep -E "flow_|step (0|300|599) |Traceback|Error" ) > queueD.log 2>&1 &
wait
echo FLAT FLOW DONE
