#!/bin/bash
cd "$(dirname "$0")"
python3 decoys_7arc.py 0 >> log0.txt 2>&1 &
python3 decoys_7arc.py 1 >> log1.txt 2>&1 &
wait
