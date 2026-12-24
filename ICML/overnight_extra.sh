#!/bin/bash
# 2026-12-24: price test beside cts3 (small models), then delayed memory at d 128 after cts3.
cd /c/Users/xander/code/mr-gnODE/ICML; export PYTHONIOENCODING=utf-8
PY=/c/Users/xander/code/multi_region_env/Scripts/python.exe; R=/d/mr-gnODE/ICML/runs
while [ ! -f $R/ircb_cts3_log.txt ]; do sleep 60; done; sleep 180
nvidia-smi --query-gpu=memory.used --format=csv
$PY sweep.py price --jobs 1 > $R/price_log.txt 2>&1 &
while ! grep -q "SWEEP DONE" $R/ircb_cts3_log.txt; do sleep 60; done
$PY sweep.py ircb_dm128 --jobs 1 > $R/ircb_dm128_log.txt 2>&1
wait
echo EXTRA DONE
