#!/bin/bash
# 2026-12-24 overnight IRCB chain: delayed-memory reruns (1 job: 2 jobs spill GPU memory, ~6x slower), score DM,
# then the 3 other cognitive-suite tasks (3 jobs), score them. Logs in runs/.
cd /c/Users/xander/code/mr-gnODE/ICML; export PYTHONIOENCODING=utf-8
PY=/c/Users/xander/code/multi_region_env/Scripts/python.exe; R=/d/mr-gnODE/ICML/runs
while ! grep -q "SWEEP DONE" $R/ircb_log.txt; do sleep 60; done; sleep 60
$PY sweep.py ircb --jobs 1 > $R/ircb_log2.txt 2>&1
$PY -W ignore ircb_eval.py delayed_memory > $R/ircb_eval_dm_log.txt 2>&1
$PY sweep.py ircb_cts3 --jobs 3 > $R/ircb_cts3_log.txt 2>&1
$PY -W ignore ircb_eval.py cts_ctxt_dm_1 cts_dly_go cts_dms > $R/ircb_eval_cts3_log.txt 2>&1
echo CHAIN DONE
