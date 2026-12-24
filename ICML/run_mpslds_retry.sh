#!/bin/bash
# rerun the mp-srSLDS jobs that hit MemoryError when all 10 started together (2026-12-24): two staggered waves
cd /c/Users/xander/code/mr-gnODE/ICML
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
P=/d/mr-gnODE/ICML/envs/ssm/Scripts/python.exe; L=/d/mr-gnODE/ICML/runs/mpslds_logs
for n in mrnn_common mrnn_chain; do $P mp_srslds.py toy $n > $L/toy_$n.txt 2>&1 & sleep 90; done
$P mp_srslds.py ircb cts_dm_1 > $L/ircb_cts_dm_1.txt 2>&1 &
wait
for t in cts_dms cts_dly_go; do $P mp_srslds.py ircb $t > $L/ircb_$t.txt 2>&1 & sleep 120; done
wait; echo RETRY DONE
