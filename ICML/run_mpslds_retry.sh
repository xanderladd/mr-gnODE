#!/bin/bash
# mp-srSLDS rerun after the Gaussian rates() fix (2026-12-24): relay + 5 IRCB tasks, 3 at a time, staggered (RAM)
cd /c/Users/xander/code/mr-gnODE/ICML
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
P=/d/mr-gnODE/ICML/envs/ssm/Scripts/python.exe; L=/d/mr-gnODE/ICML/runs/mpslds_logs
$P mp_srslds.py toy relay_n05 > $L/toy_relay_n05.txt 2>&1 & sleep 120
for t in cts_dm_1 cts_ctxt_dm_1; do $P mp_srslds.py ircb $t > $L/ircb_$t.txt 2>&1 & sleep 120; done
wait
for t in cts_dly_go cts_dms delayed_memory; do $P mp_srslds.py ircb $t > $L/ircb_$t.txt 2>&1 & sleep 120; done
wait; echo RETRY DONE
