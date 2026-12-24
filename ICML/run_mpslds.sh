#!/bin/bash
# mp-srSLDS baseline: every toy net and IRCB task as its own single-threaded CPU process (2026-12-24)
cd /c/Users/xander/code/mr-gnODE/ICML
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
P=/d/mr-gnODE/ICML/envs/ssm/Scripts/python.exe; L=/d/mr-gnODE/ICML/runs/mpslds_logs
for n in mrnn_common mrnn_nocomm mrnn_chain mrnn_comm relay_n05; do $P mp_srslds.py toy $n > $L/toy_$n.txt 2>&1 & done
for t in cts_dm_1 cts_ctxt_dm_1 cts_dly_go cts_dms delayed_memory; do $P mp_srslds.py ircb $t > $L/ircb_$t.txt 2>&1 & done
wait; echo MPSLDS DONE
