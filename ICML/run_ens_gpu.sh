#!/bin/bash
# 2026-12-24: random-network ensemble (frozen toy procedure), capacity fix, true-network reliance of the new nets.
cd /c/Users/xander/code/mr-gnODE/ICML; export PYTHONIOENCODING=utf-8
PY=/c/Users/xander/code/multi_region_env/Scripts/python.exe; R=/d/mr-gnODE/ICML/runs; L=/d/mr-gnODE/ICML/ceilings/logs
$PY sweep.py ens --jobs 3 > $R/ens_log.txt 2>&1 &
$PY sweep.py fix --jobs 1 > $R/fix_log.txt 2>&1 &
for n in $($PY ens.py names); do
  case $n in *_chain|*_comm) [ -f $L/frz_${n}_known_s0.txt ] && grep -q RESULT $L/frz_${n}_known_s0.txt || \
      $PY truth_class.py $n --inputs known --init gt --freeze > $L/frz_${n}_known_s0.txt 2>&1; echo "truth $n done" >> $R/ens_truth_log.txt;; esac
done
wait
echo GPU DONE >> $R/ens_truth_log.txt
