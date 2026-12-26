#!/usr/bin/env bash
# Score our IRCB fits with IRCB's official evaluator and copy the summaries into the repo (ICML/results/ircb/).
#   bash ICML/hyak/collect_ours.sh         (run on a GPU or CPU node; ~1 min per fit the first time, cached after)
set -euo pipefail
source "$(dirname "$0")/env.sh"
OURS=$SCR/envs/ours/bin/python
cd $REPO/ICML; mkdir -p results/ircb
T="delayed_memory cts_dm_1 cts_ctxt_dm_1 cts_dly_go cts_dms"
$OURS ircb_eval.py $T --prefix ircb_v2 --suffix _h128 --seeds 5      # FROZEN_RULE v2 (5 restarts)
$OURS ircb_eval.py $T --prefix ircb_v2 --suffix _h128 --seeds 10     # 10-restart variant
$OURS ircb_eval.py $T --prefix ircb_v2_long --suffix _h128_long      # 350-epoch variant
cp $MRG_ROOT/runs/ircb_eval_*_ircb_v2*.json results/ircb/
ls results/ircb
