#!/usr/bin/env bash
# One-time setup on Hyak for OUR model (MR-gnODE) on IRCB. Run after setup_mrlfads.sh (reuses its IRCB-26 clone and data).
#   bash ICML/hyak/setup_ours.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
OURS=$SCR/envs/ours/bin/python
[ -x $OURS ] || uv venv --python 3.11 $SCR/envs/ours
# versions as on the Windows machine (torch 2.6, numpy 1.26, scipy 1.16, h5py 3.14)
uv pip install --python $OURS "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
uv pip install --python $OURS "numpy==1.26.4" "scipy>=1.13" "h5py>=3.10" matplotlib
# IRCB gaussian tasks -> our format (MRG_ROOT/data/synth/ircb_<task>.npz), keeping IRCB's splits and held-out neurons
cd $REPO/ICML
for t in delayed_memory cts_dm_1 cts_ctxt_dm_1 cts_dly_go cts_dms; do
  [ -f $MRG_ROOT/data/synth/ircb_$t.npz ] || $OURS ircb_convert.py $t
done
echo "setup_ours done"
