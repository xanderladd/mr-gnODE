#!/usr/bin/env bash
# One-time setup on Hyak for the MR-LFADS head-to-head (run on a login node; ~15 min, ~3 GB).
#   bash ICML/hyak/setup_mrlfads.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p $MRG_ROOT/external $MRG_ROOT/data/ircb $MRG_ROOT/runs/mrlfads $SCR/slurm $SCR/envs
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

# official code, pinned to the commits used on Windows
[ -d $MRG_ROOT/external/MR-LFADS ] || git clone https://github.com/golub-lab/MR-LFADS.git $MRG_ROOT/external/MR-LFADS
git -C $MRG_ROOT/external/MR-LFADS checkout -q 3f74048
[ -d $MRG_ROOT/external/IRCB-26 ] || git clone https://github.com/team-ircb/IRCB-26.git $MRG_ROOT/external/IRCB-26
git -C $MRG_ROOT/external/IRCB-26 checkout -q 5eccce7
mkdir -p $MRG_ROOT/external/MR-LFADS/config
cat > $MRG_ROOT/external/MR-LFADS/config/paths.py <<EOP
homepath = "$MRG_ROOT/external/MR-LFADS"
datapath = "$MRG_ROOT/data/ircb"
resultpath = "$MRG_ROOT/runs/mrlfads"
EOP

# env: the authors' pinned versions (torch 2.1.2 cu121 wheel on Linux, lightning 2.1.4); no ray / jupyter
[ -x $PY ] || uv venv --python 3.11 $SCR/envs/mrlfads
grep -v -E '^(ray|jupyter|ipywidgets)' $MRG_ROOT/external/MR-LFADS/requirements.txt | grep -v '^#' | grep -v '^$' > $SCR/envs/req_mrlfads.txt
uv pip install --python $PY -r $SCR/envs/req_mrlfads.txt pandas ipython "setuptools<81"   # ipython: imported by the authors' callbacks (jupyter, skipped above, used to bring it); setuptools: lightning 2.1.4 imports pkg_resources, dropped from newer versions
uv pip install --python $PY --no-deps -e $MRG_ROOT/external/MR-LFADS

# IRCB-26 Gaussian datasets (Hugging Face ircb/IRCB-26, CC BY 4.0), saved unchanged
cd $MRG_ROOT/external/MR-LFADS
for t in delayed_memory cognitive_task_suite/dm_1/network_1 cognitive_task_suite/ctxt_dm_1/network_1 \
         cognitive_task_suite/dly_go/network_1 cognitive_task_suite/dms/network_1; do
  $PY tutorials/download_data.py $t --obs gaussian
done
$PY -c "import torch, pytorch_lightning as pl; print('torch', torch.__version__, 'cuda build', torch.version.cuda, '| lightning', pl.__version__)"
echo SETUP DONE
