# Source in every job and shell on Hyak (klone):  source ICML/hyak/env.sh
export SCR=/gscratch/stf/aladd38/mrgnode            # all heavy state here (home is ~10 GB)
export REPO=$SCR/mr-gnODE                           # git clone of this repo (branch icml)
export MRG_ROOT=$SCR/root                           # = D:/mr-gnODE/ICML on Windows: external/, data/ircb/, runs/
export UV_CACHE_DIR=$SCR/uv_cache UV_PYTHON_INSTALL_DIR=$SCR/uv_python
export PY=$SCR/envs/mrlfads/bin/python
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
export PATH=$HOME/.local/bin:$PATH
