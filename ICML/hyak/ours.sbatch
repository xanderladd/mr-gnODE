#!/usr/bin/env bash
# Our model on IRCB, one GPU per array task, several small fits in parallel on it.
#   sbatch --array=0-3 --export=ALL,GRID=ircb_v2 ICML/hyak/ours.sbatch         (100 fits, ~5 h)
#   sbatch --array=0-3 --export=ALL,GRID=ircb_v2_long ICML/hyak/ours.sbatch    (50 fits, 350 epochs each, ~15 h)
# Re-submitting skips finished fits (metrics.json present); unfinished ones restart from scratch.
#SBATCH -A stf
#SBATCH -p gpu-l40
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 24:00:00
#SBATCH --requeue
#SBATCH -o /gscratch/stf/aladd38/mrgnode/slurm/ours_%x_%A_%a.out
set -euo pipefail
source /gscratch/stf/aladd38/mrgnode/mr-gnODE/ICML/hyak/env.sh
OURS=$SCR/envs/ours/bin/python
N=${SLURM_ARRAY_TASK_COUNT:-4}
export OMP_NUM_THREADS=2
cd $REPO/ICML
$OURS sweep.py ${GRID:?set GRID} --jobs ${JOBS:-6} --shard ${SLURM_ARRAY_TASK_ID}/$N
