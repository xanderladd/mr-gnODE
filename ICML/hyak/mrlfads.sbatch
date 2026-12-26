#!/usr/bin/env bash
# MR-LFADS on IRCB-26: one (task, seed) per array index. 5 tasks x 3 seeds = indices 0-14 (task = i % 5, restart r = i / 5, config seed 42 + r; r 0 = the authors' seed).
#   sbatch --array=0-14 ICML/hyak/mrlfads.sbatch                         (stf L40s, 24 h)
#   sbatch -A stf-ckpt -p ckpt --array=0-14 ICML/hyak/mrlfads.sbatch     (preemptible; resumes from last.ckpt)
# EPOCHS (default 350, the authors' recipe) can be set with --export=ALL,EPOCHS=2 for a smoke test.
#SBATCH -J mrlfads
#SBATCH -A stf
#SBATCH -p gpu-l40
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=z3005,z3006   # P100s: too old for torch.compile (triton)
#SBATCH -o /gscratch/stf/aladd38/mrgnode/slurm/%x-%A_%a.out
set -uo pipefail
source /gscratch/stf/aladd38/mrgnode/mr-gnODE/ICML/hyak/env.sh
TASKS=(delayed_memory cts_dm_1 cts_ctxt_dm_1 cts_dly_go cts_dms)
CFGS=(delayed_memory cognitive_task_suite_dm_1_network_1 cognitive_task_suite_ctxt_dm_1_network_1 \
      cognitive_task_suite_dly_go_network_1 cognitive_task_suite_dms_network_1)
i=${SLURM_ARRAY_TASK_ID:-0}; k=$((i % 5)); s=$((i / 5))
NAME=${PREFIX:-mrlfads}_${TASKS[$k]}_s$s
echo "[job $SLURM_JOB_ID.$i] $(hostname) $(date) :: ${TASKS[$k]} seed $s -> $MRG_ROOT/runs/mrlfads/$NAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $REPO/ICML/mrlfads_bench
EXTRA=""; [ $k -eq 0 ] && EXTRA="--skip-bad-grads"   # delayed_memory diverges without it (2 of 3 restarts); see run_mrlfads.py
$PY run_mrlfads.py --cfg ${CFGS[$k]} --name $NAME --seed $((42 + s)) --epochs ${EPOCHS:-350} $EXTRA && \
  $PY export_ircb.py $MRG_ROOT/runs/mrlfads/$NAME
rc=$?; echo "[job] exit $rc at $(date)"; exit $rc   # pass failures on to Slurm
