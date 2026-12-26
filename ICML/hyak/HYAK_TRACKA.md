# Hyak handoff 2: Track A (match or beat MR-LFADS on IRCB)

Follows HYAK_MRLFADS.md (same clone, same `env.sh`, same scratch). Goal: a side-by-side IRCB table, MR-LFADS vs our model
(MR-gnODE), on the 5 gaussian tasks: delayed_memory and cognitive_task_suite {dm_1, ctxt_dm_1, dly_go, dms} network_1.

## Approved

1. **Finish MR-LFADS** (HYAK_MRLFADS.md): all 15 array jobs (5 tasks x 3 restarts, 350 epochs) to TRAIN_DONE, exported,
   `collect.py` -> `ICML/results/mrlfads_ircb.json`. Resubmit on `ckpt` until every run has TRAIN_DONE.
2. **Set up our model**: `git pull` (branch ICML), then `bash ICML/hyak/setup_ours.sh` (uv venv `$SCR/envs/ours`,
   torch 2.6 cu124; converts the 5 IRCB tasks to `$MRG_ROOT/data/synth/ircb_<task>.npz`).
3. **Smoke test**: on an interactive GPU node,
   `cd $REPO/ICML && $SCR/envs/ours/bin/python train.py --name smoke_ours --data ircb_cts_dm_1 --seed 0 --vi 1 --u_inf 4 --no_task_inp --u_prior ar1 --ic_bins 20 --msg lin --comm_dim 4 --u_enc closed --msg_delay -1 --u_shared 0 --hidden 128 --epochs 3 --kl_warm 0`
   Report seconds per epoch. Delete `$MRG_ROOT/runs/smoke_ours` afterwards.
4. **Our runs** (both grids are defined in `ICML/sweep.py`; nothing to edit):
   - `sbatch --array=0-3 --export=ALL,GRID=ircb_v2 ICML/hyak/ours.sbatch` : 100 fits (5 tasks x 2 arms x 10 restarts).
   - `sbatch --array=0-3 --export=ALL,GRID=ircb_v2_long ICML/hyak/ours.sbatch` : 50 fits, 350 epochs each.
   Each array task runs `JOBS=6` fits at once on one L40. If GPU memory runs out, resubmit with `JOBS=3`.
   Resubmitting skips finished fits.
5. **Score**: `bash ICML/hyak/collect_ours.sh` (IRCB's official evaluator via `ircb_eval.py`). Writes
   `ICML/results/ircb/ircb_eval_<task>_h128_ircb_v2_n5.json` (the frozen rule), `..._n10.json` (10 restarts) and
   `ircb_eval_<task>_h128_long_ircb_v2_long.json` (350 epochs).
6. **Push** results and any minimal Linux fixes to branch `icml-hyak-mrlfads` (same branch as before).

## How to read our score files

Each file has one entry per arm (`closed_sh0_h128` = messages only, `closedsc_sh2_h128` = messages + shared input) with
every restart's test -ELBO (`nelbo`) and IRCB scores in two exports: `m` (emitted messages, with pathway weights, so it
has the dynamic effectome) and `e` (received messages, same timing convention as our MR-LFADS export). `occam.pick` is
the arm the frozen rule keeps; `occam.best_run` / `occam.best_scores` is the one restart the rule reports
(FROZEN_RULE.md v2: lowest test -ELBO in the kept arm). Report that restart, and the range over the kept arm's restarts.

## Needs the user's OK

- Any change to grids, hyperparameters, epochs, restarts or the selection rule.
- More than ~20 GPUs at once.
- Running MR-LFADS on anything other than the 5 IRCB tasks.

## Report

- After step 3: seconds per epoch, projected wall time for both grids.
- Every 1-2 h while running: fits done / total per grid, failures (with the log tail from `$MRG_ROOT/runs/<grid>_logs/`), ETA.
- At the end, per task: MR-LFADS (each restart and mean) and ours (rule-v2 restart, its arm, and the kept arm's range;
  also the 10-restart and 350-epoch variants) on activity R², communication fidelity, communication specificity,
  norm effectome Pearson, dynamic effectome Pearson.
