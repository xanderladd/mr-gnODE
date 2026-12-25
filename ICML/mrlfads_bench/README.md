# MR-LFADS replication on IRCB-26

- Official code: https://github.com/golub-lab/MR-LFADS (cloned to `D:/mr-gnODE/ICML/external/MR-LFADS`, commit 3f74048).
- Benchmark data: IRCB-26, https://huggingface.co/datasets/ircb/IRCB-26 (Gaussian subset in `D:/mr-gnODE/ICML/data/ircb`:
  delayed_memory, relay_decision, cognitive_task_suite {dm_1, dly_go, dms, ctxt_dm_1}/network_1).
  Evaluator: https://github.com/team-ircb/IRCB-26 (cloned to `D:/mr-gnODE/ICML/external/IRCB-26`; `src.evaluation`).
- Env: `D:/mr-gnODE/ICML/envs/mrlfads` (uv, Python 3.11, torch 2.1.2+cu121, lightning 2.1.4, as the authors pin).
- `run_mrlfads.py`: trains with the authors' pipeline (resumes from `last.ckpt`); `torch.compile` on Linux, off on Windows (no dynamo).
- `export_ircb.py`: scores a trained run with IRCB's official evaluator -> `<run>/ircb_scores.json`; `collect.py` -> `ICML/results/mrlfads_ircb.json`.
- Hyak: `ICML/hyak/HYAK_MRLFADS.md` (setup, smoke test, 5 tasks x 3 restarts array job). Paths come from `MRG_ROOT`.
- `make_config.py`: config for any IRCB dataset from the authors' delayed-memory example; dims per paper Table S1.

Speed on the local RTX 2070 (eager, no compile): delayed_memory 4.4 min/epoch, cognitive task (4x64) ~6 min/epoch,
so the 350-epoch recipe is ~1-1.5 days per fit -> run on Hyak (Linux, torch.compile).
