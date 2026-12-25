"""Train the official MR-LFADS (golub-lab/MR-LFADS @ 3f74048) on one IRCB-26 dataset.

  <mrlfads env python> run_mrlfads.py --cfg delayed_memory --name dm_s0 [--seed 0] [--epochs 350] [--set key=value ...]

--cfg picks a config folder under mrlfads_bench/configs (delayed_memory = the authors' example; the cognitive-task
configs come from make_config.py). Outputs go to $MRG_ROOT/runs/mrlfads/<name> (MRG_ROOT default D:/mr-gnODE/ICML).
Linux: torch.compile on (model.do_compile=true), as the authors run it. Windows: compile off (no Triton).
Resumable: if <out>/lightning_checkpoints/last.ckpt exists (preempted job), training resumes from it.
Writes <out>/TRAIN_DONE when training finishes.
"""
import os, sys, argparse, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("MRG_ROOT", "D:/mr-gnODE/ICML"))
EXT = ROOT / "external" / "MR-LFADS"
sys.path.insert(0, str(EXT))
import torch
WIN = os.name == "nt"
if WIN:
    torch.compile = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)   # no dynamo on Windows
from mrlfads.run import run

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", default="delayed_memory")
ap.add_argument("--name", required=True)
ap.add_argument("--seed", type=int, default=None, help="overrides the config seed (42)")
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--set", nargs="*", default=[])
a = ap.parse_args()

out = ROOT / "runs" / "mrlfads" / a.name
out.mkdir(parents=True, exist_ok=True)
if (out / "TRAIN_DONE").exists():
    print("already done:", out); sys.exit(0)
os.chdir(out)
ov = {"model.do_compile": "false" if WIN else "true"}
if a.epochs:
    ov["trainer.max_epochs"] = a.epochs
if a.seed is not None:
    ov["seed"] = a.seed
for kv in a.set:
    k, v = kv.split("=", 1); ov[k] = v
last = out / "lightning_checkpoints" / "last.ckpt"
t0 = time.time()
if last.exists():
    print("resuming from", last, flush=True)
    res = run(config_path=str(out / "configs" / "main.yaml"), train=True, overrides=ov, checkpoint_dir=str(out),
              checkpoint_override="last.ckpt", copy_files=False)
else:
    res = run(config_path=str(HERE / "configs" / a.cfg / "main.yaml"), train=True, overrides=ov)
print("TRAIN DONE", round((time.time() - t0) / 60, 1), "min", res, flush=True)
(out / "TRAIN_DONE").write_text(f"{time.ctime()} {res}\n")
