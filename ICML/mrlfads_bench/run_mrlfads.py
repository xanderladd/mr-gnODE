"""Train the official MR-LFADS (golub-lab/MR-LFADS, cloned to D:/mr-gnODE/ICML/external) on one IRCB-26 dataset.

  <mrlfads env python> run_mrlfads.py --cfg delayed_memory --name dm_s0 [--epochs 350] [--set key=value ...]

--cfg picks a config folder under mrlfads_bench/configs (delayed_memory = the authors' example, unchanged except
do_compile=False, since there is no Triton on Windows). Outputs go to D:/mr-gnODE/ICML/runs/mrlfads/<name>.
"""
import os, sys, argparse, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = Path("D:/mr-gnODE/ICML/external/MR-LFADS")
sys.path.insert(0, str(EXT))
import torch
torch.compile = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)   # Windows: no dynamo; eager is identical math
from mrlfads.run import run

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", default="delayed_memory")
ap.add_argument("--name", required=True)
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--set", nargs="*", default=[])
a = ap.parse_args()

out = Path("D:/mr-gnODE/ICML/runs/mrlfads") / a.name
out.mkdir(parents=True, exist_ok=True)
os.chdir(out)
ov = {}
if a.epochs:
    ov["trainer.max_epochs"] = a.epochs
for kv in a.set:
    k, v = kv.split("=", 1); ov[k] = v
t0 = time.time()
res = run(config_path=str(HERE / "configs" / a.cfg / "main.yaml"), train=True, overrides=ov)
print("TRAIN DONE", round((time.time() - t0) / 60, 1), "min", res, flush=True)
