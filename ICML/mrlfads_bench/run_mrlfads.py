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

# Checkpoint files only, training is unchanged. Lightning 2.1.4 makes last.ckpt a symlink to the last file it saved: before the
# first numbered checkpoint that is last.ckpt itself (the real file is lost), and after a resume the first save writes through
# the link into a numbered checkpoint. So: last.ckpt is a real file every epoch, and every save is written aside, then renamed.
import lightning_fabric.plugins.io.torch_io as torch_io
from pytorch_lightning.callbacks import ModelCheckpoint
def atomic_save(checkpoint, filepath):
    tmp = f"{filepath}.tmp"
    torch.save(checkpoint, tmp); os.replace(tmp, filepath)
torch_io._atomic_save = atomic_save
ModelCheckpoint._link_checkpoint = staticmethod(lambda trainer, filepath, linkpath: trainer.save_checkpoint(linkpath))

# The authors skip a batch whose loss is NaN (model.py: "Allowing algorithm to not error out", return None). That leaves no gradients,
# and their torch 2.1.2 raises on clipping an empty list. So: nothing to clip -> no clipping, the batch is skipped as intended, and logged.
clip_value_ = torch.nn.utils.clip_grad_value_
# --skip-bad-grads (delayed_memory only, NOT in the authors' code): a finite loss can still give NaN/inf gradients; one such step turns the
# weights NaN for good (2 of 3 delayed_memory restarts). With the flag that batch is skipped too: no weight or optimizer update, and logged.
n_skipped = n_bad_grad = 0
skip_bad_grads = False
def clip_grad_value_(parameters, clip_value, **kw):
    global n_skipped, n_bad_grad
    parameters = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
    if all(p.grad is None for p in parameters):
        n_skipped += 1
        print(f"[skip] NaN loss, batch skipped ({n_skipped} since this start)", flush=True)
        return
    if skip_bad_grads and not torch.stack([p.grad.isfinite().all() for p in parameters if p.grad is not None]).all():
        n_bad_grad += 1
        print(f"[skip-grad] NaN/inf gradient, batch skipped ({n_bad_grad} since this start)", flush=True)
        for p in parameters:
            p.grad = None
        return
    clip_value_(parameters, clip_value, **kw)
torch.nn.utils.clip_grad_value_ = clip_grad_value_

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", default="delayed_memory")
ap.add_argument("--name", required=True)
ap.add_argument("--seed", type=int, default=None, help="overrides the config seed (42)")
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--skip-bad-grads", action="store_true", help="skip batches with NaN/inf gradients (see above)")
a = ap.parse_args()
skip_bad_grads = a.skip_bad_grads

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
    m = out / "csv_logs" / "metrics.csv"     # lightning 2.1.4 cannot append to an earlier session's csv; keep it as a numbered part
    if m.exists():
        m.rename(m.with_name(f"metrics_part{len(list(m.parent.glob('metrics_part*.csv')))}.csv"))
    res = run(config_path=str(out / "configs" / "main.yaml"), train=True, overrides=ov, checkpoint_dir=str(out),
              checkpoint_override="last.ckpt", copy_files=False)
else:
    res = run(config_path=str(HERE / "configs" / a.cfg / "main.yaml"), train=True, overrides=ov)
print("TRAIN DONE", round((time.time() - t0) / 60, 1), "min", res, flush=True)
(out / "TRAIN_DONE").write_text(f"{time.ctime()} {res}\n")
