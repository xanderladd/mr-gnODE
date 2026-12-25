"""Collect MR-LFADS IRCB scores (runs/mrlfads/*/ircb_scores.json) into one small file that is committed to the repo:
  ICML/results/mrlfads_ircb.json   {run name: {scores, epoch, pad_bins, minutes}}
  <mrlfads env python> collect.py
"""
import os, json, glob
from pathlib import Path

ROOT = Path(os.environ.get("MRG_ROOT", "D:/mr-gnODE/ICML"))
OUT = Path(__file__).resolve().parents[1] / "results" / "mrlfads_ircb.json"
res = {}
for f in sorted(glob.glob(str(ROOT / "runs" / "mrlfads" / "*" / "ircb_scores.json"))):
    rd = Path(f).parent; r = json.load(open(f))
    done = rd / "TRAIN_DONE"
    r["train_done"] = done.read_text().strip() if done.exists() else None
    res[rd.name] = r
OUT.parent.mkdir(exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
k = "communication|norm effectome pearson"
for n, r in res.items():
    s = r["scores"]
    print(f"{n:34s} epoch {r.get('epoch')}  activity r2 {s.get('all|activity r2', float('nan')):+.3f}  "
          f"norm effectome pearson {s.get(k, float('nan')):+.3f}")
print("wrote", OUT)
