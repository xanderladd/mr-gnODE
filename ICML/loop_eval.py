"""Loop target check (2026-12-23): one fixed config, inputs inferred, that keeps the common-drive / independent controls
near 0 and gets chain / comm near the true network's own reliance (0.74 / 0.89; frozen truth, known inputs).
  python loop_eval.py   -> per config: mean reliance per net (+ seeds), distance to target, co-smoothing, learned delays
"""
import os, sys, glob, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_ablate as A
from paths import RUNS

TRUTH = {"mrnn_common": 0.0, "mrnn_nocomm": 0.0, "mrnn_chain": 0.74, "mrnn_comm": 0.89}


def lag_w(data, cell, seed):
    import torch
    f = os.path.join(RUNS, f"ablate_{data}_{cell.replace('_sh', '_sh') if '_sh' in cell else cell + '_sh0'}_s{seed}", "model.pt")
    if not os.path.exists(f):
        return None
    sd = torch.load(f, map_location="cpu"); sd = sd.get("model", sd) if isinstance(sd, dict) else sd
    return torch.softmax(sd["lag_logit"], -1).numpy() if "lag_logit" in sd else None


def main():
    rows = A.load()
    cells = sorted({x["cell"] for x in rows if x["data"] in TRUTH and x["cell"].startswith("closed")})
    res = {}
    for c in cells:
        per = {}
        for d in TRUTH:
            r = [x for x in rows if x["data"] == d and x["cell"] == c and not x["nocomm"]]
            if r:
                per[d] = dict(rel=[round(x["reliance"], 3) for x in r], cos=float(np.mean([x["cos"] for x in r])))
        if len(per) < 4:
            continue
        err = {d: abs(np.mean(v["rel"]) - TRUTH[d]) for d, v in per.items()}
        worst = max(err.values())
        res[c] = dict(per=per, max_err=worst)
        print(f"{c:20s} max|err| {worst:.2f} | " + " ".join(f"{d[5:]} {np.mean(v['rel']):.2f}{v['rel']}" for d, v in per.items()))
        if "lag3" in c:
            for d in TRUTH:
                w = lag_w(d, c, 0)
                if w is not None:
                    print(f"   lag weights (0/1/2) {d} s0: " + " ".join("[" + ",".join(f"{v:.2f}" for v in ww) + "]" for ww in w))
    json.dump(res, open(os.path.join(RUNS, "loop_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
