"""Inference gap, diagnosis: does inference error COMPOUND through the message?

Hypothesis: with inputs inferred, the posterior over the source's input has some per-bin error. Under the
communication explanation that error is passed through the message into the target, which (on the relay) integrates
it, so the target's error grows over the trial. Under the input explanation the target's own input absorbs its error
afresh every bin. An imperfect (amortised, open-loop) posterior therefore penalises communication more the longer the
target integrates -- a property of the inference, not of the data.

Prediction: for the frozen truth, the target's (D) error vs the clean states grows with time in trial; the source's
(R) does not; for the refit (reliance ~0.3) D's error stays flat.

  python infer_gap.py relay_n05          # ceilings/truth*_relay_n05_inferred_s0 -> ceilings/infer_gap_<data>.json/.png
"""
import os, sys, json, glob
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth
from train import pack, dev
from truth_class import CEIL, build
from tie_eval import held_mask

torch.set_grad_enabled(False)
FITS = [("truthgtfrz", "truth, frozen"), ("truthgtfrzo", "truth + D's own input"), ("truthgt", "refit from true start"),
        ("truth", "refit from random start")]


def main(data):
    d = synth.load(data)
    obs_np, clean = pack(d)
    te = np.array(d["meta"]["splits"]["test"])
    obs = torch.tensor(obs_np[te], device=dev)
    held_in = held_mask(d, torch.tensor(obs_np[:1]))
    x_true = d["inp"][te]                                            # [B,T,2,u] true evidence (R's input)
    out = {}
    for pre, lab in FITS:
        rd = os.path.join(CEIL, f"{pre}_{data}_inferred_s0")
        if not os.path.exists(os.path.join(rd, "model.pt")):
            continue
        cfg = json.load(open(os.path.join(rd, "result.json")))
        m = build(data, d, False, cfg["ic_bins"], cfg.get("post", "open")).to(dev)
        m.load_state_dict(torch.load(os.path.join(rd, "model.pt"), map_location=dev)); m.eval()
        ys, us = [], []
        for i in range(0, len(te), 128):
            o = obs[i:i + 128]
            r = m(o, torch.zeros(o.shape[0], o.shape[1], 2, m.u_dim, device=dev), held_in)
            ys.append(r["y"].cpu().numpy()); us.append(r["u"].reshape(o.shape[0], o.shape[1], 2, m.u_dim).cpu().numpy())
        y, u = np.concatenate(ys), np.concatenate(us)
        c = clean[te]
        err = ((y - c) ** 2).mean((0, 3))                            # [T,2] state error per bin, per region
        var = c.var((0, 3))                                          # [T,2]
        rec = dict(label=lab, reliance=cfg["reliance"], err=err.tolist(), var=var.tolist())
        if pre.startswith("truthgtfrz"):                             # true coordinates: compare R's input to the evidence
            rec["u_err"] = ((u[:, :, 0] - x_true[:, :, 0]) ** 2).mean((0, 2)).tolist()
            rec["u_var"] = x_true[:, :, 0].var((0, 2)).tolist()
        out[pre] = rec
        print(f"{lab:28s} rel {cfg['reliance']:.2f} | D err first/last 20 bins {err[:20, 1].mean():.2e} / {err[-20:, 1].mean():.2e}"
              f" | R err {err[:20, 0].mean():.2e} / {err[-20:, 0].mean():.2e}", flush=True)
    json.dump(out, open(os.path.join(CEIL, f"infer_gap_{data}.json"), "w"))
    plot(data, out)


def plot(data, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"truthgtfrz": "#2a6fdb", "truthgtfrzo": "#7b4fc9", "truthgt": "#e08a1e", "truth": "#9a9a9a"}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for pre, r in out.items():
        e = np.array(r["err"])
        for k, a in ((0, ax[0]), (1, ax[1])):
            a.plot(e[:, k], color=col[pre], lw=2, label=f"{r['label']} (reliance {r['reliance']:.2f})")
        if "u_err" in r:
            ax[2].plot(np.array(r["u_err"]) / np.mean(r["u_var"]), color=col[pre], lw=2, label=r["label"])
    for a, t in zip(ax, ["source R: state error vs clean", "target D: state error vs clean",
                         "R's inferred input: error / evidence variance"]):
        a.set_title(t, fontsize=10); a.set_xlabel("time bin"); a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("MSE"); ax[1].set_yscale("log"); ax[0].set_yscale("log")
    ax[1].legend(fontsize=8, frameon=False)
    fig.suptitle(f"{data}: does inference error compound through the message?", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(CEIL, f"infer_gap_{data}.png"), dpi=130)


if __name__ == "__main__":
    main(sys.argv[1])
