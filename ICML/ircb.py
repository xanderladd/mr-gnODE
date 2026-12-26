"""IRCB-26 (MR-LFADS benchmark) <-> MR-gnODE.

  python ircb.py convert            # every downloaded dataset -> SYNTH/ircb_<name>.npz (our format)
  python ircb.py preds <run_dir>    # test-set predictions -> <run_dir>/preds.h5 (IRCB submission format)

Conversion: train/val/test trials are concatenated with their splits kept; no task inputs are given (IRCB provides
none for training; one zero channel); held-out neurons = IRCB's pct_100 observation mask (meta["held_out_idx"]);
Gaussian data, so `clean` = the observations. Predictions: activity of every neuron (posterior mean), one
`pathway-SRC-to-TGT` per ordered pair of areas = the model's message m (emitted at t), and the inferred inputs of all
areas concatenated as each `truth-*` input key of the dataset (scored for input fidelity/specificity).
"""
import os, sys, json, glob
import numpy as np
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import SYNTH

from paths import DATA_ROOT
IRCB = os.path.join(DATA_ROOT, "data", "ircb")


def short(p):
    return os.path.basename(p).replace("ircb_", "").replace("cognitive_task_suite_", "cts_").replace("_network_1", "").replace("_gaussian", "")


def convert():
    for p in sorted(glob.glob(os.path.join(IRCB, "ircb_*"))):
        fs = {s: h5py.File(os.path.join(p, f"{s}.h5"), "r") for s in ["train", "val", "test"]}
        areas = sorted(k[5:] for k in fs["train"] if k.startswith("area-"))
        obs = [np.concatenate([fs[s][f"area-{a}"][:] for s in ["train", "val", "test"]]).astype(np.float32) for a in areas]
        n = {s: fs[s][f"area-{areas[0]}"].shape[0] for s in fs}
        sp = dict(train=list(range(n["train"])), val=list(range(n["train"], n["train"] + n["val"])),
                  test=list(range(n["train"] + n["val"], sum(n.values()))))
        hid = [fs["train"][f"observation/pct_100/held_out_idx/{a}"][:].tolist() for a in areas]
        N, T = obs[0].shape[:2]
        meta = dict(likelihood="gaussian", regions=areas, graph=[], bin_s=None, source=p, held_out_idx=hid,
                    truth_inputs=[k for k in fs["test"] if k.startswith("truth-") and fs["test"][k].ndim == 3])
        path = os.path.join(SYNTH, f"ircb_{short(p)}.npz")
        arrs = {f"obs_{i}": o for i, o in enumerate(obs)}
        arrs.update({f"clean_{i}": o for i, o in enumerate(obs)})
        arrs["inp"] = np.zeros((N, T, len(areas), 1), np.float32)
        meta["splits"] = sp
        np.savez(path, meta=json.dumps(meta), **arrs)
        print("saved", path, {a: o.shape for a, o in zip(areas, obs)}, "held-out per area", [len(h) for h in hid])


def preds(rd):
    import torch
    import synth
    from train import pack, dev
    from perturb_eval import load_run
    cfg = json.load(open(os.path.join(rd, "config.json")))
    d = synth.load(cfg["data"])
    te = d["meta"]["splits"]["test"]
    obs, _ = pack(d)
    m, held_in, _ = load_run(rd, d)
    O = torch.tensor(obs[te], device=dev)
    I = torch.zeros(len(te), O.shape[1], O.shape[2], d["inp"].shape[-1], device=dev)
    with torch.no_grad():
        o = m(O, I, held_in, sample=False, return_states=True)
    y = m.rate(o["y"]).cpu().numpy()
    areas = d["meta"]["regions"]
    out = os.path.join(rd, "preds.h5")
    with h5py.File(out, "w") as f:
        for r, a in enumerate(areas):
            f.create_dataset(f"area-{a}", data=y[:, :, r, :d["obs"][r].shape[-1]].astype(np.float32))
        if m.use_comm and "m" in o:
            M = o["m"].cpu().numpy()                                    # [B,T,C,k], m at t = emitted at t
            for c in range(m.C):
                s, t = m.src[c].item(), m.tgt[c].item()
                ds = f.create_dataset(f"pathway-{areas[s]}-to-{areas[t]}", data=M[:, :, c].astype(np.float32))
                ds.attrs["timing"] = "emitted"
        if "u" in o:
            U = o["u"].cpu().numpy()                                    # [B,T,R,u_inf]
            U = U.reshape(U.shape[0], U.shape[1], -1).astype(np.float32)
            for k in d["meta"].get("truth_inputs", []):
                f.create_dataset(k, data=U)
    print("wrote", out)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "convert":
        convert()
    else:
        for rd in sys.argv[2:]:
            preds(rd)
