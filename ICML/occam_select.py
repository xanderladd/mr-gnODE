"""Occam selection between two separately trained fits (2026-12-23): messages only (closed-loop inputs) vs the same plus
a closed-loop shared input priced like any input. Keep the shared input only if it improves the test -ELBO
significantly (paired per-trial difference, z > Z); otherwise prefer messages (equal-cost explanations -> fewer latents).
  python occam_select.py      -> per net and seed pair: dELBO (nats/trial), z, pick, reliance of pick
"""
import os, sys, json, glob
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth
from paths import RUNS
from perturb_eval import load_run
from ceil_score import pack

Z = 2.0
# true-network reliance: frozen true weights, known inputs (ceilings/logs/frz_*); relay: frozen truth (inferred inputs)
DESIGN = {"mrnn_common": 0.0, "mrnn_nocomm": 0.0, "mrnn_chain": 0.74, "mrnn_comm": 0.89}
HELD = {"mrnn_common_w7": 0.0, "mrnn_nocomm_w7": 0.0, "mrnn_common_fast": 0.0, "mrnn_common_slow": 0.0,
        "mrnn_chain_w7": 0.66, "mrnn_comm_w7": 0.68, "mrnn_comm_weak": 0.91, "relay_n05": 1.0}
NETS = {**DESIGN, **HELD}
A, B = "closed_lag2_sh0", "closedsc_lag2_sh2"          # messages only / + closed-loop shared input (beta_s = 1)


def cells(net):
    return ("closed_lag0_sh0", "closedsc_lag0_sh2") if net.startswith("relay") else (A, B)


def per_trial(rd, d, bs=256, nsamp=1):
    from train import dev
    m, held_in, _ = load_run(rd, d); m.eval()
    te = d["meta"]["splits"]["test"]
    obs = torch.tensor(pack(d)[0][te], device=dev); inp = torch.zeros(d["inp"][te].shape, device=dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(obs), bs):
            o = m(obs[i:i + bs], inp[i:i + bs], held_in, sample=False)
            nll = (m._nll(o["y"], obs[i:i + bs]) * m.obs_mask[None, None]).sum((1, 2, 3))
            out.append((nll + o["kl_u"].sum(1) + o["kl"].sum(1)).cpu().numpy())
    return np.concatenate(out)


def main():
    res = []
    for net, truth in NETS.items():
        d = synth.load(net)
        for s in range(3):
            ra, rb = (os.path.join(RUNS, f"ablate_{net}_{c}_s{s}") for c in (A, B))
            if not all(os.path.exists(os.path.join(r, "ceil_score.json")) for r in (ra, rb)):
                continue
            la, lb = per_trial(ra, d), per_trial(rb, d)
            dl = la - lb                                     # > 0: shared-input model better
            z = dl.mean() / (dl.std(ddof=1) / np.sqrt(len(dl)))
            pick = rb if z > Z else ra
            rel = json.load(open(os.path.join(pick, "ceil_score.json")))["reliance"]
            res.append(dict(net=net, seed=s, d_elbo=float(dl.mean()), z=float(z), pick="shared" if z > Z else "messages",
                            reliance=rel, truth=truth))
            print(f"{net:12s} s{s} dELBO(shared better) {dl.mean():+7.2f} nats/trial z {z:+6.2f} -> {res[-1]['pick']:8s} "
                  f"reliance {rel:.2f} (truth {truth})", flush=True)
    json.dump(res, open(os.path.join(RUNS, "occam_select.json"), "w"), indent=1)


if __name__ == "__main__":
    main()


def restart_noise():
    """seed-to-seed spread of the mean test -ELBO within one config (data-only optimiser-noise estimate)."""
    out = {}
    for net in NETS:
        d = synth.load(net)
        for c in cells(net):
            v = [float(per_trial(os.path.join(RUNS, f"ablate_{net}_{c}_s{s}"), d).mean()) for s in range(3)
                 if os.path.exists(os.path.join(RUNS, f"ablate_{net}_{c}_s{s}", "ceil_score.json"))]
            out[f"{net}|{c}"] = v
            json.dump(out, open(os.path.join(RUNS, "occam_restart_noise.json"), "w"), indent=1)
            print(f"{net:12s} {c:20s} -ELBO per seed {[round(x, 2) for x in v]}  sd {np.std(v, ddof=1) if len(v) > 1 else float('nan'):.2f}", flush=True)
    json.dump(out, open(os.path.join(RUNS, "occam_restart_noise.json"), "w"), indent=1)


def occam_rule(z_thr=2.0):
    """The fixed procedure: K restarts of each model class; keep the shared input only if its mean test -ELBO is lower
    by more than z_thr standard errors across restarts (Welch); else messages. Reported reliance = mean over the
    chosen class's restarts."""
    nz = json.load(open(os.path.join(RUNS, "occam_restart_noise.json")))
    res = {}
    for net, truth in NETS.items():
        ca, cb = cells(net)
        if f"{net}|{ca}" not in nz or len(nz[f"{net}|{ca}"]) < 2 or len(nz.get(f"{net}|{cb}", [])) < 2:
            continue
        a, b = np.array(nz[f"{net}|{ca}"]), np.array(nz[f"{net}|{cb}"])
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        z = (a.mean() - b.mean()) / se
        c = cb if z > z_thr else ca
        rel = [json.load(open(os.path.join(RUNS, f"ablate_{net}_{c}_s{s}", "ceil_score.json")))["reliance"]
               for s in range(3) if os.path.exists(os.path.join(RUNS, f"ablate_{net}_{c}_s{s}", "ceil_score.json"))]
        res[net] = dict(d_elbo=float(a.mean() - b.mean()), se=float(se), z=float(z), pick="shared" if c == cb else "messages", held_out=net in HELD,
                        reliance=rel, truth=truth)
        print(f"{net:12s} shared better by {a.mean() - b.mean():+6.2f} +- {se:.2f} nats/trial (z {z:+5.2f}) -> "
              f"{res[net]['pick']:8s} reliance {np.mean(rel):.2f} {[round(r, 2) for r in rel]}  truth {truth}")
    json.dump(res, open(os.path.join(RUNS, "occam_rule.json"), "w"), indent=1)
    return res
