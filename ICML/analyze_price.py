"""MR-LFADS-style message-favouring prices (2026-12-24, sweep.py price): reliance vs input price beta_u on the relay
(messages only, same-step) and on common / nocomm / comm (both Occam arms), seed 0; beta_u = 1 from the ablate runs.
Also the paired per-trial test -ELBO difference between the two arms at each price (seed 0 only).
  python analyze_price.py   -> runs/price_summary.json, runs/price_reliance.png
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
import synth

TRUTH = {"relay_n05": 1.0, "mrnn_common": 0.0, "mrnn_nocomm": 0.0, "mrnn_comm": 0.89}


def rd_of(net, lab, bu):
    return os.path.join(RUNS, f"ablate_{net}_{lab}_s0" if bu == "1" else f"price_{net}_{lab}_bu{bu}_s0")


def rel(rd):
    f = os.path.join(rd, "ceil_score.json")
    return json.load(open(f))["reliance"] if os.path.exists(f) else np.nan


def main():
    import ceil_report
    ceil_report.score_ours("price")
    from occam_select import per_trial
    out = {}
    for net, tr in TRUTH.items():
        labs = ["closed_lag0_sh0"] if net.startswith("relay") else ["closed_lag2_sh0", "closedsc_lag2_sh2"]
        d = synth.load(net)
        for bu in ["1", "3", "10"]:
            row = {lab: rel(rd_of(net, lab, bu)) for lab in labs}
            if len(labs) == 2 and all(os.path.exists(os.path.join(rd_of(net, l, bu), "metrics.json")) for l in labs):
                dl = per_trial(rd_of(net, labs[0], bu), d) - per_trial(rd_of(net, labs[1], bu), d)
                row["d_elbo_shared_better"] = float(dl.mean()); row["z_paired"] = float(dl.mean() / (dl.std(ddof=1) / np.sqrt(len(dl))))
            out[f"{net}|bu{bu}"] = row
            print(f"{net:12s} beta_u {bu:>2s}  " + "  ".join(f"{k} {v:+.2f}" for k, v in row.items()) + f"   truth {tr}", flush=True)
    json.dump(out, open(os.path.join(RUNS, "price_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
