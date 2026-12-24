"""True pathway strength (L2 norm of the true message on test trials) vs a method's per-pair score, over TRUE pairs
only (Spearman): does a method rank the strengths of real pathways, beyond finding the graph? (2026-12-24)"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth
from paths import RUNS

TASKS = ["cts_dm_1", "cts_ctxt_dm_1", "cts_dly_go", "cts_dms", "delayed_memory"]


def true_norms(task):
    d = synth.load(f"ircb_{task}"); te = d["meta"]["splits"]["test"]
    return {tuple(map(int, k.split("->"))): float(np.sqrt((v[te] ** 2).sum())) for k, v in d["gt_comm"].items()}


def true_dynamic(task):
    """IRCB's own true dynamic effectome (L2 of W m into the target), as {(src_idx, tgt_idx): strength}."""
    from ircb_convert import IRCB, FOLDERS, DATA
    sys.path.insert(0, IRCB)
    from src.evaluation import io as eio
    from src.evaluation.effectome import true_effectomes
    truth, attrs = eio.load_h5(os.path.join(DATA, FOLDERS[task], "test.h5"))
    _, dyn = true_effectomes(truth, attrs)
    return {(j, i): float(dyn[i, j]) for i in range(len(dyn)) for j in range(len(dyn)) if dyn[i, j] > 0}


def rho(rows, tn):
    return spearmanr(*zip(*[(v, tn[(s, t)]) for s, t, v in rows if (s, t) in tn]))[0]


if __name__ == "__main__":
    out = {}
    for task in TASKS:
        tn = true_dynamic(task) if "--dyn" in sys.argv else true_norms(task)
        g = json.load(open(os.path.join(RUNS, f"ircb_granger_{task}.json")))
        out[task] = dict(true_norms={f"{s}->{t}": v for (s, t), v in tn.items()}, granger=rho(g["rows"], tn),
                         granger_contrib=rho(g["rows_contrib"], tn) if "rows_contrib" in g else np.nan)
        line = (f"{task:15s} Granger rho dR2 {out[task]['granger']:+.2f} contribution {out[task]['granger_contrib']:+.2f}")
        f = os.path.join(RUNS, f"ircb_cut_{task}.json")
        if os.path.exists(f):
            c = json.load(open(f)); rh = {k: rho(r["rows"], tn) for k, r in c.items()}
            out[task]["cut"] = rh
            line += f"  cut-loss rho {np.mean(list(rh.values())):+.2f} {[round(x, 2) for x in rh.values()]}"
        print(line)
    json.dump(out, open(os.path.join(RUNS, "ircb_strength" + ("_dyn" if "--dyn" in sys.argv else "") + ".json"), "w"), indent=1)
