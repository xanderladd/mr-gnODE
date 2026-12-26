"""Random-network ensemble evaluation (2026-12-24): the frozen toy procedure (2 arms x 5 restarts, keep the shared
input only if Welch z > 1.5 on mean test -ELBO) on the 20 ens.py nets, against the true network's reliance and the
baselines (Granger, RRR, tuned mp-srSLDS). Also the hidden-128 capacity test on the relay.
  python ens_eval.py          -> runs/ens_eval.json, runs/ens_summary.png       (rule v1: mean over restarts)
  python ens_eval.py --v2     -> runs/ens128_eval.json, runs/ens128_summary.png (FROZEN_RULE.md v2: hidden 128,
                                 reliance of the lowest test -ELBO restart in the kept arm)
"""
import os, sys, json, glob, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS
from ens import NETS, VARIANTS

CEIL_LOGS = "D:/mr-gnODE/ICML/ceilings/logs"
Z = 1.5
V2 = "--v2" in sys.argv
PREFIX = "ens128" if V2 else "ens"
ARMS = ("closed_lag2_sh0_h128", "closedsc_lag2_sh2_h128") if V2 else ("closed_lag2_sh0", "closedsc_lag2_sh2")


def truth(net):
    if net.endswith("_common") or net.endswith("_nocomm"):
        return 0.0
    f = os.path.join(CEIL_LOGS, f"frz_{net}_known_s0.txt")
    if not os.path.exists(f):
        return np.nan
    m = [l for l in open(f, encoding="utf-8", errors="ignore") if l.startswith("RESULT")]
    return json.loads(m[-1][len("RESULT"):])["reliance"] if m else np.nan


def score_runs(prefix):
    from ceil_report import score_ours
    score_ours(prefix)


def occam(net, prefix, arms, n_rest=5):
    """mean test -ELBO per restart for each arm (cached per run), Welch z, pick, chosen arm's reliances."""
    import synth
    from occam_select import per_trial
    d = None; v = {}; rel = {}
    for arm in arms:
        v[arm], rel[arm] = [], []
        for s in range(n_rest):
            rd = os.path.join(RUNS, f"{prefix}_{net}_{arm}_s{s}")
            if not os.path.exists(os.path.join(rd, "ceil_score.json")):
                continue
            c = os.path.join(rd, "test_nelbo.json")
            if not os.path.exists(c):
                d = d or synth.load(net)
                json.dump(dict(nelbo=float(per_trial(rd, d).mean())), open(c, "w"))
            v[arm].append(json.load(open(c))["nelbo"])
            rel[arm].append(json.load(open(os.path.join(rd, "ceil_score.json")))["reliance"])
    a, b = (np.array(v[x]) for x in arms)
    if len(a) < 2 or len(b) < 2:
        return None
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z = float((a.mean() - b.mean()) / se)
    pick = arms[1] if z > Z else arms[0]
    best = float(rel[pick][int(np.argmin(v[pick]))])
    return dict(z=z, pick="shared" if pick == arms[1] else "messages",
                reliance=best if V2 else float(np.mean(rel[pick])), rel_best=best, rel_mean=float(np.mean(rel[pick])),
                rel_restarts=rel[pick], rel_messages=float(np.mean(rel[arms[0]])), rel_shared=float(np.mean(rel[arms[1]])),
                n=[len(a), len(b)])


def baselines():
    out = {}
    g = os.path.join(RUNS, "toy_granger_ens.json"); r = os.path.join(RUNS, "rrr_toy_ens.json")
    t = os.path.join(RUNS, "mpslds_tuned.json")
    G = json.load(open(g)) if os.path.exists(g) else {}
    Rr = json.load(open(r)) if os.path.exists(r) else {}
    T = json.load(open(t)).get("ens", {}) if os.path.exists(t) else {}
    for n in NETS:
        o = out[n] = {}
        for k, src in (("granger", G.get(n, {}).get("no_inputs")), ("rrr", Rr.get(n))):
            if src:
                pr = src["pairs"]
                o[k] = dict(false_sig=sum(p["p"] <= .05 and not p["true"] for p in pr), n_absent=sum(not p["true"] for p in pr),
                            true_sig=sum(p["p"] <= .05 and p["true"] for p in pr), n_true=sum(p["true"] for p in pr))
        if n in T:
            o["mpslds"] = dict(reliance=T[n]["result"]["mean_reliance"], config=T[n]["config"])
    return out


def plot(res):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = dict(ours="#2a6fdb", mpslds="#d1495b", truth="#222222", granger="#8a8a8a", rrr="#e0a030")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
    # A: reliance per net, grouped by variant
    a = ax[0]
    for vi, v in enumerate(VARIANTS):
        nets = [n for n in NETS if n.endswith("_" + v)]
        for k, (key, dx) in enumerate([("ours", -0.15), ("mpslds", 0.15)]):
            ys = [res[n].get(key) for n in nets]
            xs = [vi + dx + 0.04 * (i - 2) for i in range(len(nets))]
            ok = [(x, y) for x, y in zip(xs, ys) if y is not None and np.isfinite(y)]
            if ok:
                a.scatter(*zip(*ok), s=34, color=col[key], label={"ours": "ours (frozen Occam rule)", "mpslds": "mp-srSLDS (tuned)"}[key] if vi == 0 else None,
                          zorder=3, edgecolor="white", linewidth=0.8)
        tv = [res[n]["truth"] for n in nets if np.isfinite(res[n]["truth"])]
        if tv:
            a.hlines(tv, vi - 0.32, vi + 0.32, color=col["truth"], lw=1.2, alpha=0.6, label="true network" if vi == 0 else None)
    a.set_xticks(range(4)); a.set_xticklabels(["common drive\n(no comm)", "independent\n(no comm)", "chain", "comm"])
    a.set_ylabel("reliance on communication\n(fraction of fit lost when messages are cut)")
    a.set_title("A  20 random networks: dependence on communication", loc="left", fontsize=10)
    a.legend(frameon=False, fontsize=8, loc="upper left"); a.set_ylim(-0.1, 1.1)
    # B: false communication on the 10 control nets
    b = ax[1]
    ctrl = [n for n in NETS if n.endswith("_common") or n.endswith("_nocomm")]
    meth = [("ours", lambda n: res[n].get("ours") is not None and res[n]["ours"] > 0.1),
            ("mpslds", lambda n: res[n].get("mpslds") is not None and res[n]["mpslds"] > 0.1),
            ("granger", lambda n: res[n].get("granger_false", 0) > 0), ("rrr", lambda n: res[n].get("rrr_false", 0) > 0)]
    lab = dict(ours="ours", mpslds="mp-srSLDS", granger="Granger", rrr="RRR")
    for i, (k, f) in enumerate(meth):
        for j, grp in enumerate(["_common", "_nocomm"]):
            nn = [n for n in ctrl if n.endswith(grp) and (k not in ("ours", "mpslds") or res[n].get(k) is not None)
                  and (k not in ("granger", "rrr") or f"{k}_false" in res[n])]
            if nn:
                b.bar(i + (j - 0.5) * 0.38, np.mean([f(n) for n in nn]), 0.36, color=col[k], alpha=1.0 if j == 0 else 0.5,
                      edgecolor="white", linewidth=2)
    b.set_xticks(range(4)); b.set_xticklabels([lab[k] for k, _ in meth]); b.set_ylim(0, 1.3); b.set_yticks([0, .2, .4, .6, .8, 1])
    b.set_ylabel("fraction of control nets with false communication")
    b.set_title("B  controls (solid: common drive, light: independent)", loc="left", fontsize=10)
    b.text(0.02, 0.98, "false = reliance > 0.1 (ours, mp-srSLDS)\nor any absent pathway p<.05 (Granger, RRR)",
           transform=b.transAxes, fontsize=7.5, va="top", color="#555")
    # C: comm/chain estimate vs truth
    c = ax[2]
    lk = [n for n in NETS if n.endswith("_chain") or n.endswith("_comm")]
    for k in ("ours", "mpslds"):
        pts = [(res[n]["truth"], res[n][k]) for n in lk if res[n].get(k) is not None and np.isfinite(res[n]["truth"])]
        if pts:
            c.scatter(*zip(*pts), s=34, color=col[k], edgecolor="white", linewidth=0.8, zorder=3, label=lab[k])
    c.plot([0, 1], [0, 1], color="#999", lw=1, ls="--"); c.set_xlim(0, 1.05); c.set_ylim(-0.1, 1.05)
    c.set_xlabel("true network's reliance"); c.set_ylabel("estimated reliance")
    c.set_title("C  networks with communication", loc="left", fontsize=10); c.legend(frameon=False, fontsize=8)
    for x in ax:
        x.spines[["top", "right"]].set_visible(False); x.grid(axis="y", color="#eee", lw=0.6); x.set_axisbelow(True)
    fig.tight_layout(); f = os.path.join(RUNS, f"{PREFIX}_summary.png"); fig.savefig(f, dpi=150); print("saved", f)


def main():
    score_runs(PREFIX)
    if not V2:
        score_runs("fix_relay")
    B = baselines(); res = {}
    for n in NETS:
        o = occam(n, PREFIX, ARMS)
        r = res[n] = dict(truth=truth(n), ours=o["reliance"] if o else None, occam=o)
        b = B.get(n, {})
        if "mpslds" in b:
            r["mpslds"] = b["mpslds"]["reliance"]
        for k in ("granger", "rrr"):
            if k in b:
                r[f"{k}_false"], r[f"{k}_true"] = b[k]["false_sig"], b[k]["true_sig"]
        print(f"{n:20s} truth {r['truth']:.2f} ours {r['ours'] if r['ours'] is None else round(r['ours'], 2)} "
              f"{'' if not o else '(%s, z %+.2f, msg %.2f / shared %.2f, n %s)' % (o['pick'], o['z'], o['rel_messages'], o['rel_shared'], o['n'])} "
              f"mp-srSLDS {r.get('mpslds')}  Granger false {r.get('granger_false')}  RRR false {r.get('rrr_false')}", flush=True)
    rl = occam("relay_n05", "fix", ("closed_lag0_sh0_h128", "closedsc_lag0_sh2_h128"), n_rest=3)
    print("relay hidden 128:", rl)
    json.dump(dict(nets=res, relay_h128=rl), open(os.path.join(RUNS, f"{PREFIX}_eval.json"), "w"), indent=1)
    plot(res)


if __name__ == "__main__":
    main()
