"""mp-srSLDS tuning (2026-12-24). Grid search scored on held-out validation ELBO only (never the ground truth),
the counterpart of the TPE search in the MR-LFADS paper.
  toy design nets (mrnn_common/nocomm/chain/comm): D_r in {2,4,8} x K in {1,2,4}; best config per net by val ELBO
  ensemble nets (ens.py): one config for the family = the config with the best mean val-ELBO rank on the design nets
  IRCB tasks: D_r in {4,8,16} x K in {1,2}; best per task by val ELBO
Runs <ssm env python> mp_srslds.py tune_toy|tune_ircb <name> <D_r> <K> in parallel CPU workers (1 thread each).
  python tune_mpslds.py [--jobs 4]       -> runs/mpslds_tune/*.json, log runs/mpslds_tune_log.txt
  python tune_mpslds.py --pick           -> runs/mpslds_tuned.json (chosen configs + their scores)
"""
import os, sys, json, time, glob, argparse, itertools, subprocess
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ens import NETS as ENS

PY = "D:/mr-gnODE/ICML/envs/ssm/Scripts/python.exe"
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = "D:/mr-gnODE/ICML/runs"; TUNE = os.path.join(RUNS, "mpslds_tune"); LOGS = os.path.join(TUNE, "logs")
DESIGN = ["mrnn_common", "mrnn_nocomm", "mrnn_chain", "mrnn_comm"]
TASKS = ["cts_dm_1", "cts_ctxt_dm_1", "cts_dly_go", "cts_dms", "delayed_memory"]
TOYG = list(itertools.product([2, 4, 8], [1, 2, 4]))
IRCG = list(itertools.product([4, 8, 16], [1, 2]))


def out_path(mode, n, D, K):
    return os.path.join(TUNE, f"toy_{n}_D{D}_K{K}.json" if mode == "tune_toy" else f"mpslds_ircb_{n}_D{D}_K{K}.json")


def toy_family_pick():
    """config with the best mean rank of val ELBO across the design nets (rank 0 = best)."""
    ranks = {c: [] for c in TOYG}
    for n in DESIGN:
        v = {c: json.load(open(out_path("tune_toy", n, *c)))["result"]["val_elbo"] for c in TOYG
             if os.path.exists(out_path("tune_toy", n, *c))}
        order = sorted(v, key=lambda c: -v[c])
        for i, c in enumerate(order):
            ranks[c].append(i)
    return min((c for c in TOYG if len(ranks[c]) == len(DESIGN)), key=lambda c: np.mean(ranks[c]))


def free_gb():
    import ctypes
    class M(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                   [(k, ctypes.c_ulonglong) for k in ("tp", "ap", "tpf", "apf", "tv", "av", "aev")]
    m = M(); m.dwLength = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ap / 2 ** 30


MIN_FREE = 5.0          # GB free required before starting another job (the GPU fits share this machine's 32 GB)


def run(jobs_list, n_par, log):
    todo = [j for j in jobs_list if not os.path.exists(out_path(*j))]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONIOENCODING="utf-8")
    running, done, t0 = [], 0, time.time()
    log(f"{len(todo)} jobs ({len(jobs_list) - len(todo)} done already), {n_par} in parallel")
    while todo or running:
        while todo and len(running) < n_par and free_gb() > MIN_FREE:
            j = todo.pop(0); nm = f"{j[0]}_{j[1]}_D{j[2]}_K{j[3]}"
            f = open(os.path.join(LOGS, nm + ".txt"), "w")
            p = subprocess.Popen([PY, os.path.join(HERE, "mp_srslds.py"), j[0], j[1], str(j[2]), str(j[3])],
                                 stdout=f, stderr=subprocess.STDOUT, cwd=HERE, env=env)
            running.append((p, nm, f, time.time(), j))
            time.sleep(60)                       # stagger start-up (RAM peak during initialisation)
        time.sleep(5)
        for it in list(running):
            p, nm, f, ts, j = it
            if p.poll() is None:
                continue
            running.remove(it); f.close(); done += 1
            el = time.time() - t0
            ok = p.returncode == 0 and os.path.exists(out_path(*j))
            log(f"[{done}/{done + len(todo) + len(running)}] {'ok' if ok else 'FAIL rc=%d' % p.returncode} {nm} "
                f"({(time.time() - ts) / 60:.1f}m) | elapsed {el / 60:.0f}m ETA {el / done * (len(todo) + len(running)) / 60:.0f}m")


def pick():
    res = {"toy": {}, "ens": {}, "ircb": {}}
    for n in DESIGN:
        v = {c: json.load(open(out_path("tune_toy", n, *c))) for c in TOYG if os.path.exists(out_path("tune_toy", n, *c))}
        c = max(v, key=lambda c: v[c]["result"]["val_elbo"])
        res["toy"][n] = dict(config=c, val_elbo={f"D{a}_K{b}": v[(a, b)]["result"]["val_elbo"] for a, b in v},
                             result=v[c]["result"])
    fam = toy_family_pick(); res["family_config"] = fam
    for n in ENS:
        f = out_path("tune_toy", n, *fam)
        if os.path.exists(f):
            res["ens"][n] = dict(config=fam, result=json.load(open(f))["result"])
    for t in TASKS:
        v = {c: json.load(open(out_path("tune_ircb", t, *c))) for c in IRCG if os.path.exists(out_path("tune_ircb", t, *c))}
        if v:
            c = max(v, key=lambda c: v[c]["val_elbo"])
            res["ircb"][t] = dict(config=c, val_elbo={f"D{a}_K{b}": v[(a, b)]["val_elbo"] for a, b in v}, scores=v[c]["scores"])
    json.dump(res, open(os.path.join(RUNS, "mpslds_tuned.json"), "w"), indent=1, default=list)
    for n, r in res["toy"].items():
        print(f"{n:14s} pick D{r['config'][0]} K{r['config'][1]}  reliance {r['result']['mean_reliance']:+.3f}")
    print("family config", fam)
    for t, r in res["ircb"].items():
        print(f"{t:14s} pick D{r['config'][0]} K{r['config'][1]}  norm effectome pearson "
              f"{r['scores'].get('communication|norm effectome pearson', float('nan')):+.3f}  activity r2 {r['scores'].get('all|activity r2', float('nan')):+.3f}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--pick", action="store_true")
    a = ap.parse_args()
    if a.pick:
        pick(); sys.exit()
    os.makedirs(LOGS, exist_ok=True)
    lf = open(os.path.join(RUNS, "mpslds_tune_log.txt"), "a")
    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()
    # big configs first inside each stage so the tail of the stage is short
    run([("tune_toy", n, D, K) for D, K in sorted(TOYG, key=lambda c: -c[0] * c[1]) for n in DESIGN], a.jobs, log)
    fam = toy_family_pick(); log(f"family config D{fam[0]} K{fam[1]} -> ensemble")
    run([("tune_toy", n, *fam) for n in ENS], a.jobs, log)
    run([("tune_ircb", t, D, K) for D, K in sorted(IRCG, key=lambda c: -c[0] * c[1]) for t in TASKS], a.jobs, log)
    pick(); log("TUNE DONE")
