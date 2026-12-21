"""Run a grid of train.py jobs in parallel worker processes on one GPU, with progress + ETA.

  python sweep.py step0 --jobs 3
Each job's stdout goes to RUNS/<tag>_logs/<name>.txt; the sweep prints one line per finished job.
Finished runs (metrics.json present) are skipped, so a sweep can be resumed.
"""
import os, sys, time, json, argparse, itertools, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUNS, CODE

GRIDS = {
    "step0b": [dict(data=d, mode=m, no_comm=nc, seed=s)
              for d, m, nc, s in itertools.product(
                  ["evmotor", "mrnn_comm", "mrnn_nocomm", "mrnn_common"],
                  ["latent", "legacy"], [False, True], [0, 1, 2])],
}
GRIDS["step0"] = GRIDS["step0b"]   # first pass (old defaults: wd 1e-2, no bias init / IC regularization, select=all)


def run_name(tag, j):
    return f"{tag}_{j['data']}_{j['mode']}{'_nocomm' if j['no_comm'] else ''}_s{j['seed']}"


def argv(tag, j):
    a = ["--tag", tag, "--data", j["data"], "--mode", j["mode"], "--seed", str(j["seed"])]
    return a + (["--no-comm"] if j["no_comm"] else []) + j.get("extra", [])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    jobs = [j for j in GRIDS[a.grid] if not os.path.exists(os.path.join(RUNS, run_name(a.grid, j), "metrics.json"))]
    logdir = os.path.join(RUNS, f"{a.grid}_logs"); os.makedirs(logdir, exist_ok=True)
    print(f"{len(jobs)} jobs to run ({len(GRIDS[a.grid]) - len(jobs)} already done), {a.jobs} in parallel", flush=True)
    running, done, t0 = [], 0, time.time()
    queue = list(jobs)
    while queue or running:
        while queue and len(running) < a.jobs:
            j = queue.pop(0)
            nm = run_name(a.grid, j)
            f = open(os.path.join(logdir, nm + ".txt"), "w")
            p = subprocess.Popen([sys.executable, os.path.join(CODE, "train.py")] + argv(a.grid, j),
                                 stdout=f, stderr=subprocess.STDOUT, cwd=CODE)
            running.append((p, nm, f, time.time()))
        time.sleep(2)
        for item in list(running):
            p, nm, f, ts = item
            if p.poll() is not None:
                running.remove(item); f.close(); done += 1
                last = open(os.path.join(logdir, nm + ".txt")).read().strip().splitlines()[-1:]
                el = time.time() - t0
                eta = el / done * (len(jobs) - done) / 60
                status = "ok" if p.returncode == 0 else f"FAIL rc={p.returncode}"
                print(f"[{done}/{len(jobs)}] {status} {nm} ({(time.time()-ts)/60:.1f}m) | elapsed {el/60:.0f}m ETA {eta:.0f}m"
                      f"\n    {last[0] if last else ''}", flush=True)
    print("SWEEP DONE", flush=True)
