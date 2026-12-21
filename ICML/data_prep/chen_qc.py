"""QC of the downloaded Chen 2024 opto sessions: is ALM visibly silenced, do downstream regions move,
and are there 40 Hz light artifacts?

Per session (paper-QC 'good' units only, coarse regions as in the DANDI survey):
  - stim onset = photostim_start_times; control reference = delay start + the session's stim offset,
    on trials without stim (so stim and control are aligned to the same task epoch)
  - per unit: spike count in [20, 120] ms (Chen's downstream window) and [20, 470] ms (whole stim),
    stim vs control; Mann-Whitney p
  - 40 Hz artifact: vector strength of spike phase relative to onset at 40 Hz during [50, 450] ms of stim,
    vs the same statistic on control references (null)
  - population PSTH per region, stim minus control, -0.3..0.8 s, 10 ms bins

usage: python -I chen_qc.py RAW_DIR OUT_DIR [--max N]
"""
import os, sys, json, glob, time, argparse
import numpy as np, h5py
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chen_regions import coarse

dec = lambda a: [x.decode() if isinstance(x, bytes) else x for x in a]
EDGES = np.arange(-0.3, 0.8001, 0.01)


def counts(st, refs, lo, hi):
    i0 = np.searchsorted(st, refs + lo); i1 = np.searchsorted(st, refs + hi)
    return i1 - i0


def vs40(st, refs):
    ph = []
    for r in refs:
        s = st[np.searchsorted(st, r + 0.05):np.searchsorted(st, r + 0.45)] - r
        ph.append(2 * np.pi * 40 * s)
    ph = np.concatenate(ph) if ph else np.array([])
    return (float(np.abs(np.exp(1j * ph).mean())) if len(ph) >= 30 else np.nan), len(ph)


def qc(path):
    with h5py.File(path, "r") as h:
        u = h["units"]
        cls, anno = dec(u["classification"][:]), dec(u["anno_name"][:])
        idx = u["spike_times_index"][:]
        be = h["acquisition/BehavioralEvents"]
        ds = be["delay_start_times/timestamps"][:]
        ps = be["photostim_start_times/timestamps"][:]
        good = [i for i, c in enumerate(cls) if c == "good" and coarse(anno[i])]
        spikes = {}
        for i in good:
            a = idx[i - 1] if i > 0 else 0
            spikes[i] = np.sort(u["spike_times"][a:idx[i]])
    off = np.array([p - ds[ds <= p][-1] for p in ps if (ds <= p).any()])
    off_mode = float(np.median(off))
    stim_ds = {ds[ds <= p][-1] for p in ps if (ds <= p).any()}
    ctl_refs = np.array([d + off_mode for d in ds if d not in stim_ds])
    stim_refs = np.sort(ps)
    res = dict(path=os.path.basename(path), off_s=round(off_mode, 3), n_stim=len(stim_refs), n_ctl=len(ctl_refs), units=[])
    psth = {}
    for i in good:
        st = spikes[i]
        reg = coarse(anno[i])
        cs1, cc1 = counts(st, stim_refs, .02, .12), counts(st, ctl_refs, .02, .12)
        cs2, cc2 = counts(st, stim_refs, .02, .47), counts(st, ctl_refs, .02, .47)
        p1 = mannwhitneyu(cs1, cc1).pvalue if (cs1.sum() + cc1.sum()) else 1.0
        p2 = mannwhitneyu(cs2, cc2).pvalue if (cs2.sum() + cc2.sum()) else 1.0
        v_s, n_s = vs40(st, stim_refs); v_c, _ = vs40(st, ctl_refs)
        res["units"].append(dict(region=reg, rs1=cs1.mean() / .1, rc1=cc1.mean() / .1, p1=p1,
                                 rs2=cs2.mean() / .45, rc2=cc2.mean() / .45, p2=p2, vs_stim=v_s, vs_ctl=v_c, n_spk=n_s))
        hs = np.mean([np.histogram(st - r, EDGES)[0] for r in stim_refs], 0) / 0.01
        hc = np.mean([np.histogram(st - r, EDGES)[0] for r in ctl_refs], 0) / 0.01
        psth.setdefault(reg, []).append((hs, hc))
    res["psth"] = {k: dict(stim=np.mean([a for a, _ in v], 0).tolist(), ctl=np.mean([b for _, b in v], 0).tolist(), n=len(v))
                   for k, v in psth.items()}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw"); ap.add_argument("out"); ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.raw, "*.nwb")))[: a.max or None]
    t0 = time.time()
    for k, f in enumerate(files):
        dst = os.path.join(a.out, os.path.basename(f).replace(".nwb", ".json"))
        if not os.path.exists(dst):
            json.dump(qc(f), open(dst, "w"))
        el = time.time() - t0
        print(f"[{k+1}/{len(files)}] {os.path.basename(f)[:40]} | {el:.0f}s ETA {el/(k+1)*(len(files)-k-1)/60:.1f}m", flush=True)
    print("DONE")
