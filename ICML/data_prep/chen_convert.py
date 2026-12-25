"""Chen et al. 2024 (DANDI 000363) session -> our data format, for fitting on CONTROL trials only.

Choices fixed before any fit (see FROZEN_RULE.md):
  - units: paper-QC 'good', CCF-mapped to a coarse region (chen_regions.py), control-window rate >= 1 Hz;
    regions with >= 20 such units.
  - bins 25 ms (one period of the 40 Hz light), window -1.0 .. +0.5 s around the stim reference = 60 bins,
    stim onset at bin 40. Stim trials: photostim onset. Control trials: delay start + the session's median stim offset
    (same task epoch). The window ends at stim offset, before the Go cue.
  - obs = spike counts (poisson). Trials without stim -> train / val / test (70 / 15 / 15, seeded).
  - photoinhibition trials -> chen_<id>_stim.npz with the same units and bins. NEVER used for training:
    evaluation only (chen_perturb.py).

  python data_prep/chen_convert.py SESSION_SUBSTRING [...]     -> data/synth/chen_<mouse>_<date>.npz (+ _stim.npz)
  python data_prep/chen_convert.py --all
  --task_inp: also write chen_<id>_ti.npz whose inputs are the KNOWN task variables, identical for every region:
    [sample epoch x instructed left, sample epoch x instructed right, delay epoch] (0/1 per bin). Licks are behaviour,
    not inputs, and are not given.
"""
import os, sys, json, glob, argparse
import numpy as np, h5py

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from chen_regions import coarse
import synth

RAW = "D:/mr-gnODE/ICML/data/chen2024/raw"
BIN, T0, T1, MIN_UNITS, MIN_HZ = 0.025, -1.0, 0.5, 20, 1.0
ORDER = ["ALM", "Thalamus", "Striatum", "Midbrain", "Medulla"]
dec = lambda a: [x.decode() if isinstance(x, bytes) else x for x in a]
EDGES = np.arange(T0, T1 + 1e-9, BIN)


def bin_counts(st, refs):
    return np.stack([np.histogram(st - r, EDGES)[0] for r in refs]).astype(np.float32)   # [trials, T]


def task_inputs(refs, tst, instr, ss_t, se_t, ds, de_t):
    """[trials, T, 3]: sample x left, sample x right, delay; times relative to each trial's reference."""
    c = EDGES[:-1] + BIN / 2
    out = np.zeros((len(refs), len(c), 3), np.float32)
    for k, r in enumerate(refs):
        ti = np.searchsorted(tst, r, side="right") - 1
        lr = 0 if instr[ti] == "left" else 1
        i = np.searchsorted(ss_t, r, side="right") - 1
        if i >= 0:
            out[k, :, lr] = (c + r >= ss_t[i]) & (c + r < se_t[i])
        j = np.searchsorted(ds, r, side="right") - 1
        if j >= 0:
            out[k, :, 2] = (c + r >= ds[j]) & (c + r < de_t[j])
    return out


def convert(path, task_inp=False):
    with h5py.File(path, "r") as h:
        u = h["units"]
        cls, anno = dec(u["classification"][:]), dec(u["anno_name"][:])
        idx = u["spike_times_index"][:]
        be = h["acquisition/BehavioralEvents"]
        ds = be["delay_start_times/timestamps"][:]
        ps = np.sort(be["photostim_start_times/timestamps"][:])
        ss_t, se_t = be["sample_start_times/timestamps"][:], be["sample_stop_times/timestamps"][:]
        de_t = be["delay_stop_times/timestamps"][:]
        tr = h["intervals/trials"]
        tst = tr["start_time"][:]; instr = dec(tr["trial_instruction"][:])
        good = [i for i, c in enumerate(cls) if c == "good" and coarse(anno[i])]
        spikes = {i: np.sort(u["spike_times"][(idx[i - 1] if i else 0):idx[i]]) for i in good}
    off = np.array([p - ds[ds <= p][-1] for p in ps if (ds <= p).any()])
    off_mode = float(np.median(off))
    stim_ds = {ds[ds <= p][-1] for p in ps if (ds <= p).any()}
    ctl = np.array([d + off_mode for d in ds if d not in stim_ds])
    ctl = ctl[(ctl + T0 > 0)]
    stim = ps[(np.abs(off - off_mode) < 0.05)] if len(off) == len(ps) else ps     # one stim timing per session

    by_reg = {}
    for i in good:
        c = bin_counts(spikes[i], ctl)
        if c.sum() / (len(ctl) * (T1 - T0)) >= MIN_HZ:
            by_reg.setdefault(coarse(anno[i]), []).append(i)
    regs = [r for r in ORDER if len(by_reg.get(r, [])) >= MIN_UNITS]
    if "ALM" not in regs or len(regs) < 2:
        print("skip", os.path.basename(path), {r: len(v) for r, v in by_reg.items()}); return None
    obs = [np.stack([bin_counts(spikes[i], ctl) for i in by_reg[r]], -1) for r in regs]      # [trials, T, N]
    sobs = [np.stack([bin_counts(spikes[i], stim) for i in by_reg[r]], -1) for r in regs]
    n = len(ctl)
    perm = np.random.default_rng(0).permutation(n)
    a, b = int(0.7 * n), int(0.85 * n)
    sid = os.path.basename(path).split("_behavior")[0].replace("sub-", "").replace("_ses-", "_")[:15]
    name = f"chen_{sid}"
    inp = np.zeros((n, obs[0].shape[1], len(regs), 1), np.float32)            # task inputs inferred (--no_task_inp)
    meta = dict(likelihood="poisson", regions=regs, graph=[], bin_s=BIN, t0=T0, stim_bin=int(round(-T0 / BIN)),
                source=os.path.basename(path), stim_offset_s=off_mode, message_delay=0,
                splits=dict(train=sorted(perm[:a].tolist()), val=sorted(perm[a:b].tolist()), test=sorted(perm[b:].tolist())),
                units={r: len(by_reg[r]) for r in regs}, n_stim=len(stim),
                note="Chen 2024 control (no-photostim) trials only; stim trials in _stim.npz, evaluation only")
    synth.save(name, obs, obs, inp, {}, meta)
    np.savez_compressed(os.path.join(synth.SYNTH, name + "_stim.npz"), meta=json.dumps(meta),
                        **{f"obs_{k}": o for k, o in enumerate(sobs)})
    if task_inp:
        ti = task_inputs(ctl, tst, instr, ss_t, se_t, ds, de_t)
        inp_t = np.repeat(ti[:, :, None], len(regs), 2)
        synth.save(name + "_ti", obs, obs, inp_t, {}, dict(meta, note=meta["note"] + "; inputs = known task variables"))
        tis = task_inputs(stim, tst, instr, ss_t, se_t, ds, de_t)
        np.savez_compressed(os.path.join(synth.SYNTH, name + "_ti_stim.npz"), meta=json.dumps(meta), inp=np.repeat(tis[:, :, None], len(regs), 2),
                            **{f"obs_{k}": o for k, o in enumerate(sobs)})
    print(name, "regions", meta["units"], "ctl", n, "stim", len(stim), f"offset {off_mode:.2f}s")
    return name


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--task_inp", action="store_true")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(RAW, "*.nwb")))
    if not a.all:
        files = [f for f in files if any(s in f for s in a.sessions)]
    for k, f in enumerate(files):
        print(f"[{k+1}/{len(files)}]", flush=True, end=" ")
        convert(f, a.task_inp)
