"""IRCB-26 released datasets (gaussian) -> our synthetic format, keeping IRCB's own train / val / test trials and its
pct_100 held-out neurons, so that predictions can be scored with IRCB's evaluation code (ircb_eval.py).

  python ircb_convert.py delayed_memory              -> data/synth/ircb_delayed_memory.npz
  python ircb_convert.py cts_dm_1                    -> data/synth/ircb_cts_dm_1.npz   (cognitive suite, dm_1, network_1)

obs = clean = the released gaussian area activity (continuous hidden states). Ground-truth messages (one array per
directed pathway, from IRCB's channel layout) exist only on test trials; train / val trials hold zeros there.
"""
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth

from paths import DATA_ROOT
IRCB = os.path.join(DATA_ROOT, "external", "IRCB-26")
DATA = os.path.join(DATA_ROOT, "data", "ircb")
FOLDERS = {"delayed_memory": "ircb_delayed_memory_gaussian", "relay_decision": "ircb_relay_decision_gaussian",
           "cts_dm_1": "ircb_cognitive_task_suite_dm_1_network_1_gaussian",
           "cts_ctxt_dm_1": "ircb_cognitive_task_suite_ctxt_dm_1_network_1_gaussian",
           "cts_dly_go": "ircb_cognitive_task_suite_dly_go_network_1_gaussian",
           "cts_dms": "ircb_cognitive_task_suite_dms_network_1_gaussian"}


def ircb_modules():
    sys.path.insert(0, IRCB)
    from src.evaluation import io as eio, layouts
    return eio, layouts


def convert(task):
    eio, layouts = ircb_modules()
    folder = os.path.join(DATA, FOLDERS[task])
    test, tattrs = eio.load_h5(os.path.join(folder, "test.h5"))
    train, _ = eio.load_h5(os.path.join(folder, "train.h5"))
    val, _ = eio.load_h5(os.path.join(folder, "val.h5"))
    areas = eio.area_names(test)
    masks = eio.load_observation_masks(os.path.join(folder, "train.h5"), "pct_100")
    n = [len(x[f"area-{areas[0]}"]) for x in (train, val, test)]
    obs = [np.concatenate([x[f"area-{a}"] for x in (train, val, test)]).astype(np.float32) for a in areas]
    T = obs[0].shape[1]
    gt = {}
    key = layouts.message_keys(test)[0]
    for pw in layouts.message_pathways(key, test, tattrs):
        m = np.zeros((sum(n), T, pw.width), np.float32)
        m[n[0] + n[1]:] = test[key][..., pw.start:pw.end]
        gt[f"{pw.source_idx}->{pw.target_idx}"] = m
    delay = layouts.message_delay(key, test, tattrs)
    inp = np.zeros((sum(n), T, len(areas), 1), np.float32)       # inputs are inferred (run with --no_task_inp)
    meta = dict(likelihood="gaussian", regions=areas, graph=[[int(k.split("->")[0]), int(k.split("->")[1])] for k in gt],
                bin_s=0.01, ircb_folder=folder, ircb_task=task, message_delay=delay, message_key=key,
                held_out_idx=[np.asarray(masks[a]["held-out"]).astype(int).tolist() for a in areas],
                splits=dict(train=list(range(n[0])), val=list(range(n[0], n[0] + n[1])), test=list(range(n[0] + n[1], sum(n)))),
                note=f"IRCB-26 {task} (gaussian) as released; obs = clean = released area activity")
    print(task, "areas", areas, "neurons", [o.shape[-1] for o in obs], "trials train/val/test", n, "T", T,
          "pathways", {k: v.shape[-1] for k, v in gt.items()}, "delay", delay)
    return synth.save(f"ircb_{task}", obs, obs, inp, gt, meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="+", choices=list(FOLDERS))
    for t in ap.parse_args().tasks:
        convert(t)
