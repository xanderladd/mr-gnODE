"""Write an MR-LFADS config folder (configs/<name>/) for an IRCB-26 dataset, from the authors' delayed-memory example.

Dimensions follow the paper's Table S1: gen = 2*N_neu, fac = N_neu; inferred-input / message dims per family
(Cognitive Task Suite = their Exp. 3: co 6, com 10). KL scales are the repo example's (co 1, com 0.1; beta_u = 10 beta_m).
  python make_config.py <dataset folder name under data/ircb> [--co 6 --com 10]
"""
import argparse, copy, h5py, yaml
from pathlib import Path

HERE = Path(__file__).resolve().parent
import os
DATA = Path(os.environ.get("MRG_ROOT", "D:/mr-gnODE/ICML")) / "data" / "ircb"
ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--co", type=int, default=6)
ap.add_argument("--com", type=int, default=10)
ap.add_argument("--name", default=None)
a = ap.parse_args()

with h5py.File(DATA / a.dataset / "train.h5", "r") as f:
    areas = sorted(k[5:] for k in f.keys() if k.startswith("area-"))
    sizes = {ar: f[f"area-{ar}"].shape[-1] for ar in areas}
    T = f[f"area-{areas[0]}"].shape[1]
src = HERE / "configs" / "delayed_memory"
out = HERE / "configs" / (a.name or a.dataset.replace("ircb_", "").replace("_gaussian", ""))
out.mkdir(parents=True, exist_ok=True)
for sub in ["callbacks"]:
    (out / sub).mkdir(exist_ok=True)
    (out / sub / f"{sub}.yaml").write_text((src / sub / f"{sub}.yaml").read_text())
(out / "main.yaml").write_text((src / "main.yaml").read_text())

model_txt = (src / "model" / "model.yaml").read_text()
head, areas_block = model_txt.split("areas_params:")
a0 = areas_block.split("    A1:")[0]                       # template block for one area (text, keeps ${} refs)
head = head.replace("num_other_areas: 2", f"num_other_areas: {len(areas) - 1}").replace("seq_len: 200", f"seq_len: {T}")
hn = "hn_indices:\n" + "".join(f"  {ar}:\n    - [0, 1, 2, 3, 4]\n" for ar in areas)
head = head.split("hn_indices:")[0] + hn + "\n# ----- LEARNING RATE" + head.split("# ----- LEARNING RATE")[1]
blocks = []
for ar in areas:
    b = a0.replace("A0", ar).replace("n0: 512", f"n0: {sizes[ar]}")
    b = b.replace("data_dim: 64", f"data_dim: {min(64, sizes[ar])}")
    b = b.replace("co_dim: 6", f"co_dim: {a.co}").replace("com_dim: 12", f"com_dim: {a.com}")
    blocks.append(b.rstrip() + "\n\n")
(out / "model").mkdir(exist_ok=True)
(out / "model" / "model.yaml").write_text(head + "areas_params:" + "".join(blocks))

dm = yaml.safe_load((src / "datamodule" / "datamodule.yaml").read_text())
dm["filename"] = a.dataset
dm["area_names"] = areas
with h5py.File(DATA / a.dataset / "test.h5", "r") as f:
    dm["info"] = [k for k in f.keys() if k.startswith("truth-") or k.startswith("message-")]
(out / "datamodule").mkdir(exist_ok=True)
(out / "datamodule" / "datamodule.yaml").write_text("_target_: mrlfads.datamodules.PresplitDataModule\n" +
    yaml.safe_dump({k: v for k, v in dm.items() if k != "_target_"}, sort_keys=False))
print("wrote", out, sizes)
