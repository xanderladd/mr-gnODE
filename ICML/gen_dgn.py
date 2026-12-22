"""Run IRCB-26's generate_data.py with DataLoader workers forced to 0 (Windows: 16 spawned workers exhaust RAM).
  python gen_dgn.py <experiment> --run_name X --seed S [generate_data.py args]"""
import sys, runpy, functools
from pathlib import Path
ROOT = Path("D:/mr-gnODE/ICML/external/IRCB-26")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import torch.utils.data as tud
import datamodules.base as base
_DL = tud.DataLoader
def DL(*a, **k):
    k["num_workers"] = 0; k.pop("persistent_workers", None); return _DL(*a, **k)
base.DataLoader = DL
sys.argv = [str(ROOT / "scripts" / "generate_data.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
