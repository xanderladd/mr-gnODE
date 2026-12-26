"""Code lives in the repo (mr-gnODE/ICML); data and run outputs live on D: (D:/mr-gnODE/ICML)."""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(REPO, "ICML")
DATA_ROOT = os.environ.get("MRG_DATA") or os.environ.get("MRG_ROOT") or "D:/mr-gnODE/ICML"   # Hyak: MRG_ROOT (hyak/env.sh)
SYNTH = os.path.join(DATA_ROOT, "data", "synth")
RUNS = os.path.join(DATA_ROOT, "runs")
CHEN = os.path.join(DATA_ROOT, "data", "chen2024")
for p in (SYNTH, RUNS):
    os.makedirs(p, exist_ok=True)
