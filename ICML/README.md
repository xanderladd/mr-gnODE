# MR-gnODE → ICML

Code lives here; data and run outputs live on `D:/mr-gnODE/ICML` (same layout; see `paths.py`, override with `MRG_DATA`).
Env: `c:/Users/xander/code/multi_region_env` (torch 2.6 + CUDA).

| file | what |
|---|---|
| `paths.py` | repo/data-drive paths |
| `synth.py` | synthetic datasets with ground truth → `D:/.../data/synth/*.npz` (`evmotor`, `mrnn_{comm,nocomm,common}`) |
| `model.py` | vectorized MR-gnODE (same architecture as `models/mr_gnode.py`); `mode=legacy` (own activity as input = workshop passthrough) or `mode=latent` (step-0 fix) |
| `train.py` | one run: train (CUDA-graphed step, early stopping, `log.jsonl`) + test metrics (`metrics.json`) |
| `sweep.py` | parallel grid runner with ETA; resumable |
| `analyze_step0.py` | step-0 figure → `D:/.../runs/step0_summary.png` |
| `data_prep/chen_download.py` | download the 43 shortlisted DANDI 000363 sessions → `D:/.../data/chen2024/raw` |
| `data_prep/chen_qc.py` | per-session photoinhibition / 40 Hz artifact QC → `D:/.../data/chen2024/qc` |

## Step 0 (remove the passthrough)
`latent` mode: a region's own recorded activity is never an input. Region dynamics get only external task
inputs; initial states come from a per-region encoder that sees the first `ic_bins` (=3) bins only, so
anything later (e.g. the decision in evidence→motor) must arrive through communication.
Tests: held-out-trial R² vs noise-free ground truth, co-smoothing on 20% held-out neurons, communication
ablation at test time, and a model trained without communication.

Speed: batched group-major layout + whole-train-step CUDA graph ≈ 13× faster per epoch than the
original per-op loop (no Triton on Windows, so no `torch.compile`).

## Step 1 (VI over initial states)
`--vi 1`: q(h0_r | first `ic_bins` bins of region r) = diagonal Gaussian, learned Gaussian prior per region,
ELBO with KL warm-up (`--kl_warm`, no checkpoint selection before it ends), learned per-neuron noise for
Gaussian data, test predictions averaged over `--n_samp` posterior samples; metrics add `kl_nats` and
`calib`. Grid `step1` (A: VI vs deterministic, B: encoder window 3/10/whole trial, C: beta, D: n_train);
figure `analyze_step1.py` → `D:/.../runs/step1_summary.png`.
