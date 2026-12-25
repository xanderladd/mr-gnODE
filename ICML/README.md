# MR-gnODE → ICML

Code lives here; data and run outputs live on `D:/mr-gnODE/ICML` (same layout; see `paths.py`, override with `MRG_DATA`).
Env: `c:/Users/xander/code/multi_region_env` (torch 2.6 + CUDA).

**Hyak agent: MR-LFADS head-to-head -> read `hyak/HYAK_MRLFADS.md`.**

| file | what |
|---|---|
| `paths.py` | repo/data-drive paths |
| `synth.py` | synthetic datasets with ground truth → `D:/.../data/synth/*.npz` (`evmotor`, `mrnn_{comm,nocomm,common,chain}`, `*_silence<s>`) |
| `model.py` | vectorized MR-gnODE (same architecture as `models/mr_gnode.py`); `mode=legacy` (own activity as input = workshop passthrough) or `mode=latent` (step-0 fix) |
| `train.py` | one run: train (CUDA-graphed step, early stopping, `log.jsonl`) + test metrics (`metrics.json`) |
| `sweep.py` | parallel grid runner with ETA; resumable |
| `analyze_step0.py` / `analyze_step1.py` / `analyze_step2.py` | step figures → `D:/.../runs/step*_summary.png` |
| `perturb_eval.py` | in-silico vs ground-truth silencing (synthetic analogue of the Chen opto test) |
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

## Step 2 (message form ladder + silencing test)
`--msg gated|lin|rate|phi|phik`, `--comm_dim k`, `--msg_ib λ`: L0 workshop gated channel ODE; L1 m = W h_src;
L2 m = W rate_src (MR-LFADS-style); L3 m = φ(h_src); L4 m = K∗φ(h_src) (stable diagonal LTI filter);
L5 = L4 + unit-noise Gaussian channel with cost λ·½|φ|² nats (rate limit, per-channel nats reported).
New dataset `mrnn_chain` (B also gets its own input, so B→C carries content A lacks; in `mrnn_comm`, A's rates
predict 91% of the B→C message, so A→C vs B→C is not identifiable there). New metrics: GT message recovery,
effect variance, test ELBO terms. `synth.py silence:<variant>:<s>` reruns the simulator with region s's outputs
silenced (same random draws); `perturb_eval.py` compares in-silico silencing (all channels leaving s zeroed) with it.
`--pert_train s:frac` trains with frac of train trials replaced by silenced-s trials (channels out of s zeroed on them).
Grids `step2` (87 runs), `step2b` (16 runs); figure `analyze_step2.py` → `D:/.../runs/step2_summary.png`.

## Step 3 (inferred inputs)
`--u_inf n` adds n inferred input dims per region: a per-region GRU (`--u_enc causal|bidir`, `--u_hidden`) on that
region's held-in observations → Gaussian q(u_t), learned per-region Gaussian prior, KL summed over t·dims weighted
by `--beta_u` (same warm-up as `--kl_warm`); inferred inputs are concatenated to the task inputs.
`--no_task_inp` withholds the known inputs. Metrics: `u_nats_per_bin`, `test_klu`, `u_recovery` (CV ridge R² of
true own input / hidden common drive / source input from each region's posterior-mean inputs). `synth.py` now
saves the hidden common drive. Grid `step3` (112 runs: A ladder with task inputs withheld, B β_u 0.1/10,
C known+inferred, D bidirectional encoder); figure `analyze_step3.py` → `D:/.../runs/step3_summary.png`.
Result (v1): inputs work on evidence→motor (own input R² 0.54, fit 0.99, reliance kept), but on the RNNs no β_u
gives useful inputs — β_u=1 closes them (≈0.008 nats/bin), β_u=0.1 overfits (val R² < 0), β_u=10 collapses the
whole model. With task inputs withheld, comm reliance falls 0.8→0.1 and silencing gains to ≈0.05 because the
source region itself is unmodelled. Known+inferred ≈ step 2 (inputs stay closed); the hidden common drive still
produces false reliance (≈0.1).

### Step 3b (AR(1) input prior)
`--u_prior ar1` (`--u_tau` init, bins): LFADS-style AR(1) prior on each inferred-input dim, closed-form KL against
the factorised posterior (checked against Monte Carlo). `input_metrics` adds lagged recovery (`*_lag`, u at −2..+4 bins).
Correction to v1: inferred inputs were NOT closed at β_u=1 (0.4–0.65 nats/bin per region; `test_klu` is per observed
entry). Grid `step3b` (52 runs); figure `analyze_step3b.py` → `D:/.../runs/step3b_summary.png`. Result: the prior is
not the bottleneck — lagged own-input recovery is ~0.45 for iid and AR(1) alike, source-region fit stays ~0.38 on
chain (0.9 with true inputs); β_u=0.3 diverges; the bidirectional encoder helps most (source 0.58, still rising at the
200-epoch cap). Hidden common drive IS recovered (lagged R² 0.65–0.74) and false reliance drops to ~0.05.
With inputs inferred, no-comm models fit as well as comm models everywhere (evmotor included); only evmotor's
input-information cost separates them (no-comm needs ~+1.2 nats/bin).

### Step 3c (coordinated dropout)
`--cd p`: each training step hides a random fraction p of held-in entries from all encoders (rescaled) and computes the
training loss only on the hidden entries + held-out neurons (AutoLFADS-style). Grid `step3c` (28 runs, p = 0.3);
shown in `analyze_step3b.py`. Result: small effect — bidir+CD is best so far (chain source fit 0.65, reliance 0.31,
silence-A→C gain 0.15 vs 0.70 with true inputs); with the iid prior CD shuts the inputs and the fit drops. The
autoencoding shortcut is not the main cause; how much of its input a region's own spikes reveal is.

## Step 4 (price-conditioned fits → phase diagrams; in progress)
`--yoto 1` (`--lbu`, `--lbm` log10 ranges): per-trial information prices (β_u inputs, β_m messages) drawn from a box and
given to the model (constant input channels, input-encoder input, per-channel message gain); validation averages 5
prices. `--msg_prior ar1`: messages coded like inputs (learned AR(1) prior + learned channel noise; `ar1_kl` helper).
`phase_eval.py` evaluates one fit on a price grid (fit, co-smoothing, unweighted ELBO, forecasting with inputs cut,
input/message nats, reliance, effectome cosine, silencing) → `phase.json`; `analyze_step4.py <tag>` → `runs/<tag>_phase.png`.
Grids step4 / step4b / step4c. Finding: once messages carry ANY information price they lose to inputs (dedicated
β_u=β_m=1 fits: reliance ≈0 on evmotor vs 0.62 with free messages). Pricing messages double-counts information the
source already paid for (MDL: forwarding a deterministic function of the state is free). The β_m axis is the wrong axis.

## Sanity checks (2026-12-21)
**Self-recovery** (`synth_self.py`: data from the model class itself, lin messages, d16 k2; self_chain / self_nocomm /
self_common; grids `self`, `self_ic`). With the 3-bin IC window the model fails on its own class (region A keeps a long
memory of h0; fit A ≈ 0.2). With a 20–60-bin window it recovers it: fits .91/.71/.66, no-comm cannot fake C (.21 vs .66),
no false links on self_nocomm, silencing gains A→B .41–.46, A→C .54–.57, B→C .69–.73.
**Baselines** (`baselines.py`: Granger lagged ridge on per-region PCs + VAR rollout): direction found (effectome cos
.66–.92), silencing poor (.05–.14 on spikes; up to .37 on noise-free rates = sanity check).
**IC window on the RNNs** (grid `mrnn_ic`): chain/comm results unchanged by 20/60 bins (B→C gain stays .39 →
a genuine attribution gap, not IC-limited). On mrnn_common a 60-bin window raises fit .08→.50 but the comm model
then routes the hidden drive through messages: false reliance ≈ 0.47 (no-comm fits .44). The IC window is a real
trade-off axis (state absorbs slow shared signal → messages distribute it).
**step4d** (AR(1) tau floor removed): YOTO now matches dedicated anchors on evmotor (reliance .62 vs .63/.64) and all
four rules pick correct settings there; on the RNNs (inputs inferred) messages stay unused, YOTO fit ~0.1 below
dedicated, and unused message channels still report ~5 nats/bin (accounting artifact, open).

## Step 4e and identifiability ceilings (2026-12-21)

**Message cost floor fixed (`--msg_prior ar1n`).** With `ar1` the learned white channel noise could not match the
learned AR(1) prior, so EVERY channel paid ~0.85 nats/bin at every price, dead or not. `ar1n` makes the channel noise
itself AR(1) with unit innovations and the same coefficient as the prior; q and p then share a covariance and the KL is
exactly 0.5 Σ(Δ_t − aΔ_{t−1})² (checked against the exact Gaussian KL), so a constant channel costs 0. Step 4e = step 4d
with `ar1n`: dead-channel nats 0.83–0.89 → 0.000 on the RNNs; evmotor unchanged; YOTO vs dedicated fit gap 0.03–0.045.
At near-free message prices the RNN channels still carry 17–40 nats/bin with reliance ≤ 0.04: the latent effect goes
into directions the target ignores (rate-space effect equal to the 0-nat channels'). Every rate-space measure ignores
it, so messages are judged in rate space (ceil_score.py) rather than by charging for the effect in training.

**Ceilings** (outputs in D:/mr-gnODE/ICML/ceilings):
- `ceil_oracle.py`: supervised bidirectional GRU trained on the GT (rates, inputs, drive) from the same held-in
  neurons = data limit for fit and input recovery.
- `truth_class.py`: the generator's own family (RNN: all 6 rank-2 links + an inferred shared drive; evmotor: two
  LSTMs, 1-D message each way), refit to the same data from the TRUE parameters (`--init gt`) and from a random start.
- `ceil_score.py`: one rate-space scorer for every model (fit, reliance, silencing, centred rate-space effectome,
  message recovery), so measures and ceilings are computed identically.
- `ceil_report.py`: fractions-of-ceiling heatmap (`ceil_fractions.png`) and the band figure (`ceil_band.png`).
  Ours = sweep grid `ceil` (20-bin IC window, L1 lin, known/inferred inputs, with/without comm, 2 seeds).

**Findings.**
1. Random-start true-family fits overfit/underfit (known-input RNN fits 0.65–0.77, below ours) - optimisation
   limited; the true start removes that.
2. Structure is a BAND, not a point: on the RNNs the true-start and random-start fits reach the same validation ELBO
   (inputs inferred: Δ ≈ 3e-5 per entry) with reliance 0.53–0.58 vs 0.03–0.04. With inputs inferred, "inputs explain
   everything" is as good an explanation of the data as the true communication; our model (reliance 0.06–0.10) sits at
   the low end of that band. This is an identifiability limit of likelihood, not (only) a model failure.
3. Known inputs: chain B→C (B has private inputs = an instrument) is partly identifiable: band 0.30–0.81, ours 0.39.
   comm B→C (B has no private input): band −0.05–0.68, ours 0.01-0.03, and the data slightly PREFER the random-start
   structure (ΔELBO −1.3e-3) - relayed vs direct A→C is not identifiable without an instrument.
4. Fractions where a single ceiling is meaningful: evmotor 0.8–1.0 on all measures; RNN known-input fit 0.92–0.97;
   inferred-input recovery 0.86–0.88 of the own-region oracle (input recovery is near its data limit).
5. Known-input MR-gnODE has no pathway for an unobserved common drive: mrnn_common fit 0.08 vs oracle 0.85
   (inferred: 0.75 of oracle). False reliance on common/nocomm stays ≤ 0.05.

## Tie robustness and the IRCB relay (2026-12-22)

**Tie on the hand-built RNNs** (`tie_eval.py`, `ceilings/tie.png`; 2 true-start + 3 random-start true-family fits per
condition, test ELBO with K=8 samples and held-out-neuron co-smoothing, paired per trial):
- Inputs inferred: every random start lands in the same low-communication basin (reliance 0.02–0.04), true starts keep
  0.47–0.58. Test ELBO favours the true start in 12/12 pairs but by only 1–2 nats/trial (~2 SE); co-smoothing favours
  it by 3.5–6 nats/trial (~10x the true-start seed spread). Not an exact tie: an optimisation basin, and held-out
  neurons detect it.
- Inputs known: test ELBO favours the less-communicating random start by 7–11 nats/trial while co-smoothing is neutral
  (likely IC-encoder/readout optimisation of the lr-1e-3 true-start fits; unchecked).

**IRCB-26 Relay-Decision** (MR-LFADS benchmark family; `dgn_relay.py`). IRCB's release config retrained here (seeds 0, 42,
`D:/mr-gnODE/ICML/dgn/gen_dgn.py`) does not learn the decision (accuracy <= 0.66; released D decodes it at 0.93–0.95).
The released network's weights were recovered by regression from its near-noiseless test.h5 states (free-run R^2
0.9998 on held-out trials); fresh trials recorded with them (`relay_n01/n05` = obs sd .01/.05; `relay_g*` Gaussian
evidence; `relay_z05` without hidden noise), each with a silencing counterfactual. The message equals the evidence.
- True family, inputs inferred: fits started AT the truth drift to reliance 0.27–0.36 (silencing gain 0.21–0.36;
  random starts the same), and beat the frozen truth (reliance 1.03) on test ELBO and co-smoothing
  (`ceilings/tie_relay.png`). Not the prior (same with Gaussian evidence), not the generator's hidden noise (same
  without it), not D's private noise (truth + D's own input still loses). Inputs known: the true start keeps ~1.0.
- `svi_check.py` (`ceilings/svi_relay_n05.png`): the truth's deficit shrinks 973 -> 487 -> 316 nats/trial (amortised ->
  per-trial posterior -> IWAE K=64). Mostly an inference artefact: a mean-field bound charges an explanation whose
  input uncertainty propagates through a message. Whether any deficit survives exact marginal likelihood is open.
- MR-gnODE (`sweep.py relay`, scored in rate space): inputs known -> reliance 0.87–0.93, silencing 0.69–0.78, eff cos
  1.0, but D fit 0.84 and message recovery 0.23–0.29 (the near-white message is not carried at full bandwidth). Inputs
  inferred -> fit 0.998 with or without communication, reliance 0.04–0.07.
- MR-LFADS's pass-decision fit used beta_u = 0.0075 and beta_m ~10x lower, chosen by held-out-neuron loss (paper
  App. C.2): i.e. prices that favour messages, consistent with the proper ELBO not doing so by itself.
