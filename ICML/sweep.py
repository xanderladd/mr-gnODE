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

# ---- step 1: variational initial states.  Jobs carry a label + extra train.py args.
FULL = {"evmotor": 30, "mrnn_comm": 60, "mrnn_nocomm": 60, "mrnn_common": 60}
S1 = []
for d in ["evmotor", "mrnn_comm", "mrnn_nocomm", "mrnn_common"]:            # A: VI vs step-0 deterministic
    for nc in [False, True]:
        for s in [0, 1, 2]:
            S1.append(dict(data=d, seed=s, label=f"A_vi{'_nocomm' if nc else ''}",
                           extra=["--vi", "1"] + (["--no-comm"] if nc else [])))
for d in ["evmotor", "mrnn_comm"]:                                          # B: encoder window x VI x comm
    for k in [10, FULL[d]]:
        for vi in [1, 0]:
            for nc in [False, True]:
                for s in [0, 1]:
                    S1.append(dict(data=d, seed=s, label=f"B_w{k}_{'vi' if vi else 'det'}{'_nocomm' if nc else ''}",
                                   extra=["--ic_bins", str(k), "--vi", str(vi)] + (["--no-comm"] if nc else [])))
    for nc in [False, True]:                                                # B: deterministic, 3 bins (w3 VI = A)
        for s in [0, 1]:
            S1.append(dict(data=d, seed=s, label=f"B_w3_det{'_nocomm' if nc else ''}",
                           extra=["--ic_bins", "3", "--vi", "0"] + (["--no-comm"] if nc else [])))
    for b in [0.3, 3.0]:                                                    # C: beta
        for s in [0, 1]:
            S1.append(dict(data=d, seed=s, label=f"C_beta{b}", extra=["--vi", "1", "--beta", str(b)]))
    for n in [100, 200, 500]:                                               # D: training-set size
        for vi in [1, 0]:
            for s in [0, 1]:
                S1.append(dict(data=d, seed=s, label=f"D_n{n}_{'vi' if vi else 'det'}",
                               extra=["--vi", str(vi), "--n_train", str(n), "--bs", str(min(64, n // 4))]))
GRIDS["step1"] = S1

# ---- step 2: message ladder (all VI, 3-bin encoder).  L0 = workshop gated channel (k 32); L1-L5 k = 4.
LADDER = {"L0_gated": ["--msg", "gated"],
          "L1_lin": ["--msg", "lin", "--comm_dim", "4"],
          "L2_rate": ["--msg", "rate", "--comm_dim", "4"],
          "L3_phi": ["--msg", "phi", "--comm_dim", "4"],
          "L4_phik": ["--msg", "phik", "--comm_dim", "4"],
          "L5_phik_ib1": ["--msg", "phik", "--comm_dim", "4", "--msg_ib", "1"]}
S2 = []
for d in ["evmotor", "mrnn_comm", "mrnn_chain", "mrnn_nocomm"]:
    for lab, ex in LADDER.items():
        for s in [0, 1, 2]:
            S2.append(dict(data=d, seed=s, label=lab, extra=["--vi", "1"] + ex))
for s in [0, 1, 2]:
    S2.append(dict(data="mrnn_chain", seed=s, label="nocomm", extra=["--vi", "1", "--no-comm"]))
for d in ["evmotor", "mrnn_chain"]:
    for lam in ["0.1", "10"]:
        for s in [0, 1]:
            S2.append(dict(data=d, seed=s, label=f"L5_phik_ib{lam}",
                           extra=["--vi", "1", "--msg", "phik", "--comm_dim", "4", "--msg_ib", lam]))
for d in ["mrnn_comm", "mrnn_chain"]:
    for s in [0, 1]:
        S2.append(dict(data=d, seed=s, label="L0_gated_k4", extra=["--vi", "1", "--msg", "gated", "--comm_dim", "4"]))
GRIDS["step2"] = S2

# ---- step 2b: training on perturbation trials (25% of train trials with region s silenced)
S2B = []
for d in ["mrnn_chain", "mrnn_comm"]:
    for ps in [0, 1]:
        for lab, ex in [("L0_gated", ["--msg", "gated"]), ("L1_lin", ["--msg", "lin", "--comm_dim", "4"])]:
            for s in [0, 1]:
                S2B.append(dict(data=d, seed=s, label=f"{lab}_pert{ps}",
                                extra=["--vi", "1", "--pert_train", f"{ps}:0.25"] + ex))
GRIDS["step2b"] = S2B

# ---- step 3: inferred inputs (all VI, 3-bin IC encoder, causal input encoder, u_inf 4)
D3 = ["evmotor", "mrnn_comm", "mrnn_chain", "mrnn_nocomm", "mrnn_common"]
RUNG3 = {k: v for k, v in LADDER.items() if k != "L5_phik_ib1"}
S3 = []
U = ["--vi", "1", "--u_inf", "4"]
for d in D3:                       # A: MR-LFADS setting -- known inputs withheld, inputs inferred
    for lab, ex in list(RUNG3.items()) + [("nocomm", ["--msg", "lin", "--comm_dim", "4", "--no-comm"])]:
        for s in [0, 1]:
            S3.append(dict(data=d, seed=s, label=f"A_{lab}", extra=U + ["--no_task_inp"] + ex))
for d in ["evmotor", "mrnn_chain", "mrnn_common"]:   # B: beta_u sweep (L1, comm vs no comm)
    for bu in ["0.1", "10"]:
        for nc in [False, True]:
            for s in [0, 1]:
                S3.append(dict(data=d, seed=s, label=f"B_bu{bu}{'_nocomm' if nc else ''}",
                               extra=U + ["--no_task_inp", "--beta_u", bu] + RUNG3["L1_lin"] + (["--no-comm"] if nc else [])))
for d in D3:                       # C: known inputs GIVEN + inferred inputs (absorbs hidden drive? steals comm?)
    for nc in [False, True]:
        for s in [0, 1]:
            S3.append(dict(data=d, seed=s, label=f"C_known{'_nocomm' if nc else ''}",
                           extra=U + RUNG3["L1_lin"] + (["--no-comm"] if nc else [])))
for d in ["evmotor", "mrnn_chain"]:  # D: acausal (bidirectional) input encoder
    for nc in [False, True]:
        for s in [0, 1]:
            S3.append(dict(data=d, seed=s, label=f"D_bidir{'_nocomm' if nc else ''}",
                           extra=U + ["--no_task_inp", "--u_enc", "bidir"] + RUNG3["L1_lin"] + (["--no-comm"] if nc else [])))
GRIDS["step3"] = S3

S3B = []                           # step 3b: AR(1) input prior vs iid, beta_u sweep; known inputs withheld, L1
for d in ["evmotor", "mrnn_chain", "mrnn_common"]:
    for lab, ex in [("iid_bu1", ["--beta_u", "1"])] + [(f"ar1_bu{b}", ["--u_prior", "ar1", "--beta_u", b]) for b in ["0.3", "1", "3"]]:
        for nc in [False, True]:
            for s in [0, 1]:
                S3B.append(dict(data=d, seed=s, label=f"{lab}{'_nocomm' if nc else ''}",
                                extra=U + ["--no_task_inp"] + ex + RUNG3["L1_lin"] + (["--no-comm"] if nc else [])))
for nc in [False, True]:           # bidirectional encoder with the AR(1) prior
    for s in [0, 1]:
        S3B.append(dict(data="mrnn_chain", seed=s, label=f"ar1_bu1_bidir{'_nocomm' if nc else ''}",
                        extra=U + ["--no_task_inp", "--u_prior", "ar1", "--u_enc", "bidir"] + RUNG3["L1_lin"] + (["--no-comm"] if nc else [])))
GRIDS["step3b"] = S3B

S3C = []                           # step 3c: coordinated dropout (0.3) on the step-3b conditions
for d in ["evmotor", "mrnn_chain", "mrnn_common"]:
    for lab, ex in [("iid_bu1", []), ("ar1_bu1", ["--u_prior", "ar1"])] + ([("ar1_bu1_bidir", ["--u_prior", "ar1", "--u_enc", "bidir"])] if d == "mrnn_chain" else []):
        for nc in [False, True]:
            for s in [0, 1]:
                S3C.append(dict(data=d, seed=s, label=f"{lab}_cd{'_nocomm' if nc else ''}",
                                extra=U + ["--no_task_inp", "--cd", "0.3"] + ex + RUNG3["L1_lin"] + (["--no-comm"] if nc else [])))
GRIDS["step3c"] = S3C

S4 = []                            # step 4: price-conditioned (YOTO) fits -> phase diagrams (phase_eval.py)
for d in ["evmotor", "mrnn_chain", "mrnn_common"]:
    for nc in [False, True]:
        for s in [0, 1]:
            S4.append(dict(data=d, seed=s, label=f"yoto{'_nocomm' if nc else ''}",
                           extra=U + ["--no_task_inp", "--u_prior", "ar1", "--yoto", "1", "--epochs", "400",
                                      "--patience", "60"] + RUNG3["L1_lin"] + (["--no-comm"] if nc else [])))
GRIDS["step4"] = S4

S4B = []                           # step 4b: messages charged with the same AR(1) code as the inputs; multi-price validation
for d in ["evmotor", "mrnn_chain", "mrnn_common"]:
    for nc in [False, True]:
        for s in [0, 1]:
            S4B.append(dict(data=d, seed=s, label=f"yoto{'_nocomm' if nc else ''}",
                            extra=U + ["--no_task_inp", "--u_prior", "ar1", "--yoto", "1", "--msg_prior", "ar1",
                                       "--epochs", "400", "--patience", "100"] + RUNG3["L1_lin"] + (["--no-comm"] if nc else [])))
GRIDS["step4b"] = S4B

S4C = []                           # step 4c: + learned message noise (messages coded exactly like inputs);
for d in ["evmotor", "mrnn_chain", "mrnn_common"]:   # anchors: dedicated fits at beta_u = beta_m = 1
    for nc in [False, True]:
        for s in [0, 1]:
            S4C.append(dict(data=d, seed=s, label=f"yoto{'_nocomm' if nc else ''}",
                            extra=U + ["--no_task_inp", "--u_prior", "ar1", "--yoto", "1", "--msg_prior", "ar1",
                                       "--epochs", "400", "--patience", "100"] + RUNG3["L1_lin"] + (["--no-comm"] if nc else [])))
    for s in [0, 1]:
        S4C.append(dict(data=d, seed=s, label="fixed_bu1_bm1",
                        extra=U + ["--no_task_inp", "--u_prior", "ar1", "--msg_ib", "1", "--msg_prior", "ar1",
                                   "--epochs", "400", "--patience", "100"] + RUNG3["L1_lin"]))
GRIDS["step4c"] = S4C

S4D = []                           # step 4d: AR(1) tau may -> 0 (no KL floor for unused dims); cheaper messages;
YB = U + ["--no_task_inp", "--u_prior", "ar1", "--msg_prior", "ar1", "--epochs", "400", "--patience", "100"] + RUNG3["L1_lin"]
for d in ["evmotor", "mrnn_chain", "mrnn_common"]:   # anchors = dedicated fits at two grid prices
    for nc in [False, True]:
        for s in [0, 1]:
            S4D.append(dict(data=d, seed=s, label=f"yoto{'_nocomm' if nc else ''}",
                            extra=YB + ["--yoto", "1", "--lbu=-0.5,1.5", "--lbm=-4,1"] + (["--no-comm"] if nc else [])))
    for bu in ["1", "10"]:
        for s in [0, 1]:
            S4D.append(dict(data=d, seed=s, label=f"fixed_bu{bu}_bm0.0316", extra=YB + ["--beta_u", bu, "--msg_ib", "0.0316"]))
GRIDS["step4d"] = S4D
GRIDS["step4e"] = [dict(j, extra=[x if x != "ar1" or j["extra"][i - 1] != "--msg_prior" else "ar1n"
                                    for i, x in enumerate(j["extra"])]) for j in S4D]   # 4d with zero-floor ar1n message code


SELF = []                          # self-recovery: data from the model class itself (synth_self.py)
for d in ["self_chain", "self_nocomm", "self_common"]:
    for nc in [False, True]:
        for s in [0, 1]:
            SELF.append(dict(data=d, seed=s, label=f"known{'_nocomm' if nc else ''}",
                             extra=["--vi", "1"] + RUNG3["L1_lin"] + (["--no-comm"] if nc else [])))
            SELF.append(dict(data=d, seed=s, label=f"inferred{'_nocomm' if nc else ''}",
                             extra=U + ["--no_task_inp", "--u_prior", "ar1"] + RUNG3["L1_lin"] + (["--no-comm"] if nc else [])))
GRIDS["self"] = SELF
SELF_IC = []                       # self-recovery with longer initial-state encoder windows (known inputs)
for d in ["self_chain", "self_nocomm"]:
    for ic in ["20", "60"]:
        for nc in [False, True]:
            SELF_IC.append(dict(data=d, seed=0, label=f"known_ic{ic}{'_nocomm' if nc else ''}",
                                extra=["--vi", "1", "--ic_bins", ic] + RUNG3["L1_lin"] + (["--no-comm"] if nc else [])))
GRIDS["self_ic"] = SELF_IC
CEIL_OURS = []                     # MR-gnODE runs scored against the identifiability ceilings (20-bin IC window)
for d in ["evmotor", "mrnn_chain", "mrnn_comm", "mrnn_common", "mrnn_nocomm"]:
    for nc in [False, True]:
        for s in [0, 1]:
            tail = ["--ic_bins", "20"] + RUNG3["L1_lin"] + (["--no-comm"] if nc else [])
            CEIL_OURS.append(dict(data=d, seed=s, label=f"known{'_nocomm' if nc else ''}", extra=["--vi", "1"] + tail))
            CEIL_OURS.append(dict(data=d, seed=s, label=f"inferred{'_nocomm' if nc else ''}",
                                  extra=U + ["--no_task_inp", "--u_prior", "ar1"] + tail))
GRIDS["ceil"] = CEIL_OURS
RELAY = []                         # IRCB-26 Relay-Decision DGN re-recorded with known weights (dgn_relay.py)
for d in ["relay_n01", "relay_n05"]:
    for nc in [False, True]:
        for s in [0, 1]:
            tail = ["--ic_bins", "20"] + RUNG3["L1_lin"] + (["--no-comm"] if nc else [])
            RELAY.append(dict(data=d, seed=s, label=f"known{'_nocomm' if nc else ''}", extra=["--vi", "1"] + tail))
            RELAY.append(dict(data=d, seed=s, label=f"inferred{'_nocomm' if nc else ''}",
                              extra=U + ["--no_task_inp", "--u_prior", "ar1"] + tail))
GRIDS["relay"] = RELAY
# ---- 2026-12-22 overnight: input-encoder scope x message delay (inputs inferred)
# enc: "causal" = own region, past only (default so far); "global" = all regions, bidirectional.
# lag: 2 = legacy (target sees source t-2), 0 = same step.
ABL = []
INF = U + ["--no_task_inp", "--u_prior", "ar1", "--ic_bins", "20"] + RUNG3["L1_lin"]
for d in ["relay_n05", "mrnn_chain", "mrnn_comm", "evmotor"]:
    for enc in ["causal", "global"]:
        for lag in ["2", "0"]:
            for s in [0, 1, 2]:
                ABL.append(dict(data=d, seed=s, label=f"{enc}_lag{lag}", extra=INF + ["--u_enc", enc, "--msg_lag", lag]))
for d in ["relay_n05", "mrnn_chain", "mrnn_comm", "evmotor", "mrnn_nocomm", "mrnn_common"]:
    for enc, lag in ([("global", "0")] if d in ("relay_n05", "mrnn_chain", "mrnn_comm", "evmotor") else [("causal", "2"), ("global", "0")]):
        for s in [0, 1]:
            ABL.append(dict(data=d, seed=s, label=f"{enc}_lag{lag}_nocomm",
                            extra=INF + ["--u_enc", enc, "--msg_lag", lag, "--no-comm"]))
    if d in ("mrnn_nocomm", "mrnn_common"):       # false-positive controls: comm model in both settings
        for enc, lag in [("causal", "2"), ("global", "0")]:
            for s in [0, 1]:
                ABL.append(dict(data=d, seed=s, label=f"{enc}_lag{lag}", extra=INF + ["--u_enc", enc, "--msg_lag", lag]))
for lag in ["1", "0"]:                            # known inputs: does the delay fix restore same-index message recovery?
    for s in [0, 1]:
        ABL.append(dict(data="relay_n05", seed=s, label=f"known_lag{lag}",
                        extra=["--vi", "1", "--ic_bins", "20"] + RUNG3["L1_lin"] + ["--msg_lag", lag]))
GRIDS["ablate"] = ABL
# which change makes common drive look like communication? the two missing cells on the controls
GRIDS["ablate"] = ABL + [dict(data=d, seed=s, label=f"{enc}_lag{lag}", extra=INF + ["--u_enc", enc, "--msg_lag", lag])
                         for d in ["mrnn_common", "mrnn_nocomm"] for enc, lag in [("global", "2"), ("causal", "0")] for s in [0, 1]]
# wave 3 (2026-12-23 early): shared input priced once (does false comm on common drive vanish?) and the closed-loop
# input posterior (does the inference fix that closed the relay truth's gap help MR-gnODE?)
W3 = []
for d in ["mrnn_common", "mrnn_chain", "mrnn_comm", "mrnn_nocomm", "relay_n05"]:
    for enc, lag, sh in [("global", "2", "2"), ("closed", "2", "0"), ("closed", "2", "2"), ("closed", "0", "0")]:
        for s in [0, 1]:
            W3.append(dict(data=d, seed=s, label=f"{enc}_lag{lag}_sh{sh}",
                           extra=INF + ["--u_enc", enc, "--msg_lag", lag, "--u_shared", sh]))
GRIDS["ablate"] = GRIDS["ablate"] + W3
# wave 5 (2026-12-23 morning): selection rule (closed-loop with vs without shared input, keep the better co-smoother)
# on the relay (same-step messages) and a third seed on the RNN nets
W5 = [dict(data="relay_n05", seed=s, label=f"closed_lag0_sh{sh}", extra=INF + ["--u_enc", "closed", "--msg_lag", "0", "--u_shared", sh])
      for sh, s in [("2", 0), ("2", 1), ("0", 1)]]
W5 += [dict(data=d, seed=2, label=f"closed_lag2_sh{sh}", extra=INF + ["--u_enc", "closed", "--msg_lag", "2", "--u_shared", sh])
       for d in ["mrnn_common", "mrnn_nocomm", "mrnn_chain", "mrnn_comm"] for sh in ["0", "2"]]
GRIDS["ablate"] = GRIDS["ablate"] + W5
# wave 6: same-step messages with the closed-loop encoder on the RNN nets (one message-delay setting for IRCB)
W6 = [dict(data=d, seed=s, label=f"closed_lag0_sh{sh}", extra=INF + ["--u_enc", "closed", "--msg_lag", "0", "--u_shared", sh])
      for d in ["mrnn_common", "mrnn_nocomm", "mrnn_chain", "mrnn_comm"] for sh in ["0", "2"] for s in [0, 1, 2]
      if not (sh == "0" and s < 2)]          # closed_lag0_sh0 seeds 0-1 are already in W3
GRIDS["ablate"] = GRIDS["ablate"] + W6
# wave 7 (loop iteration 1): learned per-channel delay mixture (msg_lag 3) and neuron-level coordinated dropout
# (train on held-out-neuron prediction = co-smoothing as the objective), each with / without the shared input
W7 = []
for d in ["mrnn_common", "mrnn_nocomm", "mrnn_chain", "mrnn_comm"]:
    for s in [0, 1]:
        for sh in ["0", "2"]:
            W7.append(dict(data=d, seed=s, label=f"closed_lag3_sh{sh}", extra=INF + ["--u_enc", "closed", "--msg_lag", "3", "--u_shared", sh]))
            W7.append(dict(data=d, seed=s, label=f"closedcd_lag2_sh{sh}", extra=INF + ["--u_enc", "closed", "--msg_lag", "2", "--u_shared", sh,
                                                                                    "--cd", "0.3", "--cd_unit", "neuron"]))
GRIDS["ablate"] = GRIDS["ablate"] + W7
# wave 8 (loop iteration 2): shared-input fits over-paid nats (open-loop shared posterior) and sat in a worse optimum
# than s = 0 -> closed-loop shared input (s_enc closed), and no KL warm-up (inputs not free early in training)
W8 = []
for d in ["mrnn_common", "mrnn_nocomm", "mrnn_chain", "mrnn_comm"]:
    for s in [0, 1]:
        CL = INF + ["--u_enc", "closed", "--msg_lag", "2"]
        W8.append(dict(data=d, seed=s, label="closedsc_lag2_sh2", extra=CL + ["--u_shared", "2", "--s_enc", "closed"]))
        W8.append(dict(data=d, seed=s, label="closedsckw_lag2_sh2", extra=CL + ["--u_shared", "2", "--s_enc", "closed", "--kl_warm", "1"]))
        W8.append(dict(data=d, seed=s, label="closedkw_lag2_sh0", extra=CL + ["--u_shared", "0", "--kl_warm", "1"]))
GRIDS["ablate"] = GRIDS["ablate"] + W8
# wave 9 (loop iteration 3): with the closed-loop shared input, comm/chain are an exact nats TIE between shared input
# and messages, common is not (shared wins by ~9 nats) -> Occam tie-breaker: shared input priced 1+eps
W9 = [dict(data=d, seed=s, label=f"closedsc{bs.replace('.', '')}_lag2_sh2",
           extra=INF + ["--u_enc", "closed", "--msg_lag", "2", "--u_shared", "2", "--s_enc", "closed", "--beta_s", bs])
      for d in ["mrnn_common", "mrnn_nocomm", "mrnn_chain", "mrnn_comm"] for s in [0, 1, 2] for bs in ["1.1", "1.25", "1.5", "2.0"]]
GRIDS["ablate"] = GRIDS["ablate"] + W9
MRNN_IC = []                       # same IC-window test on the hand-built RNNs (known inputs)
for d in ["mrnn_chain", "mrnn_comm", "mrnn_common"]:
    for ic in ["20", "60"]:
        for nc in [False, True]:
            MRNN_IC.append(dict(data=d, seed=0, label=f"known_ic{ic}{'_nocomm' if nc else ''}",
                                extra=["--vi", "1", "--ic_bins", ic] + RUNG3["L1_lin"] + (["--no-comm"] if nc else [])))
GRIDS["mrnn_ic"] = MRNN_IC

# IRCB (2026-12-23): the frozen Occam procedure (5 restarts, z > 1.5 on test -ELBO) on IRCB delayed memory and
# cognitive-suite dm_1; message delay read from each dataset's meta (--msg_delay -1)
IRCB_D = ["ircb_cts_dm_1", "ircb_delayed_memory"]
IC = INF + ["--u_enc", "closed", "--msg_delay", "-1"]
GRIDS["ircb"] = [dict(data=d, seed=s, label=lab, extra=IC + ex) for d in IRCB_D for s in range(5)
                 for lab, ex in [("closed_sh0", ["--u_shared", "0"]), ("closedsc_sh2", ["--u_shared", "2", "--s_enc", "closed"])]]

# the other 3 cognitive-suite tasks (network_1), seed-major so a partial run has balanced restarts per arm
GRIDS["ircb_cts3"] = [dict(data=d, seed=s, label=lab, extra=IC + ex) for s in range(5)
                      for d in ["ircb_cts_ctxt_dm_1", "ircb_cts_dly_go", "ircb_cts_dms"]
                      for lab, ex in [("closed_sh0", ["--u_shared", "0"]), ("closedsc_sh2", ["--u_shared", "2", "--s_enc", "closed"])]]

# MR-LFADS-style message-favouring prices (2026-12-24): raise the input price beta_u (our messages are already free).
# Does a beta_u that rescues the relay (messages-only, same-step) keep the controls (with the shared input) at 0?
PRICE = []
for bu in ["3", "10"]:
    PRICE.append(dict(data="relay_n05", seed=0, label=f"closed_lag0_sh0_bu{bu}",
                      extra=INF + ["--u_enc", "closed", "--msg_lag", "0", "--u_shared", "0", "--beta_u", bu]))
    for dd in ["mrnn_common", "mrnn_nocomm", "mrnn_comm"]:
        for lab, ex in [("closed_lag2_sh0", ["--u_shared", "0"]), ("closedsc_lag2_sh2", ["--u_shared", "2", "--s_enc", "closed"])]:
            PRICE.append(dict(data=dd, seed=0, label=f"{lab}_bu{bu}",
                              extra=INF + ["--u_enc", "closed", "--msg_lag", "2", "--beta_u", bu] + ex))
GRIDS["price"] = PRICE

# delayed memory is high-dimensional (32 PCs = 56-74% of each area's variance): latent d 32 caps R^2 ~.5; MR-LFADS
# uses a 1024-unit generator / 64 factors per area. Capacity check at d 128 (seed-major).
GRIDS["ircb_dm128"] = [dict(data="ircb_delayed_memory", seed=s, label=lab + "_d128", extra=IC + ex + ["--d", "128"])
                       for s in range(5)
                       for lab, ex in [("closed_sh0", ["--u_shared", "0"]), ("closedsc_sh2", ["--u_shared", "2", "--s_enc", "closed"])]]


# random-network ensemble (2026-12-24, ens.py): the frozen toy procedure on 20 new nets, 5 restarts x 2 arms,
# seed-major so a partial run has balanced restarts.
from ens import NETS as ENS_NETS
CLT = INF + ["--u_enc", "closed", "--msg_lag", "2"]
ARMS_T = [("closed_lag2_sh0", ["--u_shared", "0"]), ("closedsc_lag2_sh2", ["--u_shared", "2", "--s_enc", "closed"])]
GRIDS["ens"] = [dict(data=d, seed=s, label=lab, extra=CLT + ex) for s in range(5) for d in ENS_NETS for lab, ex in ARMS_T]
# capacity test on the two weak spots: wider dynamics MLP (hidden 32 -> 128). Delayed memory: frozen IRCB procedure
# (5 restarts, both arms); relay: same-step messages, 3 restarts, both arms.
GRIDS["fix"] = ([dict(data="ircb_delayed_memory", seed=s, label=lab + "_h128", extra=IC + ex + ["--hidden", "128"])
                 for s in range(5)
                 for lab, ex in [("closed_sh0", ["--u_shared", "0"]), ("closedsc_sh2", ["--u_shared", "2", "--s_enc", "closed"])]]
                + [dict(data="relay_n05", seed=s, label=lab + "_h128",
                        extra=INF + ["--u_enc", "closed", "--msg_lag", "0", "--hidden", "128"] + ex)
                   for s in range(3)
                   for lab, ex in [("closed_lag0_sh0", ["--u_shared", "0"]), ("closedsc_lag0_sh2", ["--u_shared", "2", "--s_enc", "closed"])]])

# frozen rule v2 (FROZEN_RULE.md): same ensemble, dynamics MLP hidden 128.
GRIDS["ens128"] = [dict(data=d, seed=s, label=lab + "_h128", extra=CLT + ex + ["--hidden", "128"])
                   for s in range(5) for d in ENS_NETS for lab, ex in ARMS_T]

# Chen 2024 exploration (2026-12-25): frozen-rule model (FROZEN_RULE.md, lag 2, hidden 128), control trials only,
# 1 restart per arm on 4 sessions with ALM + thalamus + striatum and many photoinhibition trials.
CHEN_EXPLORE = ["chen_440956_20190210", "chen_442571_20190303", "chen_484673_20210428", "chen_484673_20210508"]
GRIDS["chen_explore"] = [dict(data=d, seed=0, label=lab + "_h128", extra=CLT + ex + ["--hidden", "128"])
                         for d in CHEN_EXPLORE for lab, ex in ARMS_T]

# Chen exploration 2: known task inputs (sample x instruction, delay) + inferred inputs, message lag 1 vs 2 bins
# (25 ms bins; ALM -> thalamus/striatum latency < 25 ms), messages-only arm. Exploratory, not the frozen rule.
CLT_TI = [x for x in CLT if x != "--no_task_inp"]
GRIDS["chen_explore2"] = [dict(data=d + "_ti", seed=0, label=f"ti_lag{lg}_sh0_h128",
                               extra=[x if x != "2" or CLT_TI[i - 1] != "--msg_lag" else str(lg) for i, x in enumerate(CLT_TI)]
                               + ["--u_shared", "0", "--hidden", "128"])
                          for d in CHEN_EXPLORE for lg in (1, 2)]

# Chen diagnostic 3: message-favouring prices (raise beta_u), task inputs, lag 1. Diagnostic only: on the toy nets
# beta_u 10 creates false communication, so this cannot be a selection rule; it asks whether the dip is reachable.
GRIDS["chen_explore3"] = [dict(data=d + "_ti", seed=0, label=f"ti_lag1_bu{bu}_sh0_h128",
                               extra=GRIDS["chen_explore2"][0]["extra"] + ["--beta_u", str(bu)])
                          for d in CHEN_EXPLORE for bu in (3, 10)]

# Track A (2026-12-25, Hyak): IRCB under FROZEN_RULE v2 (hidden 128) on all 5 gaussian tasks.
#   ircb_v2       10 restarts per arm (rule v2 uses s0-4; s0-9 gives the 10-restart variant), default epoch budget
#   ircb_v2_long  5 restarts per arm, MR-LFADS's 350-epoch budget without early stopping (one change: training length)
IRCB_ALL = ["ircb_delayed_memory", "ircb_cts_dm_1", "ircb_cts_ctxt_dm_1", "ircb_cts_dly_go", "ircb_cts_dms"]
ARMS_I = [("closed_sh0_h128", ["--u_shared", "0"]), ("closedsc_sh2_h128", ["--u_shared", "2", "--s_enc", "closed"])]
GRIDS["ircb_v2"] = [dict(data=d, seed=s, label=lab, extra=IC + ex + ["--hidden", "128"])
                    for s in range(10) for d in IRCB_ALL for lab, ex in ARMS_I]
GRIDS["ircb_v2_long"] = [dict(data=d, seed=s, label=lab + "_long", extra=IC + ex + ["--hidden", "128", "--epochs", "350", "--patience", "350"])
                         for s in range(5) for d in IRCB_ALL for lab, ex in ARMS_I]


def run_name(tag, j):
    if "label" in j:
        return f"{tag}_{j['data']}_{j['label']}_s{j['seed']}"
    return f"{tag}_{j['data']}_{j['mode']}{'_nocomm' if j['no_comm'] else ''}_s{j['seed']}"


def argv(tag, j):
    if "label" in j:
        return ["--name", run_name(tag, j), "--data", j["data"], "--seed", str(j["seed"])] + j["extra"]
    a = ["--tag", tag, "--data", j["data"], "--mode", j["mode"], "--seed", str(j["seed"])]
    return a + (["--no-comm"] if j["no_comm"] else []) + j.get("extra", [])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grid")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i (one Slurm array task each)")
    a = ap.parse_args()
    si, sn = map(int, a.shard.split("/"))
    jobs = [j for j in GRIDS[a.grid][si::sn] if not os.path.exists(os.path.join(RUNS, run_name(a.grid, j), "metrics.json"))]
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

# wave 11 (loop iteration 3b): fixed beta_s is a switch (1.0: comm lost; 1.5: common false) -> lexicographic Occam:
# raise beta_s only while the true ELBO stays within delta nats/trial of its best (train.py --s_geco delta)
W11 = [dict(data=d, seed=s, label=f"closedgeco{dl}_lag2_sh2",
            extra=INF + ["--u_enc", "closed", "--msg_lag", "2", "--u_shared", "2", "--s_enc", "closed", "--s_geco", dl])
       for d in ["mrnn_common", "mrnn_nocomm", "mrnn_chain", "mrnn_comm"] for s in [0, 1] for dl in ["2", "5"]]
GRIDS["ablate"] = GRIDS["ablate"] + W11
# wave 12 (loop): HELD-OUT validation of the Occam procedure (designed on mrnn_common/nocomm/chain/comm): new weights
# (seed 7), fast / slow common drive, weaker communication, and the IRCB relay (same-step messages)
HELD = ["mrnn_chain_w7", "mrnn_comm_w7", "mrnn_common_w7", "mrnn_nocomm_w7", "mrnn_common_fast", "mrnn_common_slow", "mrnn_comm_weak"]
W12 = []
for s in [0, 1, 2]:
    for d in HELD:
        CL = INF + ["--u_enc", "closed", "--msg_lag", "2"]
        W12.append(dict(data=d, seed=s, label="closed_lag2_sh0", extra=CL + ["--u_shared", "0"]))
        W12.append(dict(data=d, seed=s, label="closedsc_lag2_sh2", extra=CL + ["--u_shared", "2", "--s_enc", "closed"]))
    W12.append(dict(data="relay_n05", seed=s, label="closedsc_lag0_sh2",
                    extra=INF + ["--u_enc", "closed", "--msg_lag", "0", "--u_shared", "2", "--s_enc", "closed"]))
GRIDS["ablate"] = GRIDS["ablate"] + W12
W12.append(dict(data="relay_n05", seed=2, label="closed_lag0_sh0", extra=INF + ["--u_enc", "closed", "--msg_lag", "0", "--u_shared", "0"]))
GRIDS["ablate"] = GRIDS["ablate"] + W12[-1:]
