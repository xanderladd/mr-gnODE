# Frozen selection rule (v2, frozen 2026-12-25)

Fixed before any run that uses it: the 128-hidden ensemble rerun, the IRCB re-score and all real data (Chen 2024).
Nothing below is chosen per dataset. Any later change gets a new version and is reported as post hoc.

## Model
- MR-gnODE, inputs inferred, closed-loop input encoder (`--u_enc closed`), dynamics MLP `--hidden 128`.
- Message delay: from the data's bin size and known conduction delay where the benchmark states it
  (IRCB meta `--msg_delay`); otherwise lag 2 bins (toy RNNs and real data).
- Everything else at the defaults used for the 20-net ensemble (`sweep.py` CLT / IC arg lists).

## Two arms, 5 restarts each (seeds 0-4)
- **messages**: `--u_shared 0`
- **messages + shared input**: `--u_shared 2 --s_enc closed`

## Step 1: which arm (unchanged from v1)
Welch z on the per-restart mean test -ELBO (per trial, held-out trials) of the two arms.
Keep the shared input only if it is better with z > 1.5. Otherwise keep messages only.

## Step 2: which restart (new in v2)
Within the kept arm, report the restart with the lowest test -ELBO. Every number reported for that dataset
(reliance, IRCB scores, silencing predictions) comes from that one restart. Report the range over the arm's
5 restarts alongside it.

v1 reported the mean over restarts. v2 was motivated by delayed memory at hidden 128 (the 2 restarts that recover
A2->A0 are the 2 with the lowest test -ELBO), so v2 is checked on the ensemble and the other IRCB tasks, where it
could fail.

## Never
- Never train on silencing / photoinhibition trials. They are evaluation only.
- Never use ground truth, silencing data or IRCB scores to pick an arm, a restart or a hyperparameter.
