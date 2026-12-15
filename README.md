# is-libfree-p2f-ishmm-audit

Public audit copy of direction **P2-F** (paper 2, bacterial IS library-free annotation): a Vipsania-style IS structure
model (blind-spot dilated-conv encoder + 21-state IS-topology HMM) trained without / with weak supervision, asking how
much evidence and supervision is needed to recover IS element structure and bp-level boundaries.

Outcome: **negative** (Q1 STOP-mechanism confirmed at seed 2; Q2 U2 − maxB12 = −69.8 pp [−75.5, −60.2] at seed 1,
−68.7 pp at seed 2). This repository exists for the stage-audit (ChatGPT + Google AI Studio review).

- `P2-F/PREREG.md` — frozen protocol v1.0 (thresholds fixed before any formal result)
- `P2-F/DECISIONS.md`, `P2-F/LOG.md` — every decision and deviation (F-10, F-14 post-hoc diagnostics)
- `P2-F/RESULT_P2-F.md` — result write-up (Chinese)
- `P2-F/scripts/` — all code (f00 tracks … f11 Q3, chain scripts, diag/ post-hoc diagnostics)
- `P2-F/results/seed1`, `seed2` — evaluation tables; `results/diag` — F-14 diagnostics

Scope of this copy: copied from the private project repository (directions/P2-F only). Per-event and summary results of
the positive comparison line's own learned models (P2-A M1 family, P2-E) are removed here and kept private; the
rule-based / off-the-shelf baselines needed to recompute the head-to-head (maxB12, B0–B2, ISEScan(+TSD), digIS(+TSD))
are kept. Raw genomes, tracks and model weights are not included (they live on the compute server).
