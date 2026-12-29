# Feedback on Atelier W — how the experiments could improve, what the model is doing that could be corrected

*Second reviewer · 2026-12-29 · based on the code, reports, logs, README and docs through Experiment 9*

The three rules already noted are the right top-level discipline — track the do-nothing/naive baseline before getting excited, treat 3-seed “better in every seed” as a hunch rather than a fact, and do not mistake a toy-world existence proof for evidence for the broad thesis. Below is the concrete version of those rules for this codebase, plus what the model itself is doing that should be corrected.

---

## 1. How the experiments could improve

### 1.1 Decide the primary metric before running — and stop letting the threshold decide the story
- Success is defined as final distance `< 0.12`. That threshold is coarse enough to contradict the continuous metric: in Experiment 6 the joint oracle has better final distance than frozen on A yet *lower* success (0.60 vs 0.68); in Experiment 7 online-anchored has better final distance on A than frozen yet lower thresholded success (0.74 vs 0.81).
- **Fix:** make **mean final distance** the primary endpoint (continuous, more power, no arbitrary cliff), keep success @ 0.12 as secondary, and pre-register that choice. Report paired deltas and confidence intervals, not just means ± std across 3 seeds.

### 1.2 Treat 3 seeds + 30 episodes as exploratory
- Per-seed control success currently swings ±0.10–0.20. Several “wins” are carried by one seed (e.g. anchored vs frozen on A at H = 8: +0.20 / +0.03 / 0.00), and Experiments 8–9 differences between key rules are well inside seed noise (0.836–0.849 overall vs frozen 0.802 and label oracle 0.855).
- **Fix:** promote any claim you intend to keep to 5–10 seeds and more episodes per cell; compute paired per-seed deltas and bootstrap CIs; state a smallest effect size worth claiming. Explicitly label seed-0, 12-episode probes as exploratory and never build a headline on them.
- **Episode reuse is distorting conclusions.** Experiment 8’s fresh-episode probe showed that the A-regime deficit of Experiments 7/8 was episode-sample-specific (anchored-C actually beat `P_A` on fresh A episodes, 0.854 vs 0.771). Fix the splits (train / validation / test episode pools per seed fixed in advance) and stop reusing the same 30–36 episodes across arms for confirmatory comparisons.

### 1.3 Pre-register objectives and hyperparameters; keep the audit trail
- Experiment 6 caught that terminal-only cost caps even `true_sim` at 0.74 (H = 8) and 0.21–0.43 (H = 12); switching to running stage cost restored 1.00. Reporting both is good practice, but the running-cost objective was chosen after seeing the probe. Next time, pre-register the running-cost objective (and the γ, λ, β, α search grids) before touching test episodes.
- Experiment 9’s probe (seed 0, 12 fresh episodes) even favours the *single* write over the ensemble on both regimes; the ensemble’s main-run gains are seed-dependent (+0.20 / −0.03 / +0.07 on A). Do not firm up ensemble claims until that probe contradiction is resolved with more episodes.

### 1.4 Clean up the baseline set and the oracle definitions
- **Always include** `frozen_A` (do nothing), one-pass SGD, 12-epoch SGD, joint SGD, label-key oracle, `true_sim`, random, and — missing today — a **gradient-trained small adapter matched to the write in parameters and data budget**. Without it the claim “zero epochs beats SGD” only compares against full-model fine-tuning.
- **“Oracle” is defined inconsistently.** `oracle_anchored` uses the true regime label to pick the *label-matched* hypothesis (`A → P_A`, `B → B-write`, `C → C-write`). But anchored B/C writes are fit on B+A residuals and often control A better than `P_A` does. Hence Experiment 5/7/8 results where “online” appears to beat the oracle or where the oracle has worse final distance on A. Define an explicit **hindsight oracle** (per episode/regime, the best hypothesis in hindsight) next to the label oracle, and only claim “hypotheses are the ceiling” or “key is the bottleneck” against that.
- **Key accuracy against regime labels is not meaningful for anchored writes** (the README says this in Exp 5, then the Exp 8 table still reports it as a headline stat). Either report it only for `own` writes or replace it with a control-relevant metric (success/final distance of the selected hypothesis).

### 1.5 Report *both* sides of memory and compute
- Every table labels the read state (`M` = 271 KB for tanh2048). The write-time sufficient statistic `A = ΦᵀΦ` is `D² × 4 B`: ~18 MB float32 for tanh2048, ~21 MB for quadratic 2278; the 3-write ensemble triples that. Anchoring also requires retaining the A-regime pairs/statistics.
- If the project’s north star is a sub-1 MB memory budget, the current “one-pass closed-form” write only meets it on the read side. Report **read bytes, write-state bytes, feature extraction cost, and wall-clock** vs SGD in the same table, and say whether the write is recompiled from the Record or kept cumulative.

### 1.6 Code hygiene before the next scale-up
- No tests anywhere; `written_dynamics.py` is the shared de-facto library imported by `written_control.py`, `written_coherence.py`, `written_longhorizon.py`, `written_ensemble.py`, etc.; seed recipes and `DYN_A/B/C` are duplicated across scripts. A refactor can silently change earlier results and nothing catches it.
- **Fix:** a tiny `atelier_w/` package (`puckworld.py`, `models.py`, `writes.py`, `cem.py`, `keys.py`) plus fast deterministic smoke tests asserting golden numbers (frozen one-step, anchored one-step, ensemble member 0 ≡ Exp 6 single write, γ selection reproducibility). Add one `reproduce.py` manifest that regenerates reports and diffs against committed summaries. Pin the environment (no more `PYTHONPATH=../atelier/src ../atelier/.venv/bin/python` for some scripts and bare torch for others).
- Housekeeping: 49 tracked result artifacts / ~7 MB with duplicated preview PNGs (`results/preview_hero.png` and `docs/assets/screenshot.png` are byte-identical, 692 KB); `*_partial.json` is correctly ignored; README “Status” duplicates every experiment section and will drift.

---

## 2. What the model is doing that should be corrected

### 2.1 The key is selected by one-step prediction error, but evaluated on control
- Experiment 7 shows the failure directly: on regime A the surprise key picks the anchored C write 80% of the time because it has lower one-step error than `P_A`, but control drops 0.81 → 0.74. On C the anchored B and C writes are nearly tied (54% / 46%).
- **Correction:** selection should optimize the quantity you care about — expected running control cost under the selected hypothesis (or a learned value/advantage), not one-step MSE. Use the surprise signal only as a trigger, keep `P_A` as a conservative default, add hysteresis/dwell-time, or use proper change-point detection (CUSUM/BOCPD) with calibrated per-regime residuals. The Experiment 8 guard leak (A-val EWMA is heavy-tailed; C sits above the enter threshold 93–94% of the time; 79–85% of steps end in write mode) is a calibration bug, not a fundamental limit of guards.

### 2.2 “Anchored write” is a joint B+A fit and breaks the clean one-pass story
- Anchored writes are ridge fits on B *and* A residuals. That is why they protect/improve A (A one-step 0.0228 vs 0.0274; CEM A 0.76 vs 0.68), and why the “online key beats oracle” and “label accuracy 50%” oddities happen. It is a good engineering trick, but it is **not** a write of only the new regime — it relies on retained A statistics/data and re-fitting over both.
- **Correction:** report `own` (new-regime-only) and `anchored` (B+A) as separate mechanisms with their memory/data costs; never use the label-matched `P_A` oracle as the upper bound for anchored arms; define a hindsight-best oracle. Rename the stats so “key accuracy” means the same thing in every table.

### 2.3 The write is fit for one-step residual MSE, while the failure modes are rollout/control
- Quadratic features minimize one-step error (B 0.0442) and explode in closed loop (H8 7.7e26, NaN). Tanh features need a validation-rollout shrinkage γ (0.5–0.75) and still degrade beyond H ≈ 8 without anchoring. The fit objective never sees multi-step compounding or cost.
- **Correction:** make the objective match the claim: multi-step rollout targets, a contraction/spectral-norm constraint or trust region on the feedback gain, rollout-consistency penalty, or alternating DAgger-style refits (the probe tried this; it did not win yet, so report it as a negative). Treat γ as a per-regime safety gain chosen on validation rollouts, and say explicitly that γ selection consumes validation rollouts (it is not “zero data, zero tuning”).
- Write-time memory: if the basis needs D = 2048–2278, the D×D normal equations are far above 1 MB. Consider low-rank/random-feature approximations of A, streaming QR, or keep only the Record and recompile in batches — and report it.

### 2.4 Experiment 9’s ensemble is not diverse and its uncertainty is uncalibrated
- The three members differ only in the random tanh feature draw (seeds 777/778/779), share the same data, λ = 3, and fitting procedure. Their disagreement (std 0.048–0.072) is therefore not a meaningful uncertainty estimate; β = 1 helps B only marginally (0.878 vs 0.844) and is worse on A (0.644 vs 0.711), β ≥ 2 hurts.
- **Correction:** build heterogeneous members (different bases: own/anchored/trained predictor; bootstrapped data; different contexts/initial encoders), calibrate the ensemble variance (temperature/proper scoring), and use it as a planner penalty only after calibration. Try quantile/risk-averse CEM (min over members), not just mean + β·std. If diversity is not achievable cheaply, state that ensembles of identical-basis ridge fits are not an uncertainty solution.

### 2.5 Planner exploitation is the actual H = 12 ceiling — diagnose it directly
- The strongest pattern across Experiments 6–9: the joint oracle has ~2× better 12-step rollout MSE than the write (B 0.611 vs 1.235/1.147) yet the same or worse control success (0.84 vs 0.84–0.88); the ensemble beats the oracle in control; `true_sim` = 1.00 while every learned model plateaus at 0.84 on B and 0.57–0.71 on A.
- **Correction:** measure the **optimism gap** — planned/predicted running cost vs realized true cost for the chosen action sequence, per horizon/step; log where along the horizon the plan fails; compare selected action sequences under true simulator; run CEM on the true simulator with model noise; test with a deliberately wrong model to quantify how much CEM exploits errors. Then fix the planner (shorter commitment/effective horizon, trust region, action smoothness, robust CEM across models, value-based controller) rather than adding write variants. Until that gap is measured, “planner exploitation” is a plausible hypothesis, not a demonstrated mechanism.

### 2.6 Scope of the world/model
- The world is one affine puck with a frozen encoder (`E` R² for velocity ≈ 0 single-frame; only position linearly readable). The write essentially re-fits low-dimensional linear dynamics in a bounded feature basis. That is fine as a mechanism test, but:
  - add nonlinear/multi-object/partially observed dynamics and test the same write; expect and report failure modes;
  - add a visual/appearance shift where the encoder itself is wrong — the latent write cannot fix that; test encoder adaptation (good views, fine-tuning, transport) and measure the boundary;
  - scale latent dimension, feature budget, horizon, episode count, and compare against a learned fast adapter with matched parameters/compute;
  - for sequential regimes, test more cycles / revisit and forgetting of the *first* A after many switches, not only the 3-cycle stream.

---

## 3. Scale-up directive — take the model out of the toy regime

**Request: stop iterating on the 32×32 single grey puck. Scale the world, the model, and the evaluation up to a pixel-space vision world model, and re-run the core Written Hand story there.** The current toy is 32×32 greyscale, one affine object, latent `d = 32`, a ~30k-parameter encoder/predictor, 240 episodes, 3 seeds. The next experiment (Experiment 10) should be the scaled counterpart of Experiments 2–6, not another key-rule variant on the puck.

### Minimum scale target (all of it, not one axis)

- **Observation:** 64×64 RGB (not grayscale, not 32×32). Render two distinct 3D-shaded/antialiased bodies on a varied procedural RGB background; vary background/palette across episodes. Save a preview strip of sample frames + rollouts under `results/`.
- **Dynamics:** at least two interacting bodies (an action-driven agent disc + a passive second body), non-affine dynamics: speed-dependent drag (`v ← damp·v/(1 + c‖v‖) + gain·a`), wall impacts with restitution, and disc–disc elastic collisions. Episode length 24–32 steps; continuous 2D actions on the agent only. `A` and `B` shift the law (damping, gain, restitution, collision response) with **identical appearance**; keep `C` for a later sequential check if cheap.
- **Data:** at least **1,000 training episodes** for the Academy, ≥150 validation, ≥150 test per regime (this is the main scale jump from 240/60/80); keep train/val/test pools fixed in advance and use fresh episodes for probes.
- **Model:** bigger pixel encoder — e.g. four stride-2 convs (3→32→64→128→128) + linear to **`d = 256`** latent (≈0.84M params), plus a wider predictor (`2d + 2` → 512 → 512 → `d`, ≈0.66M params): **≈1.5M params total**, vs ~30k today. Keep the LeWM-style objective: next-embedding MSE + SIGReg. Report channel counts, params, latent dim, effective rank, and a linear state-probe R² for both bodies' positions on A and B (test whether the encoder actually encodes both objects; if it ignores the passive body, say so and fix the world/objective before proceeding).
- **Freeze and cache:** after Academy, freeze `E` and cache latents for all A/B train/val/test transitions so predictor/write/ensemble arms stay cheap. This is how the scale-up stays runnable on the M5 Pro (MPS); benchmark the Academy first and keep total runtime for 3 seeds within ~30–40 min (encode cache, batch 192–256; the conv encoder step was ~30 ms/batch-192 in a quick local benchmark).

### Arms to run at the new scale

- `frozen_A` (do-nothing), `own` keyed tanh write (B-only residuals), `anchored` tanh write (B+A residuals, applied everywhere), each with validation-rollout shrinkage γ ∈ {0.25, 0.5, 0.75, 1}; **1-pass SGD** and **12-epoch SGD**; `joint_unkeyed` and `joint_oracle` (60 epochs, cached latents); `true_sim`; `random`.
- Written features: standardized `u = [z_{t−1}, z_t, a_t]` (2d+2 = 514 dims) → bounded tanh2048 features + bias; ridge with λ selected on validation; report **read state `M`** (≈2563×256 ≈ 2.6 MB) **and write-state `A`** (≈2563² × 4 ≈ 26 MB float32) and feature cost. Also run the shrinkage selection on held-out rollout validation exactly as in Exp 4.
- Metrics: one-step latent MSE, open-loop rollout MSE at h = 1, 2, 4, 8, 12, 16 on A and B, and **CEM goal-reaching** (agent to target position; running stage cost, H = 8 primary, H = 12 if budget allows) with a linear probe `z → (x_agent, y_agent)` trained on Academy frames. Use the Exp 6 CEM settings (adaptive sample count if needed) and fresh episodes.
- **Pre-register** primary endpoint (mean final distance) and secondary (success < 0.12) before running test; use paired per-seed deltas; 3 seeds minimum for the scale-up, extend to 5 if runtime allows. Include label oracle **and** hindsight-best oracle; report `own` vs `anchored` separately.

### Boundary test that must be included (the honest one)

- Add a **visual-shift diagnostic** on the same two-body world: dynamics stay A, appearance changes (new background palette/texture and body colours, maybe mild lighting change). Evaluate `frozen_A`, anchored write, `true_sim` probe-oracle, and an encoder-adapted arm (fine-tune E+P on a small visual-shift stream). Expectation: the latent write cannot fix an encoder shift; if it cannot, report it as the boundary of the mechanism rather than hiding it.

### Acceptance / what the scale-up must report either way

- **Success for the mechanism:** at 64×64 RGB / d = 256 / two-body nonlinear dynamics, the anchored/shrunk write still beats `frozen_A` and 1-pass SGD on shifted-law rollout and H = 8 control, with paired evidence across seeds, while `true_sim` stays 1.00. If it does, the “toy world” objection is materially weakened.
- **Valuable negative:** if the write advantage collapses at scale (or only survives for trajectories on-manifold), report that plainly — the scale-up is designed to find the boundary. Do not tune features/λ/γ on test to rescue it.
- **Deliverables:** `experiments/written_scale.py` (+ probe/figure scripts), `results/written_scale_report.json`, `_summary.csv`, `run_scale_3seeds.log`, `fig_written_scale.png`, sample-frame preview, README Experiment 10 section with methods/caveats/paired numbers, docs/index.html new numbered section + status/figure, and a short “scaled vs toy” comparison table (params, pixels, bodies, nonlinearity, episodes, seeds, M/write-state bytes, rollout H=8/12, control H=8/12). Cite the 3-seed → 5-seed plan if 3 seeds is all the compute allows.

### Engineering note

Before or during the scale-up, factor the shared puck-world pieces into a small package and add golden smoke tests (see §1.6). The vision world model will make debugging 5–10× harder; do not add a 1.5M-param encoder on top of four cross-imported research scripts with no tests.

---

## 4. What I would trust as the next clean results

1. **Consolidate first**: small shared package + deterministic golden tests + one `reproduce.py`; freeze the Experiment 9 numbers.
2. **One pre-registered control experiment** on the existing puck world: 5–10 seeds, 60+ fresh episodes per cell, primary endpoint = mean final distance (success secondary), H = 8 and H = 12 at the same CEM budget, including frozen, 1-pass SGD, 12-epoch SGD, matched-parameter adapter, label oracle, hindsight oracle, true_sim, and an honesty check of predicted vs realized cost.
3. **Attack the planner gap** with a diverse/calibrated ensemble or risk-averse CEM; report the optimism gap before and after. Keep the negative result if it stays negative.
4. **Then scale the world** (nonlinear dynamics / visual shift) with a pre-registered expectation of where closed-form writes should fail.

The overall direction is good: the negative results are already sharper than the positives, and Experiments 4/6 corrected real methodological bugs. The main risk now is not lack of ideas — it is building more variants on top of noise and an undefined oracle before consolidating the metrics, the shared code, and the planner-side diagnosis.
