# Pre-registration — Pre-10A: pre-registered control audit + optimism-gap diagnosis

*Written 2026-12-29, **before any run on the test pool**. Frozen once committed; any change is a
new commit with a stated reason and date. This audit replaces earlier loosely-powered control
comparisons (Experiments 3, 6) for confirmatory claims.*

## Question

On the 32×32 puck world, after the Academy on dynamics A and a true dynamics shift to B
(damping 0.65, gain 0.45, dt 0.12):

1. How do the closed-form writes (`own`: B-only residuals; `anchored`: B + A residuals) compare
   with do-nothing (`frozen_A`), SGD baselines (1-pass, 12-epoch, joint unkeyed, joint oracle),
   a matched-parameter gradient adapter, and the true simulator at H = 8 and H = 12?
2. Is the long-horizon control gap **planner exploitation**? Measured directly as the
   **optimism gap**: realised true cost of the chosen plan minus the model's predicted cost.

## Hypotheses (directional, exploratory)

- **H1 (mechanism at H = 8):** the `anchored` (and/or shrunk `own`) closed-form write beats
  `frozen_A` and the 1-pass SGD baseline on **mean final distance** on regime B.
- **H2 (write vs SGD):** closed-form writes are competitive with 12-epoch SGD and the
  matched-parameter gradient adapter; they may trail them on the shifted regime.
- **H3 (horizon):** all learned models are worse at H = 12 than at H = 8 while `true_sim`
  stays at ≈ 1.00.
- **H4 (optimism):** learned models have a positive optimism gap (`C_real_plan − C_pred > 0`),
  larger at H = 12 than at H = 8, and larger on failed episodes than successful ones.

Every hypothesis is reported whether confirmed or rejected; no result is suppressed.

## Endpoints and inference (fixed)

- **Primary endpoint:** **mean final true distance to goal** (continuous, lower is better),
  averaged over episodes within each (seed, regime, arm, H) cell, then across seeds.
- **Secondary endpoints:** success = final true distance < 0.12; optimism gap
  (`C_real_plan − C_pred`) and closed-loop gap (`C_real_actual − C_pred`); predicted / realised
  cost profiles by horizon step and by decision step.
- **Seeds:** 0, 1, 2, 3, 4 (5 seeds). Extension rule fixed in advance: if a primary comparison's
  95% CI includes 0 **and** its point estimate reaches the smallest effect size below, add
  seeds 5–9 (same code, same pools) and report both 5-seed and 10-seed tables. Otherwise stop.
- **Test episodes:** **64 fresh episodes per (seed, regime)** = control-pool indices
  **1000–1063** (`atelier_w.pools.CONTROL_POOLS["test"]`), same episodes across arms within a
  seed (paired). 320 episodes per arm/regime across 5 seeds. Control noise seed = `7000 + index`.
- **Validation episodes:** control-pool indices **300–363** (64 fresh) for any selection (model
  λ, γ, adapter lr). The simulator validation pools (A/B val, seeds `seed*1000 + 2/5`) are used
  for one-step λ selection and B-validation simulator rollouts for γ selection, exactly as in
  Experiment 4–5. Test episodes are never used for selection or inspection before this file is
  committed.
- **Inference:** paired per-seed deltas (same seed/episodes) with 95% percentile bootstrap CIs
  over seeds (n = 5, 10,000 resamples) **and** paired episode-level bootstrap CIs over the 320
  paired episodes (resampling within seed, 10,000 resamples) reported as the higher-power
  secondary interval. Mean ± std over seeds is shown in tables.
- **Smallest effect size worth claiming:** |Δ mean final distance| ≥ **0.010** with a 95% CI
  excluding 0; |Δ success| ≥ **0.05** with a 95% CI excluding 0. Smaller or CI-spanning-zero
  differences are reported as "no claim / inconclusive".
- **No peeking / no re-runs:** test is run once after this commit. Bug fixes require a new
  commit message before rerunning; test data are never used for model selection.

## World, planner, and models (fixed)

- **World:** `atelier_w.puckworld` (32×32 greyscale puck, 4-d state, 2-d actions in [-1, 1]).
  Dynamics A = (0.90, 0.18, 0.12); B = (0.65, 0.45, 0.12). Regime C is not run here.
- **Academy:** `train_academy(seed, A_train)` (40 epochs, SIGReg) → frozen `E`, `P_A`.
  Training pools: `sim_transitions(seed, "A"/"B", "train")` (240 episodes each).
- **Planner:** running stage cost = Σ_{j=1..H} ‖probe(ẑ_j) − goal‖²; CEM with **S = 128,
  10 iterations, top-16**; 14 control steps per episode (re-plan every step); linear probe
  `W = atelier_w.cem.make_probe(E, A_train)` (ridge 1e-2). **H = 8 and H = 12 at the same
  budget.** Device: **CPU** (benchmarked ~2× faster than MPS for this small-batch loop;
  deterministic rounding; torch threads = 3 per seed process, seeds run in parallel).
- **Arms (all on the same frozen encoder E, per seed):**
  1. `frozen_A` — `P_A` unchanged.
  2. `own` — tanh2048 residual write fitted on **B train** residuals only, λ ∈ {0.3, 1, 3, 10,
     30, 100, 1000} by train→validation one-step residual MSE on B val; feature draw seed 777;
     γ ∈ {0.25, 0.5, 0.75, 1} by B-validation simulator rollout MSE (mean over h = 4, 8, 12);
     applied on regime **B only** (on A the path is `P_A`). This is also the label-keyed
     write-family hypothesis for B.
  3. `anchored` — same features, ridge on **B + A train** residuals, λ on mean of B-val and
     A-val residual MSE; same γ selection on B-validation rollouts; applied on **both** A and B.
  4. `naive_B_1pass` — `P_A` fine-tuned by Adam (lr 1e-3, batch 256) for **one pass** over B
     train (same recipe as Exp 3 `P_1pass`).
  5. `naive_B_12ep` — same, 12 epochs (Exp 3 `P_naive`).
  6. `joint_unkeyed` — fresh predictor trained 60 epochs (Adam 2e-3, batch 256, seed+7) on
     A+B train without a key (Exp 2–3).
  7. `joint_oracle` — fresh predictor trained 60 epochs with 2-d regime one-hot (seed+11;
     the **label-key oracle**).
  8. `adapter_B` — **matched-parameter gradient adapter**: the same tanh2048 feature map
     (2108 features + bias = 2115×32 = 67,680 parameters) and the same **B train** rows as
     `own`, but the linear residual head is initialised at zero and trained by **Adam**
     (batch 256, 12 epochs, lr ∈ {1e-3, 3e-3} chosen on B-val one-step residual MSE) instead
     of ridge; same γ grid on B-validation rollouts; applied on B only.
  9. `adapter_BA` — same adapter trained on the same **B+A train** rows as `anchored`
     (lr chosen on mean B-val/A-val residual MSE); applied on both regimes.
  10. `true_sim` — CEM on the true simulator (ceiling).
  11. `random` — uniform random actions in [-1, 1].
- **λ / γ / lr are selected on validation only** and logged per seed.
- **Oracle definitions (derived, descriptive):**
  - *label-key oracle* = `joint_oracle` (predictor with regime one-hot); for the write family
    the label-keyed hypothesis is `own` on B (with `P_A` on A).
  - *write-family hypotheses* = `{frozen_A, own, anchored}`. Derived oracles over this set:
    - `val_best`: per regime, the hypothesis with the lowest mean final distance on the
      **validation** pool (selected without test, then evaluated on test);
    - `hindsight_regime`: per regime, the hypothesis with the lowest mean final distance on the
      **test** episodes (post-hoc descriptive upper bound);
    - `hindsight_episode`: per-episode minimum final distance over the three hypotheses
      (post-hoc descriptive upper bound).
  - Claims that "hypotheses are the ceiling" or "the key is the bottleneck" are only made
    against these explicit oracles. Label-key accuracy against regime labels is **not**
    reported for anchored writes.

## Optimism-gap diagnostic (same runs; no extra test planner calls)

At every control step t of every arm × regime × H (except `random`):
- `C_pred`: running cost Σ_{j=1..H} ‖probe(ẑ_j) − goal‖² of the **chosen CEM plan** (elite mean
  action sequence of length H) rolled out under the arm's model from the current context.
- `C_real_plan`: true-simulator running cost of executing the same H-step action sequence
  open-loop from the current true state.
- `C_real_actual`: true cost of the actual next-H steps of the closed-loop trajectory (only
  for steps with H more steps remaining in the 14-step episode).
- `optimism gap` = `C_real_plan − C_pred`; `closed-loop gap` = `C_real_actual − C_pred`;
  `optimistic fraction` = fraction of steps with `C_real_plan > C_pred`.
- Also stored: predicted and realised per-horizon-step squared distances to goal (length H),
  averaged over steps/episodes; gap by decision step t = 0..13; per-episode mean gaps.
- **Noise probe** (validation pool only, not test): CEM on the true simulator with i.i.d.
  Gaussian position noise σ ∈ {0, 0.02, 0.05, 0.1, 0.2} added to the planner's predicted
  positions at each horizon step (validation episodes 300–311, seed 0, H = 8 and H = 12), to
  show how model-error magnitude translates into optimism and failure.

## Reporting

- Primary table: mean final distance (primary) and success @ 0.12 (secondary) for every arm ×
  regime × H, mean ± std over seeds; paired deltas vs `frozen_A`, `naive_B_1pass`, `anchored`
  and `true_sim` with bootstrap CIs.
- Per-seed table; memory/compute ledger (read `M` bytes, write-state `A = ΦᵀΦ` bytes, feature
  cost, wall-clock per arm, closed-form vs Adam vs SGD); optimism-gap table (mean gap,
  gap at H = 12 vs H = 8, gap on failed vs successful episodes, correlation).
- All deliverables committed: `experiments/written_control_audit.py`, per-seed JSON, merged
  `results/control_audit_report.json`, `results/control_audit_summary.csv`, log, figure,
  README + docs/index.html section.

## Interpretation rules fixed in advance

- **Mechanism survives at scale = at least:** `anchored` beats `frozen_A` and `naive_B_1pass`
  on primary mean final distance on B at H = 8 with 95% CI excluding 0 and effect ≥ 0.010;
  `true_sim` stays ≈ 1.00; results hold at H = 12 or the horizon limitation is stated.
- **Negative is valuable:** if the writes do not beat the baselines on mean final distance, or
  lose to SGD/matched adapters, that is reported as the answer.
- All arms are reported, not only the flattering ones.
