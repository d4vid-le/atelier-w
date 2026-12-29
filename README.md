# Atelier W — The Written Hand

**A parallel branch of ATELIER — beginning where the Studio ends.**
*The record is the ground truth; the model is a reading of it; learning is a write; seeing is predicting and correcting; making is how we inspect.*

> **Mainline (the Studio):** [`atelier`](https://github.com/d4vid-le/atelier) · [3D page](https://d4vid-le.github.io/atelier/) · `../atelier/` locally — v1.x→v2.x: appearances, memory, record, demo.
> **Atelier W (this branch):** consequences, writes, action. No shared version numbers. The Studio footer now links here; this page links back.

<p align="center">
  <img src="docs/assets/screenshot.png" alt="Atelier W — The Written Hand: the 3D desk with Plate, Eye, Slow Hand S, Residual, Written Hand M, Record and Canvas" width="900">
  <br><sub><em><code>docs/index.html</code> — the Written Hand desk. Press ① Academy, ② Write a room (one pass), ③ Render, ④ Recompile from the record.</em></sub>
</p>

---

## Status

**Frozen Experiments 1–9 at tag `exp9-frozen`; Phase 0 consolidation and the Pre-10A pre-registered control audit are in (2026-12-29).** Details and tables for every experiment stay in the sections below; the second-reviewer feedback lives in [`docs/feedback/feedback.md`](docs/feedback/feedback.md); the Pre-10A pre-registration in [`experiments/prereg_control_audit.md`](experiments/prereg_control_audit.md).

| # | Experiment (frozen record) | Headline |
|---|---|---|
| 1 | Written Hand — Studio PACS 64×64 | Closed-form write exact & order-free, but loses to the do-nothing slow hand (0.0128 vs 0.0131); Studio scoreboard was missing that floor. |
| 2 | Written Dynamics — puck, one-step | Keyed quadratic write cuts B one-step MSE 0.1107 → 0.0442, A untouched; online surprise key 96% accurate. |
| 3 | Rollout + CEM control | Quadratic write explodes in rollouts (h8 NaN); bounded tanh write helps short horizon (B control 0.60 → 0.74), degrades past h8. |
| 4 | Rollout-coherent writes | Validation-rollout shrinkage γ + anchored write: B h8 1.873 → 0.958; anchored H = 4 control B 0.86. |
| 5 | Sequential prediction A→B→C | Online key + anchored writes: stream MSE 0.0296 vs frozen 0.0633; label accuracy misleading for anchored writes. |
| 6 | Longer-horizon control | Terminal-only cost caps true_sim (0.74 at H = 8); running stage cost restores 1.00. H = 8 anchored write best learned model (B 0.90 / A 0.76); H = 12 plateau (0.84 B / 0.57–0.63 A). |
| 7 | Control on the sequential stream | Online key: B 0.90 / C 0.87 vs frozen 0.81 / 0.80, A 0.74 vs 0.81; overall 0.836 vs 0.802 (label oracle 0.855). |
| 8 | Choosing a model for control | 1-step 0.836, 8-step 0.849, guard 0.840, bandit 0.840 vs frozen 0.802 / oracle 0.855; fresh leaderboard: hypotheses, not the key, are the ceiling. |
| 9 | Ensemble + pessimism at H = 12 | 3-write ensemble rollouts A 1.43 → 0.93 / B 1.24 → 1.15; control A 0.71 / B 0.88 (seed-dependent); H = 12 gap stays open. |
| Pre-10A | Pre-registered control audit (5 seeds × 64 fresh test episodes/regime; primary = mean final distance) | anchored write beats frozen_A on B by −0.041 (H = 8) / −0.029 (H = 12) mean distance (CIs exclude 0), beats 1-pass SGD, ties 12-epoch SGD within the 0.010 smallest effect, ties/beats the label oracle; true_sim 1.00; optimism gap 0.10–0.49 grows with H. |

**Method policy from Phase 0 onward** (second-reviewer feedback, 2026-12-29): primary endpoint = **mean final distance**; success @ 0.12 secondary; 5–10 seeds and 60+ fresh episodes per cell for any confirmatory claim; fixed episode pools (`atelier_w/pools.py`: validation 300–363, test 1000–1063); paired deltas + bootstrap CIs; label **and** hindsight oracles; read-state **and** write-state memory reported; all new code imports the tested `atelier_w` package; frozen Experiments 1–9 are verified by `reproduce.py` (unchanged scripts, checksummed artifacts, tag `exp9-frozen`). **Pre-10A is the first experiment run under this policy** (pre-registered before any test-pool run; see the Pre-10A section below).

---

## Phase 0 — consolidation, shared package, tests and reproduction

*After the 2026-12-29 feedback (`docs/feedback/feedback.md`). No experiment numbers were changed; Experiments 1–9 stay frozen at `exp9-frozen`.*

- **`atelier_w/` package** (shared library for new work; the frozen scripts in `experiments/` were not edited):
  `puckworld.py` (world, dynamics A/B/C, rendering, transitions), `models.py` (encoder / predictor / SIGReg / Academy / encoding),
  `writes.py` (ridge, tanh/quad/linear features, own + anchored + ensemble writes, validation-rollout γ selection, memory accounting),
  `cem.py` (running-cost CEM for single models / true simulator / ensemble pessimism, probe, rollout curves, control episodes),
  `keys.py` (one-step, 8-step, guard and bandit selection rules), `pools.py` (fixed episode pools), `metrics.py` (paired deltas, bootstrap CIs, memory ledger).
- **Golden tests** (`tests/`, stdlib `unittest`): seed-0 Academy frozen one-step A/B MSE (0.026954 / 0.120660), probe R² and effective rank (25.845),
  tanh2048 write (λ = 1.0, B one-step 0.0527955), quad write (λ = 1.0, B one-step 0.0494517), anchored write (λ = 3.0, val residual MSE 0.0385058,
  one-step A/B 0.0240603 / 0.0549299), γ selection (tanh 0.5, anchored 1.0), ensemble member 0 ≡ Exp 6 anchored write (max |ΔM| = 0; member val
  residuals 0.0385058 / 0.0385172 / 0.0385562), true-sim and anchored-write CEM H = 8 golden distances, fixed-pool slices, key-rule unit tests.
  Run: `../atelier/.venv/bin/python -m unittest discover -s tests -v` (~14 s on MPS).
- **`reproduce.py` + `reproduce_manifest.json`**: SHA-256 checksums for the 44 frozen result artifacts and 9 scripts (`--check`), a list of every
  experiment command (`--list`), package tests (`--tests`), and rerun-and-diff of any summary CSV (`--run exp6`, `--all`; tolerance 1e-4).
- **Environment:** `requirements.txt` pins Python 3.12.14 / torch 2.16.0 / numpy 2.5.5 / matplotlib 3.11.2; legacy scripts keep using `../atelier/.venv/bin/python`.
- **Fixed pools** (`atelier_w/pools.py`): simulator seeds stay `seed*1000 + offset` (A 1/2/3, B 4/5/6, C 8/9). Control episodes are slices of the
  deterministic stream with CEM noise `7000 + global index`: `stream_legacy` 0–107 and `probe_legacy` 200–223 (exploratory, already examined),
  **`validation` 300–363** (64 fresh episodes/seed, selection only), **`test` 1000–1063** (64 fresh episodes/seed, final evaluation only).
- **A legacy λ-selection bug found during extraction:** Exp 2/3 `select_lam` fit the ridge on validation rows and scored the same rows (kept as
  `select_lam_legacy` only to reproduce frozen numbers; test metrics themselves were on held-out test episodes). New work uses fit-on-train /
  score-on-validation (`select_lam_train_val`).
- **Housekeeping:** removed the five unreferenced `results/preview_*.png` duplicates (the README image is `docs/assets/screenshot.png`); the
  top-level status is now a compact index instead of duplicating every experiment section.

---

## Experiment 1 — The Written Hand

*Script:* `experiments/written_hand.py` · 5 seeds (0–4), ~20 s/seed on MPS · data: PACS 64×64 · Studio: frozen TAESD canvas + EyeCanvas (170,212, frozen after Academy) + Slow Hand S (74,436, frozen at the Academy state for all written arms).

### What was tested

After the Academy (photo, 20 epochs, latent distillation from the frozen TAESD encoder), **freeze the Eye and the Slow Hand S**. Rooms arrive one-way: `art_painting → cartoon → sketch`; no revisit, no room labels used in the loss. For each plate, **once**:

```
e  = Eye(x)                        256-d
L  = TAESD_encoder(x)              teacher latent
r  = L − S(e)                      residual the slow skill misses
φ(e) = [(e − μ)/σ ; 1]             μ, σ from the Academy photo split (D = 257)
A += φ φᵀ ;  B += φ rᵀ             cumulative sufficient statistics
M  = solve(A + λ I, B)             the write  (closed form, no epochs)
z  = S(e) + M φ(e)                 the read   → frozen canvas → x̂
```

- **λ = 3000** (linear) / **10000** (kernel) chosen by `--pilot-lambda` on a 90/10 train-split validation residual MSE (never on test).
- Kernel variant: `φ = [e_std ; tanh(e_std R + b) ; 1]` with `R ∈ R^{256×1024}` random, D = 1281.
- Low-rank variants: SVD truncation of the final `M` (r = 8/16/32/64).
- Direct ablation: `z = M φ(e)` with no slow `S`.
- Order check: rooms reversed.
- **Reproduced Studio anchors** (same seeds, same code paths): `when_learned`, `naive`, `joint_oracle`, `mixup_320` (Step 9: 0.0133), `kcenter_80_mixup` (Step 11: 0.0140) — all match the Studio's published numbers.

### Results (mean ± std over 5 seeds, closed-book pixel MSE; lower is better)

| Arm | What it is | Old domains (photo, art, cartoon) | All 4 domains | Gap avoided vs naive/floor | Inference state |
|---|---|---:|---:|---:|---:|
| **slow_hand_only** | **Academy Hand alone, no room training, M = 0** | **0.0128 ± 0.0001** | **0.0120 ± 0.0001** | **90.6% ± 1.8%** | 0 B written |
| when_learned (floor) | each room right after naive learning | 0.0125 ± 0.0001 | 0.0113 ± 0.0001 | — | — |
| joint_oracle | one Hand trained jointly on all 4 | **0.0122 ± 0.0001** | **0.0111 ± 0.0001** | — | — |
| naive | SGD Hand, 15 epochs/room, no replay | 0.0158 ± 0.0008 | 0.0138 ± 0.0006 | 0.0% | — |
| mixup_320 (Step 9) | k-means K=320 + mixup replay + SGD | 0.0133 ± 0.0001 | 0.0119 ± 0.0001 | 74.2% ± 5.9% | 594 KB |
| kcenter_80_mixup (Step 11) | k-center K=80 + mixup replay + SGD | 0.0140 ± 0.0002 | 0.0126 ± 0.0002 | 50.8% ± 8.8% | 164 KB |
| written_linear | ours: closed-form write of `M` on the residual (D=257) | 0.0134 ± 0.0001 | 0.0125 ± 0.0001 | 68.9% ± 6.1% | 263 KB |
| **written_linear_rank8** | ours: rank-8 truncation of `M` | **0.0131 ± 0.0001** | **0.0122 ± 0.0001** | **80.8% ± 2.8%** | **16.4 KB** |
| written_linear_rank16 | rank-16 truncation | 0.0131 ± 0.0001 | 0.0123 ± 0.0001 | 78.8% ± 3.3% | 32.8 KB |
| written_linear_rank32 | rank-32 truncation | 0.0132 ± 0.0001 | 0.0123 ± 0.0001 | 75.8% ± 4.0% | 65.7 KB |
| written_linear_rank64 | rank-64 truncation | 0.0133 ± 0.0001 | 0.0124 ± 0.0001 | 72.7% ± 4.7% | 131.3 KB |
| written_kernel | 1024 random tanh features, D=1281 | 0.0133 ± 0.0001 | 0.0124 ± 0.0001 | 72.8% ± 5.5% | 1.31 MB |
| written_direct | ablation: no slow Hand (`M φ(e) → L`) | 0.0228 ± 0.0002 | 0.0199 ± 0.0001 | −227.7% ± 77.4% | 263 KB |
| written_linear_reversed | rooms in reverse order; same final `M` | 0.0134 ± 0.0001 | 0.0125 ± 0.0001 | 68.9% ± 6.1% | 263 KB |

*Reference, Studio-reported (not re-run here): full raw-archive interleaved replay (SGD, 15 epochs/room) = 0.0124 old / 0.0112 all. That is the only Studio arm that beats the slow hand, and it beats it by 0.0004 old / 0.0008 all.*

**Write-time state:** `A` (257×257) + `B` (257×256) = 527 KB fp32 for the linear write (kernel: 7.9 MB) — the sufficient statistics needed to keep writing online. Inference only needs `M`.

**Per-domain final (written_linear_rank8 vs anchors):** photo 0.0098 (slow 0.0096, mixup 0.0102, oracle 0.0094); art 0.0135 (0.0132, 0.0138, 0.0129); cartoon 0.0159 (0.0155, 0.0158, 0.0144); sketch 0.0096 (0.0097, 0.0079, 0.0076).

### What the numbers say

1. **The write is exact as a write, and empty as a learner.**
   - recompile check: batch ridge on the stream `(Φ, R)` equals the cumulative write `M` — max |ΔM| **9.4e-15**.
   - order invariance: reversing the rooms gives the same final `M` — **9.9e-16**. The fit is a property of the record, not of the order — as the thesis wanted.
   - But the best validation residual MSE is 0.1546 vs **0.1658 for predicting zero residual** (~7% explained). The best ridge solution is dominated by shrinkage. Truncating `M` to rank 8 helps (16 KB beats 263 KB): only a few directions carry signal; the rest is noise the ridge cannot separate.
   - The newest room is not learned: sketch 0.0096 vs 0.0079 for mixup-SGD and 0.0077 floor — the write barely moves the needle where learning would matter.

2. **Richer bases do not rescue it** (`experiments/written_bases_probe.py`, seed 0, `results/written_bases_probe.log`): Eye penultimate (8192→512 random projection), Slow-Hand penultimate (4096→1024), and 8×8 RGB pixels all converge to the slow hand as λ grows (best old ≈ 0.0128–0.0131 vs slow-hand 0.0126 on seed 0); none beats doing nothing. The residual mapping `e → L − S(e)` is not linear in any of these frozen bases.

   - **A local kNN residual table does not rescue it either** (`experiments/written_knn_probe.py`, `results/written_knn_probe.log`): storing all 6,656 room pairs (13.6 MB) and reading `z = S(e) + weighted mean r` over the k nearest stored Eye latents gives **0.0130 old / 0.0121 all at k = 32–128** — still worse than the slow hand (0.0126 / 0.0118) and leaving sketch at 0.0095 vs 0.0079 for mixup-SGD.
   - **Anchoring the write does not rescue it** (`experiments/written_anchor_probe.py`, `results/written_anchor_probe.log`): including the Academy (photo) pairs in the fit, or zero-anchoring photo, recovers to 0.0129–0.0132 old on seed 0 — approaches the slow hand but never beats it; sketch stays 0.0094–0.0095.

3. **The do-nothing baseline is the real headline.** `slow_hand_only` (frozen after Academy) gets **0.0128 old / 0.0120 all** with zero room training, zero memory. That beats every memory-frugal room-training arm (mixup_320 0.0133, kcenter_80 0.0140, all written arms). The `when_learned` floor is only 0.0003 better; the oracle only 0.0006 better. So the Studio's old-domain "gap avoided" (naive − arm)/(naive − floor) is computed against a floor that is itself barely above doing nothing: an arm can claim 80% "gap avoided" and still lose to freezing after the Academy. On all-four domains the same story, slightly milder: slow hand 0.0120 vs mixup_320 0.0119 (tie) vs oracle 0.0111.

4. **What this does not settle.**
   - It does not settle closed-form writes *per se* — only the global-linear-on-static-Eye implementation. Residuals of *dynamics* (predicting next latent under new physics/conventions) may be smoother than the aesthetic residual across PACS cultures; that is the next experiment (U2/U3).
   - It does not settle localized writes: per-cluster keyed linear maps, RBF/attention keys, or modern-Hopfield memories could fit a nonlinear residual with the same closed-form one-pass property. A global `M` must be zero on the Academy distribution and active on rooms; a local write need not.
   - It does not test 128×128 (d=1024; low-rank M would be needed anyway).
   - And it changes the *Studio's* interpretation: the memory-accounting line (Steps 7–11) optimizes retention against a floor only 0.0003 above doing nothing; the honest scoreboard should add `slow_hand_only` and report all-domain / newest-domain MSE too.

### Files

```
Atelier W — The Written Hand/
├── README.md                              ← this file
├── requirements.txt                       ← pinned env (Python 3.12.14 / torch 2.16.0 / numpy 2.5.5 / matplotlib 3.11.2)
├── reproduce.py                           ← manifest: --check checksums, --tests, --run expN (diff summary CSV)
├── reproduce_manifest.json                ← SHA-256 of frozen artifacts + scripts (exp9-frozen)
├── atelier_w/                             ← shared package for new work (Phase 0)
│   ├── puckworld.py                       ← world, dynamics A/B/C, render, transitions
│   ├── models.py                          ← Encoder / Predictor / SIGReg / Academy / encoding
│   ├── writes.py                          ← ridge, tanh/quad writes, own/anchored/ensemble, γ selection, memory
│   ├── cem.py                             ← running-cost CEM (single / true / ensemble), probe, rollout curves, episodes
│   ├── keys.py                            ← one-step / 8-step / guard / bandit selection rules
│   ├── pools.py                           ← fixed per-seed pools (validation 300–363, test 1000–1063)
│   └── metrics.py                         ← paired deltas, bootstrap CIs, memory ledger
├── tests/                                 ← stdlib unittest golden + smoke tests (~14 s)
├── docs/
│   ├── index.html                         ← the 3D page (Written Hand studio)
│   ├── feedback/feedback.md               ← second-reviewer feedback (2026-12-29)
│   └── vendor/                            ← three.js r170 + OrbitControls (copied from the Studio)
├── experiments/
│   ├── written_hand.py                    ← Experiment 1 (5 seeds; all arms)
│   ├── written_bases_probe.py             ← richer feature bases probe (seed 0)
│   ├── written_knn_probe.py               ← local kNN residual write probe (seed 0)
│   ├── written_anchor_probe.py            ← photo-in-write / zero-anchor probe (seed 0)
│   ├── written_dynamics.py                ← Experiment 2 (3 seeds; puck world, dynamics shift, online key)
│   ├── written_dynamics_probe.py          ← feature-capacity probe for Experiment 2 (seed 0)
│   ├── written_control.py                 ← Experiment 3 (3 seeds; rollouts + CEM control)
│   ├── written_control_probe.py           ← rollout-stability probe (quad clipping / tanh / control, seed 0)
│   ├── written_coherence.py               ← Experiment 4 (3 seeds; shrinkage + anchored writes, H=4/8 control)
│   ├── written_coherence_probe.py         ← coherence probe (gamma / clamp / anchored / DAgger, seed 0)
│   ├── written_sequence.py                ← Experiment 5 (3 seeds; A→B→C stream, online key, own/anchored writes)
│   ├── make_figure_sequence.py            ← Experiment 5 figure
│   ├── written_longhorizon.py             ← Experiment 6 (3 seeds; H=8/12 CEM control, running stage cost)
│   ├── written_longhorizon_probe.py       ← objective probe (terminal vs running cost, budgets, RNG; seed 0)
│   ├── make_figure_longhorizon.py         ← Experiment 6 figure
│   ├── written_stream_control.py          ← Experiment 7 (3 seeds; closed-loop A→B→C stream, online/oracle key)
│   ├── make_figure_stream_control.py      ← Experiment 7 figure
│   ├── written_key_rules.py               ← Experiment 8 (3 seeds; four selection rules for control: 1-step, 8-step, guard, bandit)
│   ├── written_key_rules_probe.py         ← guard-envelope + fresh control-leaderboard probe (seeds 0–1)
│   ├── make_figure_key_rules.py           ← Experiment 8 figure
│   ├── written_ensemble.py                ← Experiment 9 (3 seeds; K=3 written-hand ensemble + pessimistic CEM at H=12)
│   ├── written_ensemble_probe.py          ← beta-sweep probe (seed 0, 12 fresh episodes)
│   ├── make_figure_ensemble.py            ← Experiment 9 figure
│   ├── prereg_control_audit.md            ← Pre-10A pre-registration (committed before any test-pool run)
│   ├── written_control_audit.py           ← Pre-10A audit + optimism-gap logging + merge/CI analysis
│   ├── control_audit_probe.py             ← noise + horizon probes (validation pool)
│   ├── make_figure_control_audit.py       ← Pre-10A figure
│   ├── make_figure.py                     ← Experiment 1 figure
│   ├── make_figure_dynamics.py            ← Experiment 2 figure
│   ├── make_figure_control.py             ← Experiment 3 figure
│   └── make_figure_coherence.py           ← Experiment 4 figure
└── results/
    ├── written_hand_report.json           ← per-seed records, aggregates, paired diffs, bytes
    ├── written_hand_summary.csv
    ├── written_bases_probe.log
    ├── written_knn_probe.log
    ├── written_anchor_probe.log
    ├── run_5seeds.log
    ├── fig_written_hand.png
    ├── written_dynamics_report.json
    ├── written_dynamics_summary.csv
    ├── written_dynamics_probe.log
    ├── run_dynamics_3seeds.log
    ├── fig_written_dynamics.png
    ├── written_control_report.json
    ├── written_control_summary.csv
    ├── run_control_3seeds.log
    ├── fig_written_control.png
    ├── written_coherence_report.json
    ├── written_coherence_summary.csv
    ├── written_coherence_probe.log
    ├── run_coherence_3seeds.log
    ├── fig_written_coherence.png
    ├── written_sequence_report.json
    ├── written_sequence_summary.csv
    ├── run_sequence_3seeds.log
    ├── fig_written_sequence.png
    ├── written_longhorizon_report.json
    ├── written_longhorizon_summary.csv
    ├── written_longhorizon_probe.log
    ├── run_longhorizon_3seeds.log
    ├── fig_written_longhorizon.png
    ├── written_stream_control_report.json
    ├── written_stream_control_summary.csv
    ├── run_stream_control_3seeds.log
    ├── fig_written_stream_control.png
    ├── written_key_rules_report.json
    ├── written_key_rules_summary.csv
    ├── written_key_rules_probe.log
    ├── run_key_rules_3seeds.log
    ├── fig_written_key_rules.png
    ├── written_ensemble_report.json
    ├── written_ensemble_summary.csv
    ├── written_ensemble_probe.log
    ├── run_ensemble_3seeds.log
    ├── fig_written_ensemble.png
    ├── control_audit_report.json
    ├── control_audit_summary.csv
    ├── control_audit_probe.log
    ├── control_audit_adapter_probe.log
    ├── run_control_audit.log
    └── fig_control_audit.png
```

### Run it

From this folder, using the Studio's environment:

```bash
# choose lambda on a train-only validation split (seed 0)
PYTHONPATH=../atelier/src ../atelier/.venv/bin/python experiments/written_hand.py --pilot-lambda

# the full 5-seed experiment (~2 min on MPS)
PYTHONPATH=../atelier/src ../atelier/.venv/bin/python experiments/written_hand.py --seeds 0 1 2 3 4

# richer-basis probe and figure
PYTHONPATH=../atelier/src ../atelier/.venv/bin/python experiments/written_bases_probe.py
../atelier/.venv/bin/python experiments/make_figure.py

# the page (serve from the repo root, or use the GitHub Pages site)
python3 -m http.server 8000
# → http://127.0.0.1:8000/Atelier%20W%20%E2%80%94%20The%20Written%20Hand/docs/index.html
```

### Data / reproducibility notes

- Data: PACS (as bundled by the Studio at `../atelier/data/pacs/train.parquet`); teacher latents from frozen TAESD (`madebyollin/taesd`); seeds 0–4; all Studio anchors were re-run here in the same process and match the Studio's published numbers (e.g. `mixup_320` 0.0133, `kcenter_80` 0.0140).
- λ was selected only on a 90/10 split of the training data (never test); the test sets are the Studio's held-out PACS test plates.
- All written arms share the identical frozen Eye and Slow Hand (the Academy state) — verified by resetting to `base_state` before the written section.

---

## Experiment 2 — Written Dynamics (U2/U3 bootstrap)

*Script:* `experiments/written_dynamics.py` · 3 seeds · ~1.5 min on MPS · feature probe: `experiments/written_dynamics_probe.py`. The question: **does a closed-form write adapt a small world model's *dynamics* after a dynamics shift, where static-frame residual writes failed?**

### The toy world and the model

- State `s = [x, y, vx, vy]` in the unit square; action `a ∈ [−1,1]²`; 32×32 greyscale images (a soft puck blob). Episode length 24; 240 train / 60 val / 80 test episodes per regime.
- Dynamics: `v' = damp·v + gain·a ; s' = s + dt·v'` (dt = 0.12) with wall bounce.
  **A (Academy):** damp 0.90, gain 0.18. **B (shift):** damp 0.65, gain 0.45. Same visual appearance — only the law changes.
- Model (LeWM-style, tiny): encoder `E` (3 convs → 32-d `z`) + predictor `P(z_{t−1}, z_t, a_t) → z_{t+1}` (MLP 128). Academy loss: next-embedding MSE + SIGReg (λ = 0.09). `E` is frozen for all adaptation arms; `z` has eff. rank 25.6/32 and a linear probe recovers `(x, y)` with R² ≈ 0.95 on both regimes (velocity is not single-frame readable — it comes from the two-frame history).
- Written features `u = [z_{t−1}, z_t, a_t]` (66-d), standardized with Academy statistics; bases: linear (67), tanh512 (579), tanh2048 (2115), **quadratic** (66 + 2211 products + 1 = 2278), each followed by ridge `M = (ΦᵀΦ + λI)⁻¹ΦᵀR` with λ chosen on a B validation split (never test).

### Results — next-latent MSE (mean ± std, 3 seeds; lower is better)

| Arm | A-test — old dynamics (retention) | B-test — shifted dynamics (adaptation) | M / notes |
|---|---:|---:|---|
| frozen_A — no adaptation | **0.0274 ± 0.0004** | 0.1107 ± 0.0089 | the Academy model on the new law |
| naive SGD · B, 1 pass | 0.0348 ± 0.0017 | 0.0832 ± 0.0053 | one epoch — same data budget as the write |
| naive SGD · B, 12 epochs | 0.0661 ± 0.0042 | **0.0319 ± 0.0018** | adapts fully, forgets A (2.4×) |
| written linear · unkeyed | 0.0322 ± 0.0007 | 0.0919 ± 0.0074 | 67 features, 8.6 KB |
| written linear · keyed | 0.0274 ± 0.0004 | 0.0919 ± 0.0074 | A untouched |
| written tanh512 · unkeyed / keyed | 0.0461 / 0.0274 | 0.0714 ± 0.0066 | 512 random tanh features, 74 KB |
| written tanh2048 · unkeyed / keyed | 0.0570 / 0.0274 | 0.0476 ± 0.0043 | 2048 features, 271 KB |
| written quad · unkeyed | 0.0508 ± 0.0020 | 0.0442 ± 0.0047 | 2278 features, 292 KB |
| **written quad · keyed** | **0.0274 ± 0.0004** | **0.0442 ± 0.0047** | **−60% on B, zero cost on A** |
| **written quad · anchored (B + A residuals)** | **0.0200 ± 0.0009** | 0.0478 ± 0.0044 | beats frozen A too! |
| joint SGD · A+B, 60 epochs, unkeyed | 0.0248 ± 0.0009 | 0.0368 ± 0.0021 | long training partly infers the regime |
| joint oracle · A+B, 60 epochs, regime key | **0.0169 ± 0.0006** | **0.0248 ± 0.0024** | upper bound with explicit context |

**Feature-capacity probe** (`written_dynamics_probe.py`, seed 0, no key): linear → 0.1001 B; tanh512 → 0.0780; tanh1024 → 0.0647; tanh2048 → 0.0517; quadratic → **0.0477** (unkeyed A rises 0.033 → 0.052 as capacity grows). Richer features, not a different algorithm, are what close the gap.

### Online key from surprise (causal, no labels)

The key above was an oracle. In a real stream we need it from the model's own error. A causal EWMA (α = 0.2) of the per-hypothesis prediction error over observed transitions — hypothesis A = frozen `P_A` with no correction, hypothesis B = `P_A + M_quad·φ` — picks the regime key for the *next* transition. Stream: 25 A episodes → 25 B → 15 A → 15 B (80 episodes, 1,840 transition steps); fresh seeds; **written quad keyed**.

| Stream policy | Mean next-latent MSE | Key accuracy |
|---|---:|---:|
| always A (frozen, no write) | 0.0639 ± 0.0038 | 50% |
| always B (keyed write applied everywhere) | 0.0446 ± 0.0026 | 50% |
| **online key from surprise** | **0.0333 ± 0.0016** | **96.0% ± 0.8%** |
| oracle key | 0.0328 ± 0.0016 | 100% |

Detection delays at the three switches (transitions until the right key returns): seed 0 `[3, 4, 1]`, seed 1 `[2, 4, 1]`, seed 2 `[2, 10, 1]` — typically 2–4 transitions, worst 10. Cost of key errors is small: online is 0.0333 vs oracle 0.0328, far better than either fixed key.

![Experiment 2 figure](results/fig_written_dynamics.png)

### What it says

1. **Richer closed-form features turn Experiment 2 into a real positive.** The keyed quadratic write cuts shifted-dynamics error **−60%** (0.1107 → 0.0442) in one pass, zero epochs, 292 KB, with A at 0.0274 untouched — closing **84%** of the gap between frozen and 12-epoch SGD on B, without that SGD's forgetting (A 0.0661). The anchored quadratic write is even better: **A 0.0200** (better than the frozen Academy model) and B 0.0478. Compared with one-pass SGD (A 0.0348 / B 0.0832), the write is better on both axes.
2. **A change of law still needs a key for a one-pass write.** Unkeyed quad degrades A to 0.0508 (vs 0.0274); keyed leaves A bit-identical. But the key **can be gotten online from surprise alone**: 96% accuracy, 0.0333 MSE vs oracle 0.0328. That closes the "get the key online" question in this toy setting.
3. **Long-trained baselines remain stronger in raw MSE.** Joint SGD A+B (60 epochs, no key) reaches 0.0248 / 0.0368; the context-keyed oracle 0.0169 / 0.0248. Writes win on **cost and forgetting** (one closed-form pass, zero epochs, ~292 KB, no old-data re-training), not on the ceiling.
4. **Caveats.** Toy 32×32 one-puck world, 3 seeds, predictor-only adaptation (encoder frozen; no visual shift), quadratic basis fixed a priori, λ on held-out B; the online-key test is one stream schedule at α = 0.2 with 1,840 transitions. Multi-step rollouts, visual shifts and pixel-space world models are not tested yet.

### Run it

```bash
../atelier/.venv/bin/python experiments/written_dynamics.py --seeds 0 1 2
../atelier/.venv/bin/python experiments/written_dynamics_probe.py
../atelier/.venv/bin/python experiments/make_figure_dynamics.py
```

Outputs: `results/written_dynamics_report.json`, `results/written_dynamics_summary.csv`, `results/fig_written_dynamics.png`, `results/run_dynamics_3seeds.log`.

---

## Experiment 3 — Written Dynamics under its own rollout, and in control

*Script:* `experiments/written_control.py` · 3 seeds · ~2.5 min on MPS · probe: `experiments/written_control_probe.py`.
Experiment 2 measured one-step latent MSE. A world model has to survive its own predictions and be useful for planning. This tests the written dynamics in (a) open-loop rollouts and (b) closed-loop CEM goal-reaching, on the same puck world.

### A · Open-loop rollout on shifted dynamics B — latent MSE at horizon h (3 seeds; lower is better)

| Arm | h=1 | h=2 | h=4 | h=8 | h=12 | h=16 |
|---|---:|---:|---:|---:|---:|---:|
| frozen_A | 0.080 | 0.325 | 1.008 | 1.605 | 1.716 | 1.760 |
| written_quad_keyed | 0.029 | 0.144 | **6.42** | 7.7e26 | NaN | NaN |
| written_tanh_keyed | 0.033 | 0.095 | **0.380** | 1.873 | 3.123 | 7.402 |
| naive_B_1pass | 0.066 | 0.233 | 0.727 | 1.256 | 1.285 | 1.466 |
| naive_B (12 ep) | 0.016 | 0.053 | 0.216 | 0.569 | 0.735 | 0.895 |
| joint_unkeyed | 0.031 | 0.123 | 0.399 | 0.772 | 0.906 | 0.925 |
| joint_oracle | 0.017 | 0.058 | 0.208 | 0.453 | 0.611 | 0.701 |

On regime A the keyed written arms are identical to frozen_A (0.0125, 0.0499, 0.3355, 1.2241, 1.3685, 1.6567); joint_oracle A = (0.008, 0.034, 0.168, 0.538, 0.881, 1.168).

### B · CEM goal-reaching — success rate (final true distance < 0.12 after 14 steps)

14 episodes per regime × 3 seeds; same CEM budget for every model (48 samples, 5 iterations, horizon H = 4, top-10, receding horizon; cost from a ridge probe `z → (x, y)` trained on Academy frames). `true_sim` = CEM on the true simulator; `random` = random actions.

| Model used by CEM | A — old dynamics | B — shifted dynamics |
|---|---:|---:|
| frozen_A | 0.69 ± 0.11 | 0.60 ± 0.17 |
| written_quad_keyed | 0.69 ± 0.11 | 0.07 ± 0.07 |
| **written_tanh_keyed** | **0.69 ± 0.11** | **0.74 ± 0.18** |
| naive_B_1pass | 0.24 ± 0.15 | 0.41 ± 0.04 |
| naive_B (12 ep) | 0.43 ± 0.26 | 0.76 ± 0.11 |
| joint_unkeyed | 0.74 ± 0.15 | 0.83 ± 0.11 |
| joint_oracle | 0.69 ± 0.18 | 0.86 ± 0.07 |
| true_sim | 1.00 | 1.00 |
| random | 0.02 ± 0.04 | 0.07 ± 0.07 |

![Experiment 3 figure](results/fig_written_control.png)

### What it says

1. **One-step accuracy is treacherous.** The quadratic write was the best one-step model (B-test 0.0442, −60%) — and it **explodes under its own rollout**: h1 0.029, h2 0.144, h4 6.42, h8 7.7e26, NaN by h12. CEM planning with it gets **0.07** on B, worse than the unadapted frozen model (0.60): the planner is betrayed by a model whose one-step error hides an unstable feedback loop. (`written_control_probe.py`: clipping the quadratic features, scaling the correction 0.5×/0.25×, or clamping the output to the latent range bounds the blow-up but still leaves h8 ≈ 5–10, and none of them is the clean fix.)
2. **Bounded features are the fix — for short horizons.** The tanh2048 write (same closed form, 271 KB) rolls out stably: h1 0.033, h2 0.095, h4 0.380 — better than frozen (0.080 / 0.325 / 1.008) and one-pass SGD (0.066 / 0.233 / 0.727) — then degrades faster than frozen (h8 1.87 vs 1.61; h16 7.4 vs 1.76). With the **horizon-4 CEM planner** this is enough: goal-reaching on B rises **0.60 → 0.74**, with A staying at 0.69 (same as frozen, keyed write). It matches 12-epoch SGD on B (0.76) while not forgetting A (SGD drops A to 0.43).
3. **What kind of win this is.** Written dynamics is a **short-horizon, zero-epoch, no-forget adapter**, best up to h ≈ 4 where model-based planning operates. Beyond that compounding error dominates and long-trained models win: joint_unkeyed 0.83 B / 0.74 A; joint_oracle 0.86 / 0.69; true simulator 1.00. It is not a substitute for a properly trained long-horizon world model.
4. **Caveats.** Toy puck world, 3 seeds, 14 control episodes per regime per seed (success is noisy, ±0.1–0.2), predictor-only adaptation (encoder frozen), one CEM setting (S = 48, 5 iters, H = 4) fixed before the run, linear ridge probe. A longer planning horizon (H ≥ 8) would likely erase the tanh-written advantage, since its h8+ rollouts are worse than frozen — untested.

### Run it

```bash
../atelier/.venv/bin/python experiments/written_control.py --seeds 0 1 2
../atelier/.venv/bin/python experiments/written_control_probe.py
../atelier/.venv/bin/python experiments/make_figure_control.py
```

Outputs: `results/written_control_report.json`, `results/written_control_summary.csv`, `results/fig_written_control.png`, `results/run_control_3seeds.log`.

---

## Experiment 4 — Making the write rollout-coherent

*Script:* `experiments/written_coherence.py` · 3 seeds · ~5 min on MPS · probe: `experiments/written_coherence_probe.py`.
Experiment 3 left the hard question: the bounded tanh write helped at h ≤ 4 and then rolled out *worse* than frozen (h8 1.87 vs 1.61, h16 7.4 vs 1.76), while the quadratic write exploded. Can a closed-form write be made rollout-coherent without epochs?

### Method

- Start from the bounded **tanh2048 write** (ridge on one-step residuals, λ on one-step validation) and the **anchored tanh write** (one ridge fit on B + A residuals, λ ∈ {0.3…1000} chosen on one-step validation → λ = 3 for all seeds).
- **Rollout-selected shrinkage:** pick a scalar γ ∈ {0.25, 0.5, 0.75, 1.0} minimizing open-loop rollout MSE on **B validation episodes** (60 episodes; mean over h = 4, 8, 12), then read `z = P_A(…) + γ φ(u) M`. Still closed form, one pass, zero epochs. Selected γ: tanh = {0.5, 0.75, 0.5}; anchored = {1.0, 1.0, 1.0}.
- Probe (seed 0): correction scaling γ, latent-range clamping, anchored λ sweep, and a **DAgger-style iterative closed-form refit** (fit on true transitions + on-model rollout states labelled with the true next latent, 4 iterations) were all compared; shrinkage and anchoring won (DAgger: h8 1.27–1.39, h16 ≈ 2.0; clipped quadratic still explodes by h12).

### Results — regime B (shifted dynamics), 3 seeds

**Open-loop rollout latent MSE** (one-step test MSE in the last column):

| Arm | h=1 | h=2 | h=4 | h=8 | h=12 | h=16 | one-step B |
|---|---:|---:|---:|---:|---:|---:|---:|
| frozen_A | 0.080 | 0.325 | 1.008 | 1.605 | 1.716 | 1.760 | 0.1107 |
| written_tanh (γ = 1) | 0.033 | 0.095 | 0.380 | 1.873 | 3.123 | 7.402 | 0.0478 |
| **written_tanh_shrunk (γ\*)** | 0.039 | 0.131 | 0.410 | **0.958** | **1.197** | **1.357** | 0.0537 |
| **written_anchored_shrunk** | 0.042 | 0.150 | 0.470 | 0.970 | 1.235 | 1.351 | 0.0505 |
| naive_B_1pass | 0.066 | 0.233 | 0.727 | 1.256 | 1.285 | 1.466 | 0.0832 |
| naive_B (12 ep) | 0.016 | 0.053 | 0.216 | 0.569 | 0.735 | 0.895 | 0.0319 |
| joint_unkeyed | 0.031 | 0.123 | 0.399 | 0.772 | 0.906 | 0.925 | 0.0368 |
| joint_oracle | 0.016 | 0.057 | 0.208 | 0.453 | 0.611 | 0.701 | 0.0248 |

**Regime A (old dynamics) rollouts:** frozen_A = written_tanh = written_tanh_shrunk = (0.012, 0.050, 0.335, 1.224, 1.368, 1.657); **written_anchored_shrunk** = (0.012, 0.054, **0.245**, **0.903**, 1.433, 1.615) — anchored improves A at h4/h8 and A one-step (0.0228 vs 0.0274). joint_oracle A = (0.008, 0.034, 0.168, 0.538, 0.881, 1.168).

**CEM goal-reaching success** (14 episodes/regime, 14 steps, same budget S = 48, 5 iters, cost via ridge probe):

| Model used by CEM | H = 4: A | H = 4: B | H = 8: A | H = 8: B |
|---|---:|---:|---:|---:|
| frozen_A | 0.69 ± 0.11 | 0.60 ± 0.17 | 0.26 ± 0.15 | 0.33 ± 0.08 |
| written_tanh (γ = 1) | 0.69 ± 0.11 | 0.74 ± 0.18 | 0.26 ± 0.15 | 0.12 ± 0.08 |
| written_tanh_shrunk | 0.69 ± 0.11 | 0.74 ± 0.11 | 0.26 ± 0.15 | 0.38 ± 0.11 |
| **written_anchored_shrunk** | **0.69 ± 0.18** | **0.86 ± 0.07** | **0.40 ± 0.15** | 0.31 ± 0.22 |
| naive_B (12 ep) | 0.43 ± 0.26 | 0.76 ± 0.11 | 0.40 ± 0.11 | 0.38 ± 0.17 |
| joint_oracle | 0.69 ± 0.18 | 0.86 ± 0.07 | 0.57 ± 0.14 | 0.36 ± 0.07 |
| true_sim | 1.00 | 1.00 | 1.00 | 1.00 |

![Experiment 4 figure](results/fig_written_coherence.png)

### What it says

1. **Rollout-selected shrinkage makes the write coherent.** With γ = 0.5–0.75 (validation rollouts only), the tanh write's B rollout MSE drops from 1.873 / 3.123 / 7.402 to **0.958 / 1.197 / 1.357** at h8/12/16 — better than frozen (1.605 / 1.716 / 1.760) at **every** horizon, while one-step B stays 0.0537 (frozen 0.1107). It now matches one-pass SGD on h8–16 (1.256 / 1.285 / 1.466) and no longer self-destructs. Still behind 12-epoch SGD (0.569 / 0.735 / 0.895) and the oracle.
2. **Anchoring adds A.** One ridge fit on B + A residuals (λ = 3, γ = 1, no shrink needed) matches the shrunk write on B (0.970 / 1.351) and improves the old regime: A one-step 0.0228 (frozen 0.0274), h4 0.245 (frozen 0.335), h8 0.903 (frozen 1.224). It is the best written model overall.
3. **Control: the anchored write now matches the joint oracle at H = 4.** B goal success **0.86** (frozen 0.60; naive 12-epoch 0.76 but its A is 0.43 vs 0.69 here), A stays 0.69. This is with one closed-form pass, zero epochs, 271 KB.
4. **H = 8 control is under-powered** (same small CEM budget as H = 4): everything except true_sim is low; un-shrunk tanh collapses to 0.12 on B (planner exploits the unstable model), shrinkage restores 0.38 (= frozen 0.33, naive 0.38), anchored 0.31 B / 0.40 A. Only claimable: shrinkage prevents the catastrophic longer-horizon drop.
5. **Caveats.** Toy puck world, 3 seeds, γ chosen on 60 B validation episodes; H = 8 CEM budget too small for a clean longer-horizon test; shrinkage slightly raises one-step B (0.0537 vs 0.0478); long-horizon rollouts still behind naive_B and the oracle; no visual shift or pixel-space world model yet.

### Run it

```bash
../atelier/.venv/bin/python experiments/written_coherence.py --seeds 0 1 2
../atelier/.venv/bin/python experiments/written_coherence_probe.py
../atelier/.venv/bin/python experiments/make_figure_coherence.py
```

Outputs: `results/written_coherence_report.json`, `results/written_coherence_summary.csv`, `results/fig_written_coherence.png`, `results/run_coherence_3seeds.log`.

---

## Experiment 5 — Sequential regimes A→B→C and back, with the online key

*Script:* `experiments/written_sequence.py` · 3 seeds · ~45 s on MPS.
Does the closed-form write + surprise key survive a third regime and repeated switches (drift and return)?

### Setup

- Third regime **C**: damp 0.80, gain 0.30 (A = 0.90/0.18; B = 0.65/0.45).
- Three hypotheses: **A** = `P_A` (no write); **B** = `P_A + φ M_B`; **C** = `P_A + φ M_C`; tanh2048 features of standardized `u` (same as Exp 2–4).
- Two write-fitting modes: **own** (ridge on that regime's residuals only; λ on that regime's validation) and **anchored** (ridge on that regime + A residuals; λ = 3; the Exp 4 write).
- Stream: 3 cycles × (A 20 eps → B 20 → C 20) = **9 chunks, 180 episodes, 4,140 transitions**. Causal key: EWMA (α = 0.2) of each hypothesis' prediction error, chosen before seeing the next latent; no labels.

### Results (3 seeds)

| Policy | Stream MSE | Key accuracy (vs regime label) |
|---|---:|---:|
| frozen A (no write, no key) | 0.0633 | — |
| own · static B / static C | 0.0446 / 0.0341 | — |
| own · oracle key | 0.0326 ± 0.0020 | 100% |
| **own · online key** | **0.0315 ± 0.0023** | 69.0% ± 2.1% |
| anchored · static B / static C | 0.0324 / 0.0332 | — |
| anchored · oracle key | 0.0335 ± 0.0021 | 100% |
| **anchored · online key** | **0.0296 ± 0.0024** | 50.4% ± 1.7% |

**Per-regime stream MSE (online key)** — frozen A: A 0.0264 · B 0.1080 · C 0.0555; own: A 0.0217 · B 0.0466 · C 0.0261; anchored: A 0.0147 · B 0.0501 · C 0.0241.

**Detection delays per seed (transitions at the 8 switches):**
own: `[9,6,7,8,16,9,5,3]`, `[5,9,32,11,7,20,8,0]`, `[9,2,10,3,1,11,11,8]`;
anchored: `[4,10,189,2,23,148,2,24]`, `[2,17,460,4,7,460,3,17]`, `[8,17,114,1,1,66,11,28]` (460 = whole chunk; the selector never switches back to A because the anchored writes are just as good on A).

![Experiment 5 figure](results/fig_written_sequence.png)

### What it says

1. **It survives drift and return — and beats every static key.** Over 9 chunks, the causal surprise key with anchored writes gets **0.0296** stream MSE vs **0.0633** frozen A and static B 0.0324 / static C 0.0332; own writes: 0.0315 vs 0.0446 / 0.0341. Online is slightly *below* the true-regime oracle (0.0296 vs 0.0335 anchored; 0.0315 vs 0.0326 own): selecting whichever hypothesis has been best recently acts as a causal mixture-of-experts.
2. **With anchored writes, "key accuracy vs regime label" is the wrong metric.** Anchored writes stay competent on A, so the selector often keeps a non-A key on A at no cost (accuracy 50.4%; two chunks never switch back in seed 1). Own writes are also cross-confused between B and C (accuracy 69.0%) — on those regimes the other write is sometimes the better predictor. What matters is stream MSE, and it improves.
3. **Per-regime gains**: anchored online: A 0.0147 (frozen 0.0264), B 0.0501 (frozen 0.1080), C 0.0241 (frozen 0.0555). The new regime C is learned by its write with zero epochs; A is better than frozen.
4. **Caveats.** Toy puck world, 3 seeds, one stream schedule (20-episode chunks × 3 cycles), α = 0.2, C dynamics chosen a priori; "key accuracy" is not meaningful for anchored writes (reported anyway); no control test here and no visual shift.

### Run it

```bash
../atelier/.venv/bin/python experiments/written_sequence.py --seeds 0 1 2
../atelier/.venv/bin/python experiments/make_figure_sequence.py
```

Outputs: `results/written_sequence_report.json`, `results/written_sequence_summary.csv`, `results/fig_written_sequence.png`, `results/run_sequence_3seeds.log`.

---

## Experiment 6 — Longer-horizon control with a real CEM budget

*Script:* `experiments/written_longhorizon.py` · 3 seeds · ~17.5 min on MPS · probe: `experiments/written_longhorizon_probe.py` · figure: `experiments/make_figure_longhorizon.py`.
Experiment 4's H = 8 control was under-powered and looked bad for every model. Before just spending a bigger budget, the probe asked why. **The objective was broken:** CEM scored only the terminal position after H steps. With receding-horizon replanning the first action of an endpoint-only plan is arbitrary (any loop back to the goal scores equally), and at H ≥ 8 this is degenerate even for the true simulator.

### Method

- **Probe (seed 0, 14 episodes):** terminal-only vs running stage cost, budgets S = 48…512 / iters 5…15 / top-k 10…32, four planner RNG seeds.
  - true_sim, terminal cost, regime B: H = 8 → **0.64–0.71** across budgets and **0.50–0.79** across planner RNG seeds (1.00 at H = 4); H = 12 → **0.21–0.43**. Regime A at H = 12 → 0.14–0.57.
  - true_sim, **running stage cost** (sum of squared probe-position errors over the horizon): **1.00** on A and B at H = 8 and H = 12 for every budget tested.
  - Under terminal cost with the big budget the oracle model on B gets 0.12 ± 0.15 (it plans into its own blind spots), so Exp 4's H = 8 row measured the objective, not model quality.
- **Exp 6:** running stage cost, S = 128, 10 iters, top-16, 14 control steps, **30 episodes/regime/seed × 3 seeds**. Arms: `frozen_A`; `written_tanh_shrunk` (Exp 4's γ*-shrunk keyed write; equals `frozen_A` on A by construction); `written_anchored` (B+A ridge write, γ = 1, λ = 3); `naive_B` (12 epochs); `joint_oracle`; `true_sim`; `random`. Selected γ per seed: tanh {0.5, 0.75, 0.5}; anchored {1, 1, 1}; anchored λ = 3 all seeds.
- A **terminal-cost diagnostic at H = 8** with the same big budget and 14 episodes/regime is kept alongside (Table C).

### Results — running-stage-cost CEM (3 seeds, 30 episodes/regime; mean ± std over seeds)

**Goal-reaching success (final true distance < 0.12 after 14 steps):**

| Model used by CEM | H = 8 · A | H = 8 · B | H = 12 · A | H = 12 · B |
|---|---:|---:|---:|---:|
| frozen_A | 0.68 ± 0.04 | 0.73 ± 0.03 | 0.61 ± 0.10 | 0.79 ± 0.10 |
| written_tanh_shrunk (γ*) | 0.68 ± 0.04 | 0.82 ± 0.02 | 0.61 ± 0.10 | 0.84 ± 0.07 |
| **written_anchored (γ = 1)** | **0.76 ± 0.13** | **0.90 ± 0.07** | **0.63 ± 0.03** | **0.84 ± 0.10** |
| naive_B (12 epochs) | 0.73 ± 0.12 | 0.77 ± 0.03 | 0.60 ± 0.10 | 0.81 ± 0.04 |
| joint_oracle | 0.60 ± 0.13 | 0.94 ± 0.05 | 0.57 ± 0.09 | 0.84 ± 0.05 |
| true_sim | 1.00 | 1.00 | 1.00 | 1.00 |
| random | 0.01 ± 0.02 | 0.04 ± 0.02 | 0.01 ± 0.02 | 0.04 ± 0.02 |

**Mean final true distance (lower is better):**

| Model used by CEM | H = 8 · A | H = 8 · B | H = 12 · A | H = 12 · B |
|---|---:|---:|---:|---:|
| frozen_A | 0.125 | 0.124 | 0.122 | 0.097 |
| written_tanh_shrunk | 0.125 | 0.070 | 0.122 | 0.071 |
| **written_anchored** | **0.080** | **0.059** | **0.095** | **0.070** |
| naive_B | 0.092 | 0.074 | 0.106 | 0.073 |
| joint_oracle | 0.109 | 0.055 | 0.118 | 0.073 |
| true_sim | 0.007 | 0.015 | 0.014 | 0.019 |

Final distance favors the anchored write over frozen_A in **every seed** at both horizons and both regimes (12/12 seed×horizon×regime cells; −0.018 to −0.084 per seed).

**Table C — terminal-only diagnostic, H = 8, same big budget (14 episodes/regime, 3 seeds; success):**

| Model used by CEM | A | B |
|---|---:|---:|
| frozen_A | 0.21 ± 0.07 | 0.29 ± 0.07 |
| written_tanh_shrunk | 0.21 ± 0.07 | 0.19 ± 0.15 |
| written_anchored | 0.26 ± 0.04 | 0.38 ± 0.18 |
| naive_B | 0.33 ± 0.15 | 0.17 ± 0.04 |
| joint_oracle | 0.43 ± 0.00 | 0.12 ± 0.15 |
| true_sim | 0.95 ± 0.04 | 0.74 ± 0.04 |
| random | 0.02 ± 0.04 | 0.07 ± 0.07 |

![Experiment 6 figure](results/fig_written_longhorizon.png)

### What it says

1. **The long-horizon test was broken by the objective, not (only) by the budget.** Terminal-only cost caps true_sim at 0.74 ± 0.04 on B at H = 8 even at S = 128 / 10 iters / top-16 (probe: 0.64–0.71 across budgets, 0.50–0.79 across RNG; 0.21–0.43 at H = 12) while a running stage cost gives true_sim 1.00 everywhere. Under terminal cost CEM also exploits the model (joint oracle on B: 0.12 vs frozen 0.29). Exp 4's H = 8 row should not be read as model quality.
2. **H = 8, running cost: the anchored write is the best learned model overall.** B success **0.90 ± 0.07** (frozen 0.73 ± 0.03, naive_B 0.77 ± 0.03, tanh_shrunk 0.82 ± 0.02), close to the joint oracle 0.94 ± 0.05; A **0.76 ± 0.13** (frozen 0.68 ± 0.04, naive_B 0.73 ± 0.12, oracle 0.60 ± 0.13). Per-seed anchored − frozen on B: +0.20 / +0.23 / +0.07; final distance B 0.059 vs 0.124, A 0.080 vs 0.125. Zero epochs, one pass, 271 KB.
3. **H = 12: success saturates for every learned model; the write advantage is within noise on the threshold, but still present in final distance.** B: anchored 0.84 ± 0.10 = tanh_shrunk 0.84 ± 0.07 = oracle 0.84 ± 0.05, naive 0.81, frozen 0.79; A: 0.63 ± 0.03 vs frozen 0.61 ± 0.10, oracle 0.57 ± 0.09; true_sim 1.00. Final distance still improves in every seed (B 0.070 vs 0.097 frozen; A 0.095 vs 0.122). The highest-fidelity learned model is not better at planning: the joint oracle's 12-step rollout MSE (0.611) is half the anchored write's (1.235) yet H = 12 success is identical (0.84 on B) — the remaining gap to true_sim is compounding error / planner exploitation at 12 steps.
4. **Caveats.** Toy puck world; 3 seeds; 30 episodes/regime (14 for the terminal diagnostic); success at threshold 0.12 is coarse (the joint oracle has better final distance than frozen_A on A at H = 8 yet lower success: 0.60 vs 0.68); the running-cost objective was adopted after the probe exposed the terminal-cost ceiling (both reported); the task is easy for a perfect model (true_sim 1.00), so the learned-model ceiling at H = 12 is the open problem; no visual shift.

### Run it

```bash
../atelier/.venv/bin/python experiments/written_longhorizon.py --seeds 0 1 2 --horizons 8 12 --episodes 30 --terminal-diag
../atelier/.venv/bin/python experiments/written_longhorizon_probe.py
../atelier/.venv/bin/python experiments/make_figure_longhorizon.py
```

Outputs: `results/written_longhorizon_report.json`, `results/written_longhorizon_summary.csv`, `results/written_longhorizon_probe.log`, `results/run_longhorizon_3seeds.log`, `results/fig_written_longhorizon.png`.

---

## Experiment 7 — Closed-loop control on the A→B→C stream with the online surprise key

*Script:* `experiments/written_stream_control.py` · 3 seeds · ~12.7 min on MPS · figure: `experiments/make_figure_stream_control.py`.
Experiment 5 showed the surprise key tracks sequential regimes in prediction; Experiment 6 showed the anchored write controls best at H = 8 when the regime is known. This closes the loop: can one controller track a changing world with no labels, and how fast does control recover after a switch?

### Method

- **Stream:** 3 cycles × (A 12 eps → B 12 → C 12) = 9 chunks, **108 episodes per seed**, 14 control steps each, 3 seeds. Regimes: A (0.90, 0.18, 0.12), B (0.65, 0.45, 0.12), C (0.80, 0.30, 0.12).
- **Hypotheses and writes:** for each write family, three transition models — A = `P_A`; B = `P_A + φ M_B`; C = `P_A + φ M_C` (tanh2048 features). `anchored` fits on regime + A residuals, `own` on that regime only (Exp 5 `fit_write`; λ = 3 all seeds in every case).
- **Online key:** causal EWMA (α = 0.2) of each hypothesis' prediction error on the transitions the controller itself produces (13 scored transitions per episode; first action unscored; scores start in A as in Exp 5). The chosen hypothesis plans the next action with **running-cost CEM** (H = 8, S = 128, 10 iters, top-16 — the Exp 6 planner).
- **Arms:** `frozen_A` (P_A always); `online_anchored`, `online_own`; `oracle_anchored`, `oracle_own` (label key: true regime's hypothesis); `true_sim`; `random`.

### Results (3 seeds, 108 episodes/seed; mean ± std over seeds)

**Goal-reaching success (final true distance < 0.12):**

| Arm | Overall | A | B | C | Mean final distance |
|---|---:|---:|---:|---:|---:|
| frozen_A | 0.802 ± 0.023 | 0.81 ± 0.10 | 0.81 ± 0.07 | 0.80 ± 0.06 | 0.099 ± 0.007 |
| online_anchored | 0.836 ± 0.066 | 0.74 ± 0.14 | **0.90 ± 0.08** | **0.87 ± 0.06** | **0.074 ± 0.009** |
| oracle_anchored | 0.855 ± 0.069 | 0.81 ± 0.10 | 0.88 ± 0.06 | 0.88 ± 0.10 | 0.077 ± 0.014 |
| online_own | 0.836 ± 0.054 | 0.74 ± 0.11 | **0.90 ± 0.06** | **0.87 ± 0.06** | 0.080 ± 0.011 |
| oracle_own | 0.852 ± 0.064 | 0.81 ± 0.10 | 0.88 ± 0.04 | 0.87 ± 0.07 | 0.078 ± 0.012 |
| true_sim | 1.000 | 1.00 | 1.00 | 1.00 | 0.012 |
| random | 0.037 ± 0.019 | 0.01 | 0.04 | 0.06 | 0.478 |

**Mean final true distance by regime (lower is better):**

| Arm | A | B | C | Overall |
|---|---:|---:|---:|---:|
| frozen_A | 0.107 ± 0.031 | 0.104 ± 0.034 | 0.087 ± 0.008 | 0.099 ± 0.007 |
| online_anchored | 0.099 ± 0.029 | **0.058 ± 0.014** | **0.065 ± 0.004** | **0.074 ± 0.009** |
| oracle_anchored | 0.107 ± 0.031 | 0.062 ± 0.013 | 0.062 ± 0.011 | 0.077 ± 0.014 |
| online_own | 0.112 ± 0.031 | 0.063 ± 0.008 | 0.065 ± 0.004 | 0.080 ± 0.011 |
| oracle_own | 0.107 ± 0.031 | 0.063 ± 0.006 | 0.066 ± 0.006 | 0.078 ± 0.012 |
| true_sim | 0.008 | 0.016 | 0.011 | 0.012 |

**Key tracking and recovery after the 8 switches (per seed; pooled over switches):**

| Keyed arm | Key acc (step) | Key acc (episode majority) | Steps to first correct hypothesis | Majority-correct episode* |
|---|---:|---:|---:|---:|
| online_own | 0.74 ± 0.03 | 0.78 ± 0.04 | 8.2 (max 28) | 0.62 (max 2) |
| online_anchored | 0.53 ± 0.01 | 0.54 ± 0.02 | 42.0 (incl. 168 = never) | 3.96 (two never per seed) |

*0 = the first episode after the switch already has the correct-majority hypothesis.

**Success by episode position after a switch (mean over 8 switches × 3 seeds):**

| Window | frozen_A | online_anchored | oracle_anchored | online_own | oracle_own |
|---|---:|---:|---:|---:|---:|
| episode 1 | 0.875 | 0.917 | 0.917 | 0.875 | 0.875 |
| episode 2 | 0.833 | 0.667 | 0.792 | 0.875 | 0.833 |
| episodes 3–12 | 0.800 | 0.846 | 0.871 | 0.842 | 0.867 |

**Which hypothesis the online key picks, by true regime (fraction of control steps):**

| True regime | online_anchored → A / B / C | online_own → A / B / C |
|---|---|---|
| A | 18% / 2% / **80%** | 51% / 0% / **49%** |
| B | 0% / **94%** / 6% | 1% / **79%** / 21% |
| C | 0% / 54% / 46% | 0% / 8% / **92%** |

![Experiment 7 figure](results/fig_written_stream_control.png)

### What it says

1. **The loop closes on the shifted regimes — the surprise key controls B and C well above frozen.** With no labels, online key + anchored/own writes reach **B 0.90 / C 0.87** vs frozen_A 0.81 / 0.80. Final distance on B drops 0.104 → 0.058 (anchored) / 0.063 (own), on C 0.087 → 0.065 — better than frozen_A in **every seed** on both regimes. On B/C the online controller matches or slightly beats the label oracle (B 0.90 vs 0.88; C 0.87 vs 0.88).
2. **Overall gain is small and seed-inconsistent — because regime A pays for it.** Overall 0.836 vs 0.802 frozen (+0.034; per-seed +0.10 / −0.05 / +0.05 anchored, +0.09 / −0.01 / +0.02 own). The entire loss is on A: **0.74 vs 0.81** (anchored per-seed −0.06 / −0.17 / +0.03; own −0.06 / −0.06 / −0.08). The key picks a write hypothesis on A 80% of steps (anchored: C write) or 49% (own: C write) because its one-step prediction error is lower than `P_A`'s on A (Exp 5 table) — but it controls no better (own write: final distance on A 0.112 vs 0.107 frozen, worse in every seed; anchored: 0.099 vs 0.107, better in every seed, yet thresholded success lower). The label oracle keeps `P_A` on A and gets 0.81 (identical to frozen_A on A by construction); this explains the whole online−oracle gap (overall −0.019 anchored / −0.016 own; on A −0.065 both; on B +0.019; on C ≈ 0).
3. **Recovery after a switch is within an episode.** Own writes: the surprise key picks the new regime's hypothesis after **8.2 transitions on average** (max 28; 13 scored transitions per episode) and the majority hypothesis is right from the **first episode after the switch** (mean index 0.62, max 2). Anchored writes: label-matching is again the wrong metric (Exp 5) — on B it picks the B write 94% of steps, but on C the anchored B and C writes are nearly tied (54% / 46%) and on A it prefers the anchored C write (80%). First-episode-after-switch success is 0.917 (anchored) / 0.875 (own) vs 0.917 / 0.875 for the label oracles and 0.875 for frozen_A — **no control transient beyond noise**.
4. **Prediction-optimal selection is not control-optimal selection.** The surprise key chooses the lowest one-step error hypothesis; on A that is a write, not `P_A`, and control gets slightly worse (0.74 vs 0.81) even though prediction MSE is lower. A control-aware key (select by receding-horizon planning cost or validation success, or guard the old regime) is the obvious next fix.
5. **Caveats.** Toy puck world; 3 seeds; one stream schedule (3 cycles × 12 eps/chunk), α = 0.2, one planner budget (H = 8, S = 128, 10 iters, top-16); per-regime n = 108 episodes per arm (36/seed) so seed stds are large (e.g. online A ±0.14); the success threshold 0.12 is coarse (online anchored has better final distance on A than frozen but lower thresholded success); label-key accuracy is not meaningful for anchored writes; every learned model remains far below true_sim 1.00 (planner exploitation / compounding error, Exp 6).

### Run it

```bash
../atelier/.venv/bin/python experiments/written_stream_control.py --seeds 0 1 2
../atelier/.venv/bin/python experiments/make_figure_stream_control.py
```

Outputs: `results/written_stream_control_report.json`, `results/written_stream_control_summary.csv`, `results/run_stream_control_3seeds.log`, `results/fig_written_stream_control.png`.

---

## Experiment 8 — Choosing a model for control: prediction keys, a surprise guard, and a control-outcome bandit

*Script:* `experiments/written_key_rules.py` · 3 seeds · ~15.7 min on MPS · probe: `experiments/written_key_rules_probe.py` · figure: `experiments/make_figure_key_rules.py`.
Experiment 7 closed the loop on the A→B→C stream with an online key over anchored writes chosen by one-step prediction error. It gained on B and C but lost on A (0.74 vs 0.81 frozen), so the obvious question: what should a controller key on when there are no labels?

### Method

Same stream and planner as Experiment 7: 3 cycles × (A 12 eps → B 12 → C 12), **108 episodes/seed**, 14 steps each, 3 seeds; running-cost CEM (H = 8, S = 128, 10 iters, top-16); anchored write family (`P_A`, `P_A + φM_B`, `P_A + φM_C`, λ = 3). The key rules all produce a choice among the same three hypotheses at every control step (bandit: per episode), scored causally on the stream:

- **`key_one_step`** — EWMA (α = 0.2) of each hypothesis' 1-step prediction error (Exp 7 rule, neutral zero init; ties → P_A). Per-chunk success matches Exp 7's `online_anchored` exactly, with one chunk-0 episode different: overall 0.836 both, final distance 0.069 vs 0.074.
- **`key_h8`** — EWMA of each hypothesis' **8-step rollout error** over the actions actually executed (horizon-matched to the planner); updates only at steps 9–14 of each episode; neutral init.
- **`key_guard`** — P_A by default; switch to the lowest-error write only while P_A's slow EWMA surprise (α = 0.05) exceeds its Academy-validation envelope: enter > 1.5× A-val mean 1-step error, exit < 1.1× (per seed: 0.0407 / 0.0299, 0.0352 / 0.0258, 0.0435 / 0.0319).
- **`key_bandit`** — episode-level control-outcome bandit: ε-greedy (0.15) over hypotheses with EWMA (α = 0.5) of **realised probe-space running cost** (mean squared probe-position error to goal over the 14 executed steps); the first three arms are tried first.
- Baselines: `frozen_A`, `oracle_anchored` (label key: A → P_A, B → B-write, C → C-write), `true_sim`, `random`.

### Results (3 seeds, 108 episodes/seed; mean ± std over seeds)

**Goal-reaching success and mean final distance:**

| Arm | Overall | A | B | C | Mean final dist |
|---|---:|---:|---:|---:|---:|
| frozen_A | 0.802 ± 0.023 | 0.81 ± 0.10 | 0.81 ± 0.07 | 0.80 ± 0.06 | 0.099 ± 0.007 |
| key_one_step | 0.836 ± 0.057 | 0.74 ± 0.12 | 0.90 ± 0.08 | 0.87 ± 0.06 | **0.069 ± 0.007** |
| key_h8 | **0.849 ± 0.095** | 0.78 ± 0.17 | **0.93 ± 0.03** | 0.84 ± 0.12 | 0.070 ± 0.007 |
| key_guard | 0.840 ± 0.075 | 0.74 ± 0.13 | 0.90 ± 0.08 | 0.88 ± 0.07 | 0.077 ± 0.011 |
| key_bandit | 0.840 ± 0.028 | **0.81 ± 0.08** | 0.85 ± 0.06 | 0.86 ± 0.05 | 0.078 ± 0.001 |
| oracle_anchored | 0.855 ± 0.069 | 0.81 ± 0.10 | 0.88 ± 0.06 | 0.88 ± 0.10 | 0.077 ± 0.014 |
| true_sim | 1.000 | 1.00 | 1.00 | 1.00 | 0.012 |
| random | 0.037 ± 0.019 | 0.01 | 0.04 | 0.06 | 0.478 |

**Mean final true distance by regime (lower is better):**

| Arm | A | B | C | Overall |
|---|---:|---:|---:|---:|
| frozen_A | 0.107 ± 0.031 | 0.104 ± 0.034 | 0.087 ± 0.008 | 0.099 ± 0.007 |
| key_one_step | **0.083 ± 0.024** | **0.058 ± 0.014** | 0.065 ± 0.004 | **0.069 ± 0.007** |
| key_h8 | **0.083 ± 0.020** | **0.058 ± 0.011** | 0.068 ± 0.009 | 0.070 ± 0.007 |
| key_guard | 0.107 ± 0.034 | 0.059 ± 0.013 | 0.064 ± 0.004 | 0.077 ± 0.011 |
| key_bandit | 0.090 ± 0.014 | 0.078 ± 0.018 | 0.066 ± 0.002 | 0.078 ± 0.001 |
| oracle_anchored | 0.107 ± 0.031 | 0.062 ± 0.013 | **0.062 ± 0.011** | 0.077 ± 0.014 |
| true_sim | 0.008 | 0.016 | 0.011 | 0.012 |

**What the rules actually choose, and their operating stats:**

| Rule | Overall key acc (step) | Chosen hypothesis on A / B / C (% steps) | Notes |
|---|---:|---|---|
| key_one_step | 0.47 ± 0.01 | A 1 · B 2 · C 97 / A 0 · B 94 · C 6 / A 0 · B 54 · C 46 | per-seed 0.898 / 0.787 / 0.824 |
| key_h8 | 0.39 ± 0.03 | A 23 · B 24 · C 52 / A 7 · B 55 · C 38 / A 13 · B 50 · C 37 | per-seed 0.954 / 0.769 / 0.824; switches often |
| key_guard | 0.64 ± 0.02 | A 53 · B 2 · C 46 / A 2 · B 93 · C 5 / A 2 · B 53 · C 45 | 3–7 entries/seed; **79–85% of steps in write mode** |
| key_bandit | 0.42 ± 0.07 | A 23 · B 39 · C 38 / A 11 · B 53 · C 36 / A 6 · B 44 · C 49 | explore 10–20 eps/seed; per-seed 0.870 / 0.815 / 0.833 |
| oracle_anchored | 1.00 | A 100 / B 100 / C 100 | per-seed 0.935 / 0.815 / 0.815 |

**Probe 1 — why the surprise guard leaks** (`written_key_rules_probe.py`; P_A 1-step EWMA α = 0.05):

| Seed | A-val mean 1-step P_A error | Enter threshold (1.5×) | A-val frac > enter | C-val frac > enter | B-val frac > enter | A-val frac < exit (1.1×) |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.0271 | 0.0407 | 0.109 | 0.941 | 0.987 | 0.761 |
| 1 | 0.0235 | 0.0352 | 0.071 | 0.929 | 0.975 | 0.735 |

The A-validation EWMA is heavy-tailed (seed 0 q90/q95/q99 = 0.042 / 0.059 / 0.074), so a threshold above the A mean is crossed on 7–11% of in-distribution steps while C sits above it 93–94% of the time: the envelope does not separate "A with a surprise spike" from "C".

**Probe 2 — fresh-episode control leaderboard** (24 fresh episodes per cell, seeds 0–1; success):

| Regime | Seed | P_A | anchored-B | anchored-C |
|---|---|---:|---:|---:|
| A | 0 | 0.833 | 0.833 | 0.917 |
| A | 1 | 0.708 | 0.667 | 0.792 |
| B | 0 | 0.750 | 0.875 | 0.792 |
| B | 1 | 0.708 | 0.958 | 0.833 |
| C | 0 | 0.875 | 0.917 | 0.917 |
| C | 1 | 0.792 | 0.917 | 0.833 |

On fresh episodes the anchored writes beat P_A everywhere (mean over seeds 0–1: A anchored-C 0.854 vs 0.771; B anchored-B 0.917 vs 0.729; C anchored-B 0.917 vs 0.834). The A-chunk deficit of Exp 7/8 came from those specific episodes: on seed 1's A-chunk episodes anchored-C scored 21/36 vs 27/36 for P_A. Best-per-regime success would average ≈ 0.89, above the label oracle's 0.855 — but no label-free rule knows that.

![Experiment 8 figure](results/fig_written_key_rules.png)

### What it says

1. **No selection rule fixes the stream; all four rules cluster just above frozen_A and below the label oracle.** Overall success 0.836–0.849 vs frozen 0.802 and oracle 0.855 (true_sim 1.00); spread ≤ 0.013, well inside seed noise (per-seed std 0.03–0.10). The oracle itself is only +0.053 over frozen.
2. **Each rule has its own failure mode.** One-step surprise: strong B/C (0.90 / 0.87), weak A (0.74, −0.065 vs frozen; per-seed −0.08 / −0.14 / +0.03). Horizon-matched 8-step: best mean (0.849) and best B (0.93), but seed-0 driven (0.954 / 0.769 / 0.824) and weaker on C (0.84, dist 0.068 vs 0.065). Guard: leaks (see probe 1), spends 79–85% of steps in write mode, A stays 0.74, distance 0.077. Control-outcome bandit: the only rule that lifts A thresholded success to 0.81 (= frozen / oracle) — control-aware selection works where it was designed to — but exploration (10–20 episodes/seed) and noisy episode costs cost it on B (0.85 vs 0.90, distance 0.078 vs 0.058); overall 0.840 ± 0.028, the most consistent rule.
3. **The metrics disagree, so “best” depends on the scoreboard.** By success: oracle 0.855 > keys 0.836–0.849 > frozen 0.802. By mean final distance: one-step 0.069 and 8-step 0.070 beat the oracle 0.077 and frozen 0.099 — one-step even has better A distance than frozen (0.083 vs 0.107) while its A thresholded success is lower (0.74 vs 0.81). The 0.12 success threshold is coarse; report distances with success.
4. **The hypotheses, not the key, are the ceiling.** On fresh episodes anchored writes beat P_A on every regime (probe 2), and the per-regime best arm would average ≈ 0.89 — yet every causal rule is stuck around 0.84 because prediction error, P_A-surprise envelopes and single-episode costs are all noisy proxies for "which model controls best here". Exp 7's "A penalty" is episode-sample specific, not a stable property of the writes.
5. **Caveats.** Toy puck world; 3 seeds; one stream (3 × 12 eps/chunk), α = 0.2, one planner budget (H = 8, S = 128, 10 iters, top-16); anchored write family only; guard thresholds (1.5× / 1.1×) and bandit hyperparameters (ε = 0.15, EWMA α = 0.5 on probe running cost) were fixed a priori, not tuned; per-regime n = 108 episodes/arm (36/seed) so seed stds are large; all rules remain far below true_sim 1.00 (planner exploitation / compounding error, Exp 6).

### Run it

```bash
../atelier/.venv/bin/python experiments/written_key_rules.py --seeds 0 1 2
../atelier/.venv/bin/python experiments/written_key_rules_probe.py
../atelier/.venv/bin/python experiments/make_figure_key_rules.py
```

Outputs: `results/written_key_rules_report.json`, `results/written_key_rules_summary.csv`, `results/written_key_rules_probe.log`, `results/run_key_rules_3seeds.log`, `results/fig_written_key_rules.png`.

---

## Experiment 9 — An ensemble of written hands, and pessimism in the planner

*Scripts:* `experiments/written_ensemble.py` · 3 seeds · ~16.8 min on MPS · probe: `experiments/written_ensemble_probe.py` · figure: `experiments/make_figure_ensemble.py`.
Experiment 6 left the **H = 12 gap**: every learned model plateaus at ~0.84 (B) and 0.57–0.63 (A) while true_sim reaches 1.00, even the joint oracle whose 12-step rollouts are twice as accurate as the written model's. Diagnosis: CEM exploits model error over a 12-step lookahead. Can an ensemble of closed-form writes — and a pessimistic cost — stop that?

### Method

- **Ensemble of K = 3 written hands.** Same protocol as Exp 5/6 anchored writes (features = standardized `[z_{t−1}, z_t, a_t]` + 2048 tanh units + 1; ridge on B + A residuals, λ = 3), but three independent tanh feature draws (seeds **777**, 778, 779; seed 777 = Exp 6's single write, max |ΔM| = 0). Validation residual MSE per member ≈ 0.0385 (seed 0), 0.0355–0.0357 (seed 1), 0.0391–0.0393 (seed 2).
- **Pessimistic planning.** Each CEM candidate action sequence is rolled out by every member on its **own** latent trajectory; member k's running goal cost is `C_k` (sum over H steps of squared probe-position error to the goal). The planner minimises `mean_k C_k + β · std_k C_k`: **β = 0** = ensemble-mean cost, **β = 1** = one-sigma pessimism. 14 control steps, 30 episodes/regime/seed, 3 seeds, same episodes and CEM noise as Exp 6; running-cost CEM H = 12, S = 128, 10 iters, top-16.
- **Arms:** `written_single` (member 0 / Exp 6 write), `ens_b0`, `ens_b1`, `frozen_A`, `joint_oracle`, `true_sim`, `random`.
- **Probe** (seed 0, 12 fresh episodes, indices 200–211, CEM rng 7200+): β ∈ {0, 0.5, 1, 2, 4} vs single and true_sim.

### Results

**Predictive diagnostics — open-loop rollout latent MSE on held-out test episodes (mean over 3 seeds):**

| Model | A h1 | A h4 | A h8 | A h12 | A h16 | B h1 | B h4 | B h8 | B h12 | B h16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen_A | 0.012 | 0.335 | 1.224 | 1.368 | 1.657 | 0.080 | 1.008 | 1.605 | 1.716 | 1.760 |
| written_single | 0.012 | 0.245 | 0.903 | 1.433 | 1.615 | 0.042 | 0.470 | 0.970 | 1.235 | 1.351 |
| **ensemble mean (K = 3)** | **0.010** | **0.208** | **0.660** | **0.926** | **1.166** | **0.039** | **0.436** | **0.838** | **1.147** | **1.181** |
| joint_oracle | 0.008 | 0.168 | 0.538 | 0.881 | 1.168 | 0.016 | 0.208 | 0.453 | 0.611 | 0.701 |

Member disagreement (std of the 3 one-step latent predictions, teacher-forced): A 0.048 → 0.057 across h1→h12; B 0.056 → 0.072.

**CEM goal-reaching at H = 12, running cost (30 episodes/regime × 3 seeds; mean ± std over seeds):**

| Arm | A success | A final dist | B success | B final dist |
|---|---:|---:|---:|---:|
| frozen_A | 0.611 ± 0.102 | 0.122 ± 0.011 | 0.789 ± 0.096 | 0.097 ± 0.018 |
| written_single | 0.633 ± 0.033 | 0.095 ± 0.010 | 0.844 ± 0.102 | **0.070 ± 0.019** |
| **ens_b0** (mean cost) | **0.711 ± 0.139** | **0.094 ± 0.019** | 0.867 ± 0.033 | **0.069 ± 0.010** |
| **ens_b1** (β = 1) | 0.644 ± 0.084 | 0.104 ± 0.011 | **0.878 ± 0.019** | 0.079 ± 0.012 |
| joint_oracle | 0.567 ± 0.088 | 0.118 ± 0.024 | 0.844 ± 0.051 | 0.073 ± 0.002 |
| true_sim | 1.000 | 0.014 ± 0.001 | 1.000 | 0.019 ± 0.001 |
| random | 0.011 ± 0.019 | 0.464 ± 0.042 | 0.044 ± 0.019 | 0.453 ± 0.045 |

Per-seed success: `ens_b0` A = 0.87 / 0.60 / 0.67 (single 0.67 / 0.63 / 0.60); `ens_b1` B = 0.90 / 0.87 / 0.87 (single 0.87 / 0.93 / 0.73). Paired deltas vs single: A ens_b0 +0.20 / −0.03 / +0.07; B ens_b0 +0.03 / −0.07 / +0.10; B ens_b1 +0.03 / −0.07 / +0.13.

**Probe — β sweep on 12 fresh episodes (seed 0, H = 12):**

| Planner | A success | A dist | B success | B dist |
|---|---:|---:|---:|---:|
| written_single | 0.833 | 0.075 | 1.000 | 0.055 |
| ensemble β = 0 | 0.667 | 0.077 | 0.833 | 0.063 |
| ensemble β = 0.5 | 0.750 | 0.084 | 0.833 | 0.068 |
| ensemble β = 1 | 0.667 | 0.086 | 0.917 | 0.068 |
| ensemble β = 2 | 0.500 | 0.112 | 0.833 | 0.066 |
| ensemble β = 4 | 0.583 | 0.116 | 0.750 | 0.094 |
| true_sim | 1.000 | 0.014 | 1.000 | 0.024 |

![Experiment 9 figure](results/fig_written_ensemble.png)

### What it says

1. **Ensembling written hands improves prediction — clearly.** 12-step rollout MSE: A **1.433 → 0.926** (better than frozen 1.368, close to the oracle 0.881), B **1.235 → 1.147** (frozen 1.716, oracle 0.611). Gains begin at h4–h8 (A h8 0.903 → 0.660; B h8 0.970 → 0.838) and persist at h16 (A 1.615 → 1.166; B 1.351 → 1.181). All from three closed-form ridge fits, zero epochs.
2. **Planning gains are modest and seed-dependent.** H = 12 success: `ens_b0` A **0.711 ± 0.139** vs single 0.633 ± 0.033 (+0.078; per-seed +0.20 / −0.03 / +0.07); `ens_b1` B **0.878 ± 0.019** vs single 0.844 ± 0.102 (+0.033; +0.03 / −0.07 / +0.13), `ens_b0` B 0.867 ± 0.033. Final distance barely moves (A 0.094 vs 0.095; B 0.069 vs 0.070; `ens_b1` B 0.079). On the 12 fresh probe episodes the single write is as good or better (small n).
3. **Pessimism barely helps; large β hurts.** β = 1 vs β = 0: A −0.067 (0.644 vs 0.711), B +0.011 (0.878 vs 0.867, tighter seed spread 0.019 vs 0.033). Probe: β = 2 / 4 degrade both regimes (A 0.50 / 0.58; B 0.83 / 0.75). The uncalibrated 3-member cost std is not a reliable exploitation brake.
4. **The H = 12 gap stays open — and the rollout–control inversion sharpens.** Best learned model still ~0.88 (B) / ~0.71 (A) vs true_sim 1.00. The 3-write ensemble controls better than the 60-epoch joint oracle on average (A 0.71 vs 0.57; B 0.88 vs 0.84) while its 12-step rollouts are far worse (B 1.147 vs 0.611; A 0.926 vs 0.881). Also note Exp 6's H = 8 single write already reached 0.90 B / 0.76 A — better than any H = 12 model here. Rollout MSE alone does not determine long-horizon control; planner exploitation remains the wall.
5. **Caveats.** Toy puck world; 3 seeds; 30 episodes/regime (n = 90/arm/regime); K = 3 with distinct feature draws only (no bootstrap / data diversity); λ fixed at 3 (Exp 5 protocol); β ∈ {0, 1} in the main run; probe is seed 0, 12 episodes; H = 8 not re-run for the ensemble; per-seed stds are large.

### Run it

```bash
../atelier/.venv/bin/python experiments/written_ensemble.py --seeds 0 1 2 --horizons 12 --episodes 30 --betas 0 1 --include-baselines
../atelier/.venv/bin/python experiments/written_ensemble_probe.py
../atelier/.venv/bin/python experiments/make_figure_ensemble.py
```

Outputs: `results/written_ensemble_report.json`, `results/written_ensemble_summary.csv`, `results/written_ensemble_probe.log`, `results/run_ensemble_3seeds.log`, `results/fig_written_ensemble.png`.

---

## Pre-10A — pre-registered control audit + optimism-gap diagnosis (5 seeds × 64 fresh episodes)

*Pre-registration:* [`experiments/prereg_control_audit.md`](experiments/prereg_control_audit.md) (committed `fe8dda1`, **before any test-pool run**) · *Code:* `experiments/written_control_audit.py` · *Probe:* `experiments/control_audit_probe.py` · *Figure:* `experiments/make_figure_control_audit.py` · 5 seeds (0–4), **64 fresh test episodes per regime per seed** (pool indices 1000–1063; 320 episodes/arm/regime), H = 8 and H = 12 at the same CEM budget (S = 128, 10 iters, top-16, running stage cost), CPU.

**Primary endpoint = mean final true distance to goal** (pre-registered; lower is better); success @ 0.12 secondary. Cells below are means over 5 seeds (per-seed std and raw aggregates in `results/control_audit_report.json` / `_summary.csv`). Paired deltas are per-seed and per-episode paired; 95% bootstrap CIs (10,000 resamples).

### Results — primary and secondary endpoints

| Arm | H=8 · A dist (succ) | H=8 · B dist (succ) | H=12 · A dist (succ) | H=12 · B dist (succ) |
|---|---:|---:|---:|---:|
| frozen_A | 0.1037 (0.747) | 0.0953 (0.819) | 0.1101 (0.659) | 0.0948 (0.803) |
| own (B-only write) | 0.1037 (0.747) | 0.0535 (0.934) | 0.1101 (0.659) | 0.0669 (0.869) |
| **anchored (B+A write)** | **0.0715 (0.834)** | **0.0542 (0.931)** | **0.0880 (0.766)** | **0.0661 (0.859)** |
| naive_B_1pass | 0.1105 (0.609) | 0.0924 (0.744) | 0.1285 (0.412) | 0.1133 (0.575) |
| naive_B_12ep | 0.0959 (0.684) | 0.0639 (0.884) | 0.1155 (0.550) | 0.0748 (0.841) |
| joint_unkeyed | 0.0762 (0.812) | 0.0591 (0.881) | 0.0901 (0.731) | 0.0702 (0.831) |
| joint_oracle (label key) | 0.0737 (0.822) | 0.0637 (0.875) | 0.0887 (0.734) | 0.0711 (0.825) |
| adapter_B (Adam, matched) | 0.1037 (0.747) | 0.0829 (0.787) | 0.1101 (0.659) | 0.0961 (0.716) |
| adapter_BA (Adam, matched) | 0.0865 (0.766) | 0.0730 (0.859) | 0.1075 (0.628) | 0.0832 (0.800) |
| true_sim | 0.0077 (1.000) | 0.0139 (1.000) | 0.0142 (1.000) | 0.0214 (1.000) |
| random | 0.4918 (0.022) | 0.4938 (0.028) | 0.4918 (0.022) | 0.4938 (0.028) |
| *oracle: val_best* | 0.0715 (0.834) | 0.0546 (0.931) | 0.0880 (0.766) | 0.0644 (0.887) |
| *oracle: hindsight_regime* | 0.0715 (0.834) | 0.0535 (0.934) | 0.0880 (0.766) | 0.0661 (0.859) |
| *oracle: hindsight_episode* | 0.0563 (0.938) | 0.0364 (0.997) | 0.0696 (0.909) | 0.0421 (0.991) |

Oracles over the write-family hypotheses `{frozen_A, own, anchored}` (see prereg for definitions): `val_best` chooses on the validation pool (anchored 5/5 seeds on A; anchored on seeds 0–1 and own on seeds 2–4 on B), `hindsight_regime` is the post-hoc test-best hypothesis per regime, `hindsight_episode` is the per-episode best of the three (post-hoc descriptive upper bound). `joint_oracle` is the label-key oracle.

**Paired deltas — primary mean final distance (negative = first arm better); success deltas for context:**

| H | Regime | Comparison | Δ mean dist | 95% CI (seeds) | 95% CI (episodes) | Δ success [CI seeds] |
|---|---|---|---|---:|---:|---:|
| 8 | B | anchored − frozen_A | −0.0411 | [−0.0520, −0.0299] | [−0.0539, −0.0294] | +0.113 [+0.047, +0.169] |
| 8 | B | own − frozen_A | −0.0418 | [−0.0542, −0.0269] | [−0.0548, −0.0302] | +0.116 [+0.022, +0.178] |
| 8 | B | anchored − naive_B_1pass | −0.0382 | [−0.0449, −0.0308] | [−0.0454, −0.0312] | +0.188 [+0.103, +0.266] |
| 8 | B | anchored − naive_B_12ep | −0.0097 | [−0.0138, −0.0055] | [−0.0145, −0.0048] | +0.047 [+0.019, +0.081] |
| 8 | B | anchored − adapter_BA | −0.0188 | [−0.0265, −0.0079] | [−0.0266, −0.0120] | +0.072 [+0.009, +0.134] |
| 8 | B | own − adapter_B | −0.0293 | [−0.0386, −0.0204] | [−0.0354, −0.0234] | +0.147 [+0.066, +0.228] |
| 8 | B | anchored − joint_oracle | −0.0095 | [−0.0160, −0.0030] | [−0.0155, −0.0035] | +0.056 [+0.025, +0.081] |
| 8 | A | anchored − frozen_A | −0.0322 | [−0.0416, −0.0229] | [−0.0439, −0.0215] | +0.087 [+0.009, +0.150] |
| 8 | A | anchored − naive_B_1pass | −0.0390 | [−0.0430, −0.0334] | [−0.0457, −0.0323] | +0.225 [+0.184, +0.266] |
| 8 | A | anchored − naive_B_12ep | −0.0244 | [−0.0309, −0.0188] | [−0.0304, −0.0186] | +0.150 [+0.087, +0.194] |
| 8 | A | anchored − joint_oracle | −0.0022 | [−0.0047, +0.0011] | [−0.0090, +0.0045] | +0.013 [−0.037, +0.062] |
| 12 | B | anchored − frozen_A | −0.0287 | [−0.0429, −0.0185] | [−0.0397, −0.0184] | +0.056 [+0.013, +0.100] |
| 12 | B | anchored − naive_B_1pass | −0.0472 | [−0.0558, −0.0374] | [−0.0546, −0.0401] | +0.284 [+0.206, +0.350] |
| 12 | B | anchored − naive_B_12ep | −0.0087 | [−0.0139, −0.0035] | [−0.0146, −0.0027] | +0.019 [−0.019, +0.062] |
| 12 | B | anchored − adapter_BA | −0.0171 | [−0.0269, −0.0076] | [−0.0251, −0.0095] | +0.059 [+0.022, +0.097] |
| 12 | B | anchored − joint_oracle | −0.0050 | [−0.0162, +0.0029] | [−0.0117, +0.0016] | +0.034 [−0.037, +0.131] |
| 12 | A | anchored − frozen_A | −0.0220 | [−0.0286, −0.0124] | [−0.0324, −0.0122] | +0.106 [+0.016, +0.181] |
| 12 | A | anchored − naive_B_12ep | −0.0275 | [−0.0399, −0.0150] | [−0.0347, −0.0203] | +0.216 [+0.113, +0.322] |
| 12 | A | anchored − joint_oracle | −0.0007 | [−0.0106, +0.0085] | [−0.0081, +0.0067] | +0.031 [−0.044, +0.106] |

**Pre-registered decision:** the mechanism criterion (anchored beats frozen_A **and** naive_B_1pass on B at H = 8 on mean final distance with CI excluding 0 and |Δ| ≥ 0.010; true_sim ≈ 1.00; checked at H = 12 too) is **met** (−0.0411 vs frozen, −0.0382 vs 1-pass, both CIs far from 0; H = 12 −0.0287 / −0.0472). The pre-registered seed-extension rule (CI includes 0 while point estimate ≥ smallest effect) was **not triggered**, so no seeds 5–9 were added. Differences of −0.0097 / −0.0087 (vs 12-epoch SGD on B) and −0.0095 (vs joint_oracle on B, H = 8) are below the declared 0.010 smallest effect and are reported as "below smallest effect" even though some CIs exclude zero.

### Optimism gap — realised minus predicted plan cost (positive = planner optimistic)

At every step, the chosen CEM plan (elite-mean H-step action sequence) was rolled out open-loop under the true simulator (`C_real_plan`) and compared with the model's own predicted running cost (`C_pred`); `true_sim` has gap 0 by construction.

| Arm | H=8 · A | H=8 · B | H=12 · A | H=12 · B |
|---|---:|---:|---:|---:|
| frozen_A | 0.181 | 0.263 | 0.330 | 0.491 |
| own | 0.181 | 0.083 | 0.330 | 0.201 |
| anchored | 0.131 | 0.097 | 0.237 | 0.214 |
| naive_B_1pass | 0.210 | 0.215 | 0.366 | 0.424 |
| naive_B_12ep | 0.217 | 0.107 | 0.375 | 0.208 |
| joint_unkeyed | 0.146 | 0.095 | 0.265 | 0.218 |
| joint_oracle | 0.096 | 0.199 | 0.186 | 0.375 |
| adapter_B | 0.181 | 0.205 | 0.330 | 0.427 |
| adapter_BA | 0.178 | 0.194 | 0.350 | 0.412 |
| true_sim | 0.000 | 0.000 | 0.000 | 0.000 |

- **Every learned arm is optimistic** (87–97% of steps have `C_real_plan > C_pred`); gap grows from H = 8 to H = 12 for every arm, and is larger on failed episodes than on successful ones (e.g. anchored B H = 12: 0.284 vs 0.202; frozen_A B H = 12: 0.707 vs 0.438; own B H = 8: 0.124 vs 0.080).
- **Where along the horizon the plan fails** (H = 12, regime B, per-step squared goal distance, averages over steps/seeds): anchored predicted 0.034 → 0.004 (steps 5–7) → 0.018 (step 12), while realised is 0.015 (step 3) → 0.026 (step 7) → 0.038 (step 9) → 0.052 (step 12). Frozen_A predicts 0.011 at step 12 and realises 0.087. Plans look excellent mid-horizon and fail late.
- **Closed-loop gap** (`C_real_actual − C_pred`, actual next-H trajectory cost): much smaller — for the writes on B it is ≈ 0 or negative (own −0.001 at H = 8, anchored −0.007; H = 12 −0.033 / −0.048) because re-planning recovers; for frozen_A B it is +0.115 (H = 8) / +0.125 (H = 12), adapters +0.03–0.06, joint_oracle +0.017 (H = 8) / +0.055 (H = 12).

### Probe (validation pool, seed 0 — exploratory)

- **Horizon sweep, anchored write (12 validation episodes 300–311):** success 0.83–0.92 across H = 2…12 on A/B with mean final distance 0.037–0.058; the optimism gap grows monotonically with horizon — A: 0.018 (H2) → 0.043 (H4) → 0.074 (H6) → 0.117 (H8) → 0.166 (H10) → 0.181 (H12); B: 0.002 → 0.024 → 0.046 → 0.108 → 0.192 → 0.242. `true_sim` gap 0.000 at every H (success 1.00).
- **Additive-noise probe:** CEM on the true simulator with i.i.d. Gaussian position noise σ on the planner's predicted positions (σ = 0, 0.02, 0.05, 0.1, 0.2) stays at success 1.00 and makes the planner **pessimistic** in cost space (predicted cost inflated by ≈ 2σ² per step; gap negative, −0.63/−0.95 at σ = 0.2 for H = 8/12). Generic additive noise does not reproduce planner optimism — the gap comes from **structured, state-dependent model error**.

### Memory, compute and the gradient adapter

- **Read state `M`:** 2115 × 32 × 4 B = **270,720 B** (264 KB). **Write state `A = ΦᵀΦ`:** 2115² × 4 B = **17.9 MB float32** (per write; the anchored write also retains the A-regime rows/statistics). Features: 66 standardized inputs → 2048 tanh units + bias; 66×2048 feature matmul per prediction. Writes are recompiled from the record in one solve (`M = solve(A + λI, B)`); λ = 3 (own and anchored) and γ (own 0.75, anchored 0.75–1.0) chosen on validation only.
- **Wall-clock per episode** (64-episode cells, CPU 2 threads/process, 5 seeds in parallel): anchored 1.06 s, own 0.65 s, adapter_B / adapter_BA 0.63 / 1.03 s, frozen_A and SGD/joint predictors 0.20 s, true_sim 0.03 s. Model build (Academy on CPU + encodings + all baselines) ≈ 50–60 s per seed.
- **Matched-parameter Adam adapters (`adapter_B`, `adapter_BA`):** same 67,680-parameter linear residual head on the same tanh features and same rows, trained by Adam (12 epochs, batch 256, lr chosen on validation). They **underfit**: validation one-step residual MSE 0.077–0.085 (B) / 0.055–0.057 (BA) vs ridge 0.046–0.050 / 0.037–0.038; control final distances 0.083 (B H = 8) / 0.073 (BA) vs anchored 0.054. A post-hoc diagnostic (`results/control_audit_adapter_probe.log`, seed 0, MPS) shows Adam is still far from the ridge optimum after 12 epochs (val MSE 0.081 vs ridge 0.048); even 400 epochs reach 0.054 and 21–32% parameter distance at lr 1e-3/3e-3. So this arm measures a **compute-limited gradient fit**, not the best achievable gradient adapter — it does not by itself show closed-form beats gradient descent.

![Pre-10A figure](results/fig_control_audit.png)

### What it says

1. **The pre-registered mechanism check passes, cleanly, at 5 seeds × 64 fresh episodes.** On the shifted dynamics B, the anchored write beats `frozen_A` by **−0.0411** mean final distance at H = 8 (−0.0287 at H = 12) and 1-pass SGD by **−0.0382** (−0.0472 at H = 12), with seed- and episode-level 95% CIs excluding 0; success +0.113 / +0.056 vs frozen. On the old regime A it also beats `frozen_A` (−0.0322 at H = 8, −0.0220 at H = 12) and 1-pass SGD; `own` is the pure B-only mechanism (identical to `frozen_A` on A by construction) and ties `anchored` on B (H = 8 Δ = +0.0007, CI spans 0; H = 12 −0.0008, spans 0). `true_sim` stays 1.00.
2. **Against the other baselines.** `anchored` beats 12-epoch SGD decisively on A (−0.0244 H = 8, −0.0275 H = 12; success +0.150 / +0.216) and is **slightly better but below the 0.010 smallest effect on B** (−0.0097 / −0.0087; success +0.047 / +0.019). It **ties or beats the 60-epoch label-key oracle `joint_oracle`**: on A Δ −0.0022 (H = 8) / −0.0007 (H = 12), both CIs span 0; on B −0.0095 (H = 8, CI excludes 0 but below 0.010) / −0.0050 (H = 12, CI spans 0). `joint_oracle`'s A distance (0.0737 / 0.0887) is far better than frozen_A's — label-conditioning on A+B improves A control too.
3. **Against the write-family oracles.** `val_best` selects `anchored` on A for all 5 seeds and `anchored`/`own` on B, and its test result equals `anchored`'s; per-episode hindsight over `{frozen_A, own, anchored}` reaches 0.0563 / 0.0364 (H = 8 A/B) and 0.0696 / 0.0421 (H = 12) with success 0.91–0.997 — so even a perfect selector among the three write-family hypotheses leaves a gap to `true_sim` (0.008–0.021; 1.00). The hypotheses, not the key, remain the ceiling.
4. **Planner exploitation is now measured, not assumed.** Every learned model shows a positive optimism gap on its own chosen plans (0.08–0.49), growing with H and larger on failed episodes; the gap profile is late-horizon (plans look near-perfect mid-horizon and drift late); additive i.i.d. prediction noise does not reproduce it. The best model (`anchored`) has one of the smallest gaps but still 0.21 on B at H = 12 — and its closed-loop gap is ≈ 0, so re-planning neutralises much of the per-plan optimism.
5. **The matched gradient adapter underfits** (12-epoch Adam, val MSE ~1.6× ridge, worse control); the diagnostic shows slow convergence, so the gradient-baseline comparison is only against a compute-limited Adam fit, not the best gradient solution for the same linear head.
6. **Caveats.** Single affine puck, 32×32 greyscale, frozen encoder; 5 seeds; 64 fresh test episodes per regime (320 total); λ/γ/lr chosen on validation pools; H = 8 and 12 only; the optimism-gap metric is plan open-loop cost vs predicted cost (closed-loop gap is reported too and is smaller); adapter hyperparameters fixed by prereg (12 epochs, lr ∈ {1e-3, 3e-3}); `own` is by construction identical to frozen_A on A so its A rows are not independent evidence.

### Run it

```bash
# one process per seed (parallel, CPU; ~22–30 min wall clock for 5 seeds)
for sd in 0 1 2 3 4; do
  ../atelier/.venv/bin/python experiments/written_control_audit.py --seeds $sd --pool test --episodes 64 \
      --results results/control_audit --threads 2 > results/control_audit/seed${sd}.log 2>&1 &
done; wait
../atelier/.venv/bin/python experiments/written_control_audit.py --merge --results results/control_audit --out-dir results
../atelier/.venv/bin/python experiments/control_audit_probe.py
../atelier/.venv/bin/python experiments/make_figure_control_audit.py
```

Outputs: `results/control_audit_report.json` (aggregates, oracles, paired stats, optimism gap, per-seed metadata), `results/control_audit_summary.csv`, `results/run_control_audit.log`, `results/control_audit_probe.log`, `results/control_audit_adapter_probe.log`, `results/fig_control_audit.png` (per-seed raw JSONs and logs in `results/control_audit/`, gitignored).

---

## The bet (as it was stated before the run)

> **The Written Hand.** After the Academy the Eye and the Slow Hand S are frozen. Learning a room is a closed-form associative write of the residual `r = L − S(e)` into a fast matrix `M`, one pass, zero epochs, zero replay; `z = S(e) + M φ(e)`. **Bar (post Step 9/11):** match or beat **0.59 MB mixup prototypes (0.0133)** and **0.14 MB k-center+mixup (0.0140)** at ≤ bytes, 5 seeds; falsifier: low-rank `M` up to r=64 can't match.
>
> **Verdict: falsified as a learning mechanism on this benchmark** — bar met only against mixup_320 by rank-8 edge (0.0131 vs 0.0133, 16 KB, 5/5) but **not against the do-nothing slow hand (0.0128)**; learning of the newest culture fails (0.0096 vs 0.0079).

---

## What's next for Atelier W

Done: Experiments 1–9 (frozen at `exp9-frozen`); Phase 0 consolidation (package, golden tests, `reproduce.py`, fixed pools); **Pre-10A pre-registered control audit** (5 seeds × 64 fresh test episodes/regime: anchored write beats `frozen_A` on B by −0.041 H = 8 / −0.029 H = 12 mean final distance with CIs excluding 0, beats 1-pass SGD, ties 12-epoch SGD and the label oracle within the 0.010 smallest-effect rule, true_sim 1.00; optimism gap 0.10–0.49 measured and grows with H).

1. **Fix the Studio's scoreboard.** Add `slow_hand_only` to every retention table; report all-domain and newest-room MSE next to the old-domain “gap avoided”. (Mainline debt from Exp 1, still open.)
2. **Pre-10B — planner-gap repair.** Now that the optimism gap is measured (plan open-loop cost vs predicted: 0.10–0.49 on B, growing with H, larger on failures), test on the same pre-registered harness: a **diverse, calibrated ensemble** (own + anchored + trained predictor + bootstrap members; variance calibrated on validation) with **risk-averse CEM** (min-over-members / CVaR), trust-region / action-smoothness regularisation, or a truncated effective horizon; report optimism gap and primary mean final distance before/after. Keep the negative if it stays negative.
3. **Experiment 10 — scale up out of the toy (the reviewer's main directive):** 64×64 RGB, two bodies (agent + passive body), nonlinear dynamics (speed-dependent drag, restitution, disc–disc collisions), ≥1,000 train / 150 val / 150 test episodes, d = 256 encoder + 512-wide predictor (~1.5M params), cached latents, pre-registered primary = mean final distance; arms own/anchored writes + γ, 1-pass/12-epoch SGD, joint unkeyed/oracle, matched adapter, oracles, true_sim; **visual-shift boundary test** (dynamics A, appearance changed; latent write should fail, encoder adaptation should help).
4. **Then the action rung (U4).** INTACT-style intent→action law over an archived goal latent; CEM as verifier only.

## Links

- **Studio mainline:** [github.com/d4vid-le/atelier](https://github.com/d4vid-le/atelier) · [3D page](https://d4vid-le.github.io/atelier/) · `../atelier/` locally
- **Studio evidence cited here:** `results/canvas` (Step 6), `results/lean` (Step 9), `results/gaze` (Step 11) in `../atelier/`.
- **This page:** [`docs/index.html`](docs/index.html) — live at **https://d4vid-le.github.io/atelier-w/** (serve locally via HTTP; it uses ES modules).

*Atelier W is a research branch; the Studio's MITNC-1.0 license governs the parent project.*
