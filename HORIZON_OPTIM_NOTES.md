# Optimizing weight-tied spherical world models: horizons, curvature, and the lost weight-norm schedule

Status: CPU toy, d = 16, K = 16, 3–5 seeds. The mechanism is replicated; nothing has been tested at scale.
Code: `scripts/horizon_lib.py`, `cpu_horizon_conflict.py`, `cpu_horizon_train.py {balance,weights}`,
`cpu_horizon_speed.py`, `cpu_horizon_retract.py`, `cpu_horizon_mechanism.py`, `cpu_horizon_schedule.py`. Results: `results/cpu_horizon_*.json`.

**Setup.** Teacher `y_{k+1} = normalize(tanh(c·A y_k))`, with A = orthogonal + 0.3·noise. Student
`h_{k+1} = normalize(W h_k)`, which is weight-tied and scale-invariant in W. Loss `Σ_k w_k L_k`, with
`L_k = ½‖h_k − y_k‖²`. Regimes: c = 1 is near-realizable; c = 2.5 is misspecified. Manual backprop
was checked by finite differences (relative error 1e-9).

## What was tested and what survived

| Hypothesis | Result |
|---|---|
| H1: per-horizon gradients conflict, so the summed step goes uphill on some horizons | **Weak.** Per-horizon gradients are nearly orthogonal (cos(G₁, G₁₆) ≈ 0–0.25). Full-batch SGD and Muon steps ascend 12–50% of horizons early (t ≤ 100) and 0% afterwards. Averaged over checkpoints: SGD 7.6%, Muon 11.4% |
| H3: horizon-balanced updates help (equal-angle over horizons; max-min floor, MGDA-style) | **Killed.** All objectives are within about 5% on final rollout error. No gain from balancing |
| Weighting invariance (diffusion-ELBO analogue): every positive weighting shares the minimizer when realizable | **Holds approximately.** At c = 1 all objectives end at 0.0049–0.0057 |
| Under misspecification, multi-step losses beat the 1-step loss at long horizons | Yes, modestly. At k = 32 (2× the training horizon): uniform 0.27–0.28 vs 1-step 0.33–0.35 (±0.05), 5 seeds |
| Curvature of L_k grows like k² (because of Wᵏ) | **Confirmed.** Slope k^1.9–2.2; gradient norm only grows like k^0.5–0.6 |
| Curvature-equalizing weights w_k ∝ 1/k² fix Adam's fragility on the uniform loss | **Yes.** Adam + uniform is non-monotone in LR with large seed variance (0.107 ± 0.095 at lr 0.1; best 0.016). Adam + 1/k² is flat at 0.0048–0.0050 across a 30× LR range. Final accuracy is unchanged within noise |
| Muon is LR-robust because it equalizes horizons spectrally | **Mostly no.** The k = 16 / k = 1 relative-descent ratio is 2.4 for Muon vs 3.1 for SGD, which is too small to explain it |
| Muon is LR-robust because of weight normalization's implicit angular schedule (Salimans & Kingma 2016) | **Confirmed, and replicated by transplant.** See below |

## The mechanism: retraction throws away the weight-norm schedule

For a scale-invariant layer the effective angular step is `a_t = ‖ΔW‖/‖W_t‖ = lr·√D/‖W_t‖` for
Muon. Without retraction, ‖W‖ grows roughly linearly in the learning rate. At step 250 it is
9.4 / 31.8 / 99.7 / 353 for lr = 0.03 / 0.1 / 0.3 / 1, so `a_t ≈ 0.012` at every lr. **The learning rate
drops out:** the model sets its own angular schedule, a large early step decaying like a₀/(1+t/τ) with
τ ≈ 900–1500.

nGPT-style retraction (‖W‖ fixed every step) removes this:

| Muon, c = 1, uniform loss | step 250 | step 2000 |
|---|---|---|
| free (no retraction), lr = 0.3 | 0.0069 | 0.0055 |
| **retracted + transplanted angular schedule** | **0.0067** | **0.0054** |
| retracted, constant lr = 0.003 / 0.01 / 0.03 | 0.775 / 0.254 / 0.017 | 0.0074 / 0.0062 / 0.0175 |
| retracted, lr range 0.03 → 1 at step 250 | 0.016 → 0.58 | — |

The transplant matches the free run in all 4 (objective × regime) cells to within 3%.
No constant angular LR gets both early speed and a low late floor. Under retraction, the 1/k²
weighting still widens the stable LR range by about 2–4×, because it neutralizes the k² curvature that
sets the late angular-step ceiling.

## Reading

- **Known:** the mechanism itself, auto rate-tuning of scale-invariant weights (Salimans & Kingma 2016;
  van Laarhoven 2017; Hoffer et al. 2018; Arora et al. 2019; Kosson et al. rotational equilibrium).
- **New, at toy scale:**
  1. In weight-tied rollouts, horizon k contributes curvature ∝ k². The uniform multi-step loss is
     therefore ill-conditioned across horizons, and w_k ∝ 1/k² is the curvature-equalizing weighting.
  2. Under Muon on a scale-invariant layer, ‖W‖ grows ∝ lr, which makes the angular schedule exactly
     LR-independent.
  3. For nGPT-style (retracted) world models, the missing ingredient is an explicit decaying angular
     schedule. The one to copy is the implicit one, which we measured.
- **Not shown:** any final-accuracy gain. At c = 2.5 every reasonable schedule ends at 0.083–0.085.
  The wins are speed and LR robustness. Toy dimension; one dynamics family.

## Pre-registered predictions for the real predictor (GPU)

1. The nGPT-retracted gated-spherical predictor is markedly more LR-sensitive than the same model
   without weight retraction (keep the normalize in the forward pass, drop the projection of weights onto the sphere).
2. An explicit angular schedule `a_t = a₀/(1+t/τ)`, with a₀ and τ taken from an un-retracted pilot run,
   closes most of that gap.
3. With multi-step rollout losses and Adam, `w_k ∝ 1/k²` widens the usable LR range without hurting
   `roll_err_20`.

Kill any one that fails on 2 seeds × 3 LRs.
