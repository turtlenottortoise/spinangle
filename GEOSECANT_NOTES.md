# Geodesic-secant angular step: an LR-free, horizon-free step size for normalized (nGPT-style) weights

Status: derived, then tested on the weight-tied spherical world-model toy (`HORIZON_OPTIM_NOTES.md`):
d = 16, K = 16, paired seeds. Code: `scripts/cpu_geosecant.py` (modes `geo3`, `free`, `const`, `ldz`),
`cpu_geosecant_paired.py`, `cpu_geosecant_ldz.py`. Results: `results/cpu_geosecant_{v2,v3,paired,ldz}.json`.

## 1. Derivations

**(a) What weight normalization actually does.** For a scale-invariant loss, the gradient is orthogonal to W. A step of
Frobenius size s orthogonal to W gives `‖W_{t+1}‖² = ‖W_t‖² + s²`. The angle moved per step is
`a_t = s/‖W_t‖`, so

  `1/a_{t+1}² = 1/a_t² + 1`, which gives `a_t = 1/√(t + 1/a₀²)` for fixed-size (Muon) steps.

For gradient-sized steps it gives AdaGrad-norm on the sphere. This is known (Salimans & Kingma 2016;
Arora et al. 2019). If momentum gives the update a radial fraction ρ, the norm grows linearly instead, and
`a_t ≈ a₀/(1 + ρa₀t)`. That 1/t form is what we measured (τ ≈ 900–1500, `HORIZON_OPTIM_NOTES.md`).
Either way it is a **fixed** schedule that ignores the loss. nGPT-style retraction deletes it.

**(b) The loss-aware angle.** Along the geodesic in direction û, `L(θ) ≈ L₀ − θS + ½θ²C`, so
`θ* = S/C`. This is exactly greedy-optimal for the *true* loss given the direction, provided S and C are
unbiased estimates of the true slope and curvature.

**(c) Why the naive secant estimator fails, and the fix.** The secant estimate
`C = (S_before − S_after)/θ` has noise variance of order `σ²/θ²`, so its signal-to-noise ratio falls as θ²
exactly as the step needs to shrink. Measured, this gave EMA(C) ≈ 0 or negative, the angle doubled, and losses
were 0.2–0.5 (`cpu_geosecant.json`). The fix uses two standard estimation tricks:
- **Unbiased slope:** build the direction from half A of the batch plus momentum, and measure
  `S = R⟨g_B, û⟩` on half B. That is unbiased, and costs no extra gradient compute.
- **Low-variance curvature:** use common random numbers. Take the finite difference of the slope along û on
  the **same** half-batch B at a probe angle ε = 1e-2: `C = (S − R⟨g_B(W_ε), û⟩)/ε`. The shared batch
  cancels most of the noise. Do this every 5 steps, about 10% extra gradient compute.

Under noise, the true slope along û shrinks, so θ* anneals **by itself**. No schedule is needed.

## 2. Algorithm (per weight matrix; W retracted to the radius-R sphere)

```
m ← 0; θ ← 1e-3; Ŝ, Ĉ ← none
each step, with batch split into halves A, B:
  g_A, g_B ← gradients on A, B;  g ← (g_A + g_B)/2
  û ← polar(g_A + β(βm + g_A)) / ‖·‖_F                 # Nesterov-Muon direction from half A
  S ← R⟨g_B, û⟩;  Ŝ ← EMA_0.9(S)                        # unbiased slope per radian
  every 5 steps: C ← (S − R⟨g_B(retract(W − εRû)), û⟩)/ε;  Ĉ ← EMA_0.9(C)   # CRN curvature
  θ ← clip(Ŝ/Ĉ if Ĉ > 0 else 1.25θ,  [θ/2, 1.25θ]),  θ ≤ 0.3
  W ← retract(W − θRû);  m ← βm + g
```

There is no learning rate and no horizon. The knobs (EMA 0.9, growth ×1.25, ε, θ₀) were varied: final losses
stayed within 0.0799–0.0818 at c = 2.5 and within 0.0046–0.0047 at c = 1, with one exception (κ = 0.5 on the
uniform loss).

## 3. Results (paired, 10 seeds; identical data streams and test sets)

**vs the free weight-norm run** (Muon lr = 0.3, no retraction; the best of everything tested before):

| cell | @250 | @500 | @2000 | seeds won @2000 |
|---|---|---|---|---|
| c=1, uniform | −13% | −15% | **−11%** | 10/10 |
| c=2.5, uniform | −4.0% | −2.8% | **−2.1%** | 10/10 |
| c=1, 1/k² | −11% | −11% | **−5.5%** | 10/10 |
| c=2.5, 1/k² | −2.0% | −2.1% | **−1.2%** | 9/10 |

At @100 it loses in 39/40 seeds, because it starts at θ₀ = 1e-3 and ramps up.

**vs tuned linear decay to zero** (retracted Nesterov Muon; peak chosen per cell by oracle; knows T = 2000).
This is the critical baseline:

| cell | geo @250 / @500 / @2000 | best LDZ @250 / @500 / @2000 | @2000 paired diff |
|---|---|---|---|
| c=1, uniform | .0055 / .0051 / .00455 | .0146 / .0117 / .00453 | +0.4% (geo wins 2/10) |
| c=2.5, uniform | .0794 / .0791 / .0790 | .0892 / .0881 / .0789 | +0.15% (3/10) |
| c=1, 1/k² | .0046 / .0046 / .0046 | .0112 / .0053 / .0046 | +0.4% (1/10) |
| c=2.5, 1/k² | .0804 / .0800 / .0802 | .0862 / .0817 / .0797 | +0.5% (0/10) |

(The intermediate columns show the best LDZ peak at each checkpoint.)

## 4. What is actually established

- **The gain over the free weight-norm run is annealing.** A tuned linear-decay-to-zero schedule matches it at the
  end, and even beats it slightly (by ≤ 0.5%).
- **The real property is anytime-optimality without hyperparameters.** With no learning rate, no horizon and
  no schedule, the geodesic-secant step:
  - reaches within 0.2–13% of the tuned-LDZ final loss by step 500, whereas the best LDZ is still
    2.4–159% above its own final value at that point;
  - ends within 0.5% of it.

  That is the same promise as schedule-free and parameter-free methods (Defazio et al. 2024; D-Adaptation;
  Prodigy). Here it comes from a loss-aware line search on the sphere instead of iterate averaging.
- **It fixes nGPT's lost schedule.** Retraction costs nothing once the angle comes from S/C.

**Not established:**
- comparison with Schedule-Free and Prodigy-style baselines;
- multi-layer networks (one θ per matrix);
- scale; transformers;
- the slow first ~100 steps.

The greedy rule's known short-horizon bias (Wu et al. 2018) did not show up here: there is no late
deficit beyond 0.5% against LDZ.

## 5. Next experiments, in order

1. Add Schedule-Free AdamW/Muon and Prodigy to the toy (paired, 10 seeds). Kill the "anytime" claim if
   Schedule-Free dominates it at every checkpoint.
2. Fix the cold start: θ₀ from one probe (θ₀ = S/C measured at t = 0, with C via CRN).
3. A 2–4 layer spherical MLP and the real gated-spherical predictor (GPU), with one θ per matrix.
   Pre-register: within 1% of tuned LDZ at the end, better at 25%/50% of the run, no learning-rate sweep.

## 6. Update (15 Dec): Schedule-Free/Prodigy baselines and the multi-layer test, which is negative

See `OPTIMIZER_MAP.md` §6 for the table. 896 paired runs: single matrix and 3-layer normalized MLP, c ∈ {1, 2.5}, 8 seeds.

- **Single matrix.** Geo is competitive but not dominant. It is 3rd–5th on the anytime score; Euclidean SF-Muon (tuned) and free Muon beat it, it ties Prodigy+LDZ, and it
  beats plain Prodigy, tuned Adam, SF-AdamW and retracted LDZ on the anytime score.
- **3-layer MLP: geo is last.** It wins at most 1/8 paired seeds against any method and finishes at 1.8–1.9e-2, against 8–9e-4 for tuned LDZ and
  3–5e-3 for Prodigy.
- **Diagnosis** (`scripts/cpu_geo_diag.py`, plus a large-batch line scan at the plateau):
  - The CRN curvature is accurate: ε = 1e-3 and 1e-2 agree.
  - The Nesterov-momentum polar direction is barely a descent direction at the plateau, since the loss rises along it for every α.
    So θ = max(S,0)/C ≈ 3e-4.
  - LDZ uses the same direction at about 1e-2 rad and wins, because momentum's oscillating component cancels over steps.
  - β = 0 or 0.5 is worse, and θ×4 or θ×16 diverges.

  This is the short-horizon bias of greedy step sizes (Wu et al. 2018) acting through momentum. It was invisible on
  the single matrix (§4 said "did not show up here"; it does on depth 3).
- **Status: killed as an optimizer.** A rescue would need a multi-step criterion for θ (stability of the momentum
  recursion, not a one-step minimum), which is a different method.
- **What survived:** free, unretracted Muon on scale-invariant layers is nearly LR-free, at most 1.19× across a 10× grid,
  because the angle → 1/√t independently of lr (auto-rate-tuning; Arora, Li & Lyu 2019). The practical next step is free Muon plus a late anneal.
