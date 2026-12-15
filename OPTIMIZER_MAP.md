# Optimizer design-space map and its empty cells (15 Dec 2026)

Goal: place the optimizers we have touched (Muon, MuonIO, Ember, nGPT, YHO, Scion, Shampoo/SOAP, Prodigy,
Schedule-Free, Hyperball, Mano, manifold-Muon family, …) on a small set of independent design axes. Then ask
which cells are **empty**, and for each empty cell whether it is
*empty-and-worth-filling*, *empty-for-a-reason* (pointless or subsumed), or *not actually empty* (we found it
occupied).

Occupancy comes from targeted arXiv searches done today, mostly at abstract level. "Empty" means "no paper
found in those searches", not "proved absent".

---

## 1. The axes

An optimizer step for a matrix W is

```
W  <-  Constrain( W  -  a_t * Shape( Stats(g_1..g_t) ) )          (+ averaging / evaluation point)
          (C)            (D)  (A, B)    (E)
```

| axis | question | values |
|---|---|---|
| **A. step geometry** | which norm is the step steepest-descent in? | sign / ℓ1→ℓ∞ · diagonal-adaptive · Frobenius · row ℓ2→ℓ∞ / column ℓ1→ℓ2 · spectral ℓ2→ℓ2 · Kronecker (gradient-statistics) · output/data metric (curvature) |
| **B. source of the geometry** | where does the metric come from? | fixed norm · gradient statistics · data/activation statistics · curvature · symmetry |
| **C. parameter constraint** | where do the weights live? | unconstrained (+wd equilibrium) · scale-invariant-but-free (WN/BN) · Frobenius sphere · oblique (row spheres, nGPT) · spectral sphere / Stiefel · low-rank manifold |
| **D. step-size control** | who sets a_t? | tuned + schedule · schedule-free (averaging) · distance-adaptive (D-Adapt, Prodigy, DoG) · implicit weight-norm schedule · quadratic-model / secant · Polyak |
| **E. temporal** | how is history used? | momentum · Nesterov · AdEMAMix · iterate averaging |
| **F. structure scope** | what unit does the rule specialize to? | whole net · per module type (hidden / embed / head) · per symmetry group · per time-step / horizon (weight-tied) |
| **G. noise awareness** | does it model gradient noise? | none · clipping · spectrum thresholding (MP edge) |

The axes are not fully independent. Our §2 derivations in `YHO_NGPT_THEORY.md` show **A × C coupling**: a
step that is optimal in geometry A stays optimal under constraint C only if a Lyapunov-type operator stays
inverse-positive. That coupling is why several cells below behave differently from what you would naively expect.

---

## 2. Main grid: step geometry (A) × parameter constraint (C)

| C \ A | sign / diag-adaptive | Frobenius | row / column (ℓ2→ℓ∞, ℓ1→ℓ2) | spectral (ℓ2→ℓ2) | Kronecker, gradient stats | output / data metric |
|---|---|---|---|---|---|---|
| **unconstrained (+wd)** | Adam(W), Lion, signSGD, Adafactor; **Ember** (token tables, O(V+D) state) | SGD, LARS/LAMB (per-layer) | SF-NorMuon (per-neuron normalized update) | **Muon**, Scion, Dion, **MuonIO** (embed/head), AF-Muon (tied embed) | Shampoo, SOAP, PSGD, KL-Shampoo, SPlus | K-FAC, Mousse, Newton-Muon, **YHO** (Dec 2026) |
| **scale-invariant, free (WN/BN)** | Adam+WN/BN (Salimans & Kingma 2016; exp-LR / spherical-motion analyses) | SGD+BN (Li & Arora) | — | free Muon on normalized nets (ours: implicit angular schedule a_t = lr·√D/‖W_t‖) | — (rarely studied) | ∅ |
| **Frobenius sphere** | AdamH (Hyperball) | normalized SGD on sphere | — | MuonH (Hyperball 2606.16899) | ∅ (subsumed, see §5) | ∅ |
| **oblique / row spheres (nGPT)** | **nGPT** (Adam + retraction), NVIDIA normalized-Adam | NVIDIA oblique SGD | **Mano** (2601.23000), MACRO (2605.04418) | projected Muon (ours, analysis only); MACRO likely | ∅ | **∅ → tangent-YHO (ours, theory)** |
| **spectral sphere / Stiefel** | ∅ (pointless, §5) | Riemannian SGD (classical) | — | SSO (2601.08393), SPEL/MCSD (2601.21487), Intrinsic Muon, Stiefel closed form (2608.06218), manifold Muon for GPT-2 (2606.13276) | RASA-type Riemannian adaptive (classical) | ∅ |
| **low-rank manifold** | LoRA + Adam | — | — | LoRA-Muon (2606.12921) | — | ∅ |

What changed from what I told you earlier: the **spectral/row step on normalized weights** column is now
**crowded**. Hyperball (MuonH), Mano and MACRO all sit there, alongside the spectral-sphere and Stiefel family. Our "projected
Muon" analysis is still a specific question: *when does projection preserve the floor?*. The answer is the
√(σ₁/σ_r) bound and the 0%-tall / 24–27%-square failure rates. But the optimizer cell itself is occupied.

## 3. Second grid: step-size control (D) × constraint (C)

| C \ D | tuned + schedule | schedule-free (averaging) | distance-adaptive | implicit WN schedule | quadratic-model / secant |
|---|---|---|---|---|---|
| **unconstrained** | everything | SF-AdamW/SGD (Defazio), SF-NorMuon | D-Adapt, Prodigy, DoG, Distance-Free Muon (2601.19156) | — | LQA, vSGD-fd, ADLER, prob. LQA |
| **scale-invariant, free** | Adam+BN | SF on BN nets (implicitly) | — | **Salimans & Kingma 2016** (the schedule is a_t ∝ 1/‖W_t‖²·lr) | — |
| **sphere / oblique / Stiefel (retracted)** | nGPT, Hyperball, SSO, manifold Muon | ∅ → SphereSF: probed, **no gain** (§6) | Riemannian DoG / rate-free (ICML-2024 line) | removed by retraction (our finding), restorable by transplant | geo-secant (ours): **fails on MLP** (§6) |

The retracted row is the interesting one. **Retraction deletes the implicit weight-norm annealing**, as our horizon
study measured: retraction kills Muon's LR robustness, and transplanting a_t restores it within 3%. So every
retracted optimizer must get annealing from *somewhere else*. Today that "somewhere else" is a hand
schedule (nGPT, Hyperball, SSO). The schedule-free and secant cells are the two principled alternatives.
Both were empty or near-empty, and **both failed when probed (§6)**. The best few-knob option we found is the
opposite move: don't retract, and let the free weight norm do the annealing (auto-rate-tuning, known).

## 4. Third grid: structure scope (F) × geometry (A)

| F \ A | diagonal | row/col | spectral | data metric |
|---|---|---|---|---|
| **per module type** | Ember (token tables) | — | MuonIO (embed + head), Scion (ℓ∞ for embed, spectral for hidden), AF-Muon | ∅ (YHO for embed/head) |
| **embeddings on the sphere (nGPT)** | nGPT-Adam | ∅ **(Ember/MuonIO × hypersphere tables)** | ∅ | ∅ |
| **per symmetry group** | — | Lau & Su 2605.18106 (symmetry-compatible) | Lau & Su | ∅ |
| **weight-tied across depth** | — | — | AF-Muon (constraint-intersection argument) | ∅ |
| **weight-tied across *time* (recurrent / world-model transition)** | ∅ | ∅ | MuonSSM (2606.30461), Muon-meets-Mamba (2608.03941): plain Muon on SSM params | **∅ → conjugation / horizon geometry (ours)** |
| **per horizon / multi-loss** | loss weighting only (Benechehab 2402.03146, LoL-WM exp decay) | — | — | ∅ (curvature ∝ k² → 1/k², ours) |

---

## 5. Empty cells, with verdicts

Ranked by (likely value) × (we already hold a piece of it). After the §6 probes, cells 1, 3 and 4 remain open;
2 and 5 were tested and moved to "empty for a reason".

### Worth filling

1. **Output/data-metric step × oblique/sphere constraint** ("tangent-YHO").
   *Empty because* YHO is two weeks old and nGPT never had a data metric.
   *Why it is not trivial:* the naive move (project YHO onto the tangent space) loses the floor. Our projected-Lyapunov theorem
   L_W(Y) = sym(YH) − sym(Diag(diag(YK))Kᵀ) gives the exact optimum when Y ⪰ 0. Y ⪰ 0 holds for 100% of wide
   layers and 57% of square 8×8 layers. The anisotropic test keeps 86–98% of the floor, against 29–53% for projected Muon.
   *What is missing:* a cheap (Newton–Schulz-style) solver and any training run.
   **Status: we own the theory; first in line.**

2. **Schedule-free × retracted weights (SphereSF).**
   *Empty because* SF work is Euclidean (SF-NorMuon normalizes the *update*, not the weights), and Riemannian
   Polyak–Ruppert (1802.09128) is pre-SF and not used for training nets.
   *Why it matters:* the retracted row of §3 has lost its implicit annealing, and SF is the principled anytime
   replacement. For scale-invariant layers the extrinsic mean followed by projection is a consistent Karcher
   surrogate, because the loss depends only on direction.
   **Status: probed in §6. Negative.** SphereSF is never better than Euclidean SF-Muon on scale-invariant layers,
   because Euclidean SF keeps the weight-norm annealing that the sphere deletes. Moved to "empty for a reason".

3. **Recurrent / weight-tied transition geometry (time-tied, not depth-tied).**
   *Empty because* SSM/RNN optimizer work either runs plain Muon (MuonSSM, Muon-meets-Mamba) or constrains the
   spectral radius by reparameterization (ENRNN, Cayley/Rational Transductors). Nobody makes the *step geometry*
   respect the similarity action W ↦ SWS⁻¹, or the k² horizon curvature we measured.
   AF-Muon's collapse argument (L copies of one ball = one ball) covers *depth*-tying under a fixed constraint.
   It does not cover the dynamics: horizon gradients are nearly orthogonal (cos 0–0.25), and curvature scales as k^1.9–2.2.
   **Status: horizon half done (`HORIZON_OPTIM_NOTES.md`); the conjugation-invariant step is still a derivation.**

4. **Token-table optimizers on hypersphere embeddings (Ember/MuonIO × nGPT).**
   *Empty because* Ember and MuonIO target unnormalized tables, and nGPT uses plain Adam + retraction on its tables.
   *Why it might matter:* on the oblique manifold every token row has fixed norm. So a row-scale statistic (the O(V)
   part of an O(V+D) state) can be reinterpreted as a **per-token angular step**, a frequency-aware angle. That
   looks like a natural fit with kilobyte state. *Caveat:* I have not read Ember's update rule, so whether its
   O(V) term is a per-row scale is unverified. This needs LM-scale tables to test, so the CPU harness does not apply.

### Near-empty, incremental

5. **Secant/quadratic-model angle on retracted spectral steps (geo).** The core idea is in vSGD-fd, LQA and ADLER.
   Distance-Free Muon covers LR-free Muon in Euclidean space. What is new is only the angle-on-retracted-weights application
   and the half-batch + common-random-numbers probe. **Benchmark in §6: fails on the 3-layer MLP** (greedy step ×
   momentum direction = short-horizon bias). Empty for a reason, unless the step is chosen by a multi-step rule.

### Empty for a reason

6. **sign / diagonal geometry × Stiefel or spectral sphere.** Sign geometry has the signed-permutation symmetry,
   while Stiefel has O(n). The step and the constraint disagree about which directions are equivalent, so the
   retraction undoes most of the sign structure. That is pointless by our symmetry-mismatch argument.
7. **Kronecker gradient-statistics preconditioning × sphere.** Mostly *subsumed*. Retracting a Shampoo/SOAP
   step "works" but adds nothing conceptually. Riemannian adaptive methods (RASA-type) already cover the principled
   version on matrix manifolds.
8. **Data-metric × spectral sphere/Stiefel.** Probably real but **dominated by #1**. The oblique case is the
   one nGPT actually uses, and the Stiefel version needs a Sylvester-with-constraint solve that is harder still.

---

## 6. Probes run in our harness

Harness: `scripts/opt_bench_lib.py`. Models are a single-matrix (D=16, K=16) and a 3-layer MLP (D=16, H=48, K=8)
normalized world model, with weight-tied rollouts and regimes c ∈ {1.0, 2.5}. There are 8 paired seeds and
checkpoints at 100/250/500/1000/2000 steps. Tuned families get their best grid point per regime, chosen on the
same seeds, which is optimistic for them.

**Benchmark** (`scripts/cpu_lrfree_bench.py`, `scripts/analyze_lrfree_bench.py`; 896 runs; summary in
`results/cpu_lrfree_bench_summary.json`). The table gives the geometric-mean test loss over 8 seeds at step 500 and at step 2000. Rows are sorted by
anytime score (mean log loss over checkpoints).

| method (best grid point) | single c=1 @500 / @2000 | single c=2.5 | MLP c=1 | MLP c=2.5 |
|---|---|---|---|---|
| geo (no tuning) | 5.4e-3 / 5.0e-3 | 7.7e-2 / 7.7e-2 | 2.7e-2 / **1.9e-2** | 2.6e-2 / **1.8e-2** |
| Prodigy (no tuning) | 5.0e-3 / 5.2e-3 | 8.1e-2 / 7.9e-2 | 2.0e-2 / 3.2e-3 | 2.6e-2 / 5.2e-3 |
| Prodigy + LDZ (knows T) | 4.9e-3 / 4.4e-3 | 1.4e-1 / 1.1e-1 | 2.0e-2 / 1.7e-3 | 2.6e-2 / 3.6e-3 |
| SF-Muon, Euclidean (tuned γ) | 4.7e-3 / 4.4e-3 | 7.7e-2 / 7.7e-2 | 1.2e-2 / 2.5e-3 | 1.4e-2 / 3.4e-3 |
| **SphereSF** (tuned γ) | 9.0e-3 / 7.2e-3 | 7.8e-2 / 7.7e-2 | 1.4e-2 / 6.1e-3 | 1.4e-2 / 5.4e-3 |
| retracted Muon + LDZ (tuned, knows T) | 1.2e-2 / 4.4e-3 | 8.6e-2 / 7.7e-2 | 1.0e-2 / **8.2e-4** | 1.1e-2 / **9.3e-4** |
| free Muon, scale-invariant (tuned lr) | 5.9e-3 / 5.0e-3 | 8.0e-2 / 7.9e-2 | 1.0e-2 / 4.0e-3 | 1.0e-2 / 3.6e-3 |
| SF-AdamW (tuned) | 1.4e-2 / 4.4e-3 | 9.1e-2 / 7.7e-2 | 1.8e-2 / 3.7e-3 | 1.9e-2 / 6.4e-3 |
| Adam (tuned) | 6.6e-3 / 5.2e-3 | 8.7e-2 / 8.0e-2 | 1.9e-2 / 3.5e-3 | 2.5e-2 / 5.8e-3 |

LR-grid sensitivity, as the ratio of worst to best anytime loss across each family's grid: free Muon **1.02–1.19**;
retracted Muon + LDZ 1.7–6.8; Adam 3.8–22; SF-AdamW 5.8–32; SF-Muon 9–111; SphereSF 10–76.
Caveat: several tuned families still peak at the top edge of their grid (SF-Muon 0.3, free Muon 1.0 on
MLP c=1, Adam 3e-2, SF-AdamW 0.1). Their numbers are therefore upper bounds, which can only widen the gaps against geo.

**Verdicts from the probes**

- **Geo, the LR-free × spectral × retracted cell: fails on multi-layer networks.** Paired over seeds, it wins at most 1/8
  MLP seeds against any method (anytime and final). It finishes about 20× worse than tuned LDZ and 3–6× worse than untuned Prodigy. On the
  single matrix it is competitive (3rd–5th anytime; tied with Prodigy+LDZ) but not dominant: Euclidean SF-Muon and free Muon beat it.
  The mechanism was diagnosed in `scripts/cpu_geo_diag.py`:
  - The curvature probe is accurate: ε = 1e-3 and 1e-2 agree to 0.5%.
  - At the MLP plateau, the *Nesterov-momentum* polar direction is barely a descent direction. Along it the
    large-batch loss rises for every step size, so θ = max(S,0)/C → 3e-4.
  - Along the raw-gradient polar direction the 1-D minimum is near 1e-3 (per-layer S/C ≈ 3e-3). Tuned LDZ, on the same momentum direction,
    progresses with 30× larger steps because momentum's oscillating component cancels over many steps.
  - Dropping momentum (β = 0, 0.5) makes things worse, and multiplying θ by 4 or 16 diverges.

  So the flaw is structural: a **greedy one-step line search on a momentum direction** is the short-horizon bias of
  Wu et al. (2018), and it was invisible on the single matrix. The cell stays empty *for a reason* unless the
  step is set by a multi-step criterion (for example, a stability bound on the momentum operator) instead of a
  one-step minimum.
- **SphereSF, the schedule-free × retracted cell: empty for a reason in this harness.** It is never better than Euclidean
  SF-Muon (equal at single c=2.5; 1.6–2.4× worse at the end elsewhere). On scale-invariant layers Euclidean
  SF keeps the implicit weight-norm annealing (‖z‖ grows), and sphere-izing it deletes that annealing, the same lesson as
  retracting Muon. Averaging alone does not replace the norm schedule.
- **Surprise winner for "few knobs": free (unretracted) Muon on scale-invariant layers.** It changes by at most 1.19× across a
  10× LR grid and is top-3 anytime in every regime. The mechanism is known: auto-rate-tuning of scale-invariant
  weights (Arora, Li & Lyu 2019; van Laarhoven 2017). With near-orthogonal steps, ‖W_t‖² ≈ ‖W₀‖² + t·lr²R², so
  the angle lr·R/‖W_t‖ → 1/√t *independently of lr*. It loses only the end-of-run anneal (MLP: 3.6–4.0e-3 against
  8–9e-4 for LDZ). The open, cheap question that follows is free Muon plus a *late* decay
  (WSD-style), which would combine an LR-free body with an anneal. That is an occupied cell (WSD schedules), but a
  practical recipe for nGPT-style nets: **don't retract during the body; retract or anneal at the end.**

---

## 7. Sources (searched 15 Dec 2026)

YHO 2612.12284 · Ember 2607.01455 · MuonIO 2610.02705 · AF-Muon 2610.01395 · Scion 2502.07529 ·
Complete Scion 2611.15291 · nGPT 2410.01131 · Training nGPT 2608.01284 · Hyperball 2606.16899 · Mano 2601.23000 ·
MACRO 2605.04418 · SSO 2601.08393 · MCSD/SPEL 2601.21487 · Intrinsic Muon (NeurIPS 2026) · Stiefel Muon 2608.06218 ·
Manifold Muon GPT-2 2606.13276 · LoRA-Muon 2606.12921 · Mousse 2603.09697 · Distance-Free Muon 2601.19156 ·
SF-NorMuon 2605.23061 · Riemannian averaging 1802.09128 · SF nonconvex 2607.09167 · Lau & Su 2605.18106 ·
MuonSSM 2606.30461 · Muon-meets-Mamba 2608.03941 · ENRNN 1911.07964 · Rational Transductors 2602.07599 ·
LQA 2004.03260 · vSGD-fd 1301.3764 · ADLER 2305.16396 · multi-horizon loss 2402.03146 · LoL-WM 2609.37644 ·
short-horizon bias (Wu, Ren, Liao & Grosse, ICLR 2018) · auto-rate-tuning of scale-invariant weights (Arora, Li & Lyu, ICLR 2019).
