# YHO × nGPT: where the directional guarantee and angular steps actually conflict

Follow-up to the 14 Dec 2026 handoff note ("Can angular steps preserve YHO's directional
guarantee?"). YHO = arXiv:2612.12284, Zhang, Zhao, Wang & U, *The Nature of Optimization in
Deep Learning: Output-Space Descent Shaping* (v3, 10 Dec 2026). The paper's text does not
expand the acronym YHO.

Code: `scripts/yho_tangent_lib.py`, `scripts/cpu_yho_tangent.py` (tests T1–T11). Results:
`results/cpu_yho_tangent.json`. Everything is CPU, NumPy plus CVXPY/Clarabel SDPs, on
synthetic instances like the handoff's (unit Gaussian weight rows, tangent-projected
Gaussian gradients with geometric column scaling from 1 to 0.1). No training runs were done here.

---

## 0. Verdict in five lines

1. **The core mechanism in YHO is Lyapunov positivity.** Theorem 1's optimum is `U* = YG` with
   `sym(YH) = T`. Its optimality proof needs `Y ⪰ 0`, and a Lyapunov equation with
   `H ≻ 0` and `T ⪰ 0` always supplies that. Tangency turns the operator into a *projected* Lyapunov
   operator `L_W`, which can lose this positivity. Every conflict in the handoff traces back to that one fact (§2).
2. **Tall-layer brittleness is an artefact of YHO's definition, not of the geometry.**
   Definition 1 takes the infimum over every `h` with `Gᵀh ≠ 0`. That set includes mixtures of
   identifiable and null axes, which makes the floor discontinuous in `U`. On identifiable axes only
   (`range G`), tall layers behave like the other shapes. Projected Muon goes from
   100% failures to 0% (§3).
3. **Equal angular speeds are generically free at the optimum.** By minimax duality, the
   tangent-YHO optimum under equal row caps is *automatically* equal-speed: every cap is tight unless a
   dual row vanishes. The handoff's 2×2 obstruction is that degenerate case. It is common
   only when the **gradient rank** is small (n = 2, or rank-2 gradients in a 32×32 layer), and
   it disappears as the rank grows (§5).
4. **The real losses come from the naive constructions people actually use.** Under YHO's own
   anisotropic template, the tangent optimum keeps 86–98% of the unconstrained YHO floor.
   Projected Muon keeps 29–53%, and nGPT-style equal-angle tangent SGD keeps 0–17% (§6).
5. **The unifying picture is output geometry.** YHO-isotropic is the max-min over *all*
   output axes, which gives Muon, the steepest step for `‖·‖₂→₂`. The same max-min over *neuron* axes only gives
   the nGPT equal-angle step, the steepest step for `‖·‖₂→∞`. The "conflict" is a symmetry
   mismatch: O(m) acts on output space in one, signed permutations in the other. So the
   research question is which output basis is privileged in each layer (§7–8).

So: this is partly a feature of YHO, through its definition and Lyapunov structure, and partly a
genuine but narrow geometric fact. Its useful product is a set of cheap diagnostics plus one
testable hypothesis (§9). It is not a new optimizer.

---

## 1. Mathematical fields that do the work

| Field | Where it enters |
|---|---|
| Conic / semidefinite duality (Löwner order, Sion minimax, complementary slackness, faces of the PSD cone) | the YHO floor is an SDP. Its dual explains template matching (§2) and why caps are tight (§5). The face structure explains tall brittleness (§3) |
| Matrix equations: Lyapunov/Sylvester, inverse-positive operators | YHO Thm 1 is a Lyapunov solve. Tangency perturbs it to `L_W` (§2) |
| Hadamard (Schur) products, diagonal similarity, field of values | the exact criterion for row-rescaled and equal-angle steps (§4) |
| Perturbation theory for non-normal matrices | the projected-Muon bound `ε ≤ c·√(σ₁/σ_r)` (§3) |
| Random matrix theory (Marchenko–Pastur hard edge) | why square layers are the worst case for projected Muon (§3) |
| Operator-norm geometry ℓp→ℓq, duality maps, invariance groups | Muon versus nGPT as different *output* norms (§7) |
| Riemannian/quotient geometry (oblique manifold → elliptope, orbit–stabilizer) | the rotation/deformation split and its null dimensions (§8) |

---

## 2. The structural theorem: projected Lyapunov

Notation follows the handoff. `W ∈ ℝ^{m×n}` has unit rows. `G` is the tangent gradient, so
`diag(GWᵀ) = 0`. Further, `H = GGᵀ`, `K = GWᵀ` (gradient of neuron *i* against weight of neuron *j*,
with zero diagonal), `A(U) = sym(UGᵀ)`, and `P_W(B) = B − Diag(diag(BWᵀ))W`.

**Response gauge.** `ℝ^{m×n} = {YG : Y = Yᵀ} ⊕ {Z : ZGᵀ skew}`, an orthogonal sum because
`⟨YG, Z⟩ = ⟨Y, ZGᵀ⟩ = 0`. `A(U)` depends only on the first component. YHO's optimum lies there.
The handoff's "skew correction" and "nullspace completion" are both moves inside the second, gauge component.

**Why YHO Thm 1 works.** For any `Y ⪰ 0` and any `U` with `A(U) ⪰ zT`:
`⟨YG, U⟩ = tr(Y A(U)) ≥ z·tr(YT)`. If `sym(YH) = T`, then `tr(YT) = ‖YG‖²_F`, and Cauchy–Schwarz
gives `z ≤ 1/‖YG‖_F`, with equality at `U = YG/‖YG‖`. The step that needs care is `Y ⪰ 0`, and
Lyapunov's theorem supplies it: `Y = 2∫₀^∞ e^{−tH} T e^{−tH} dt ⪰ 0` on `range H`. With an isotropic template
and δ = 0, `Y = H^{-1/2}` and `U* = polar(G)` (Muon).

**Theorem A (tangent YHO, Frobenius budget).** Define the *projected Lyapunov operator*

  `L_W(Y) := sym(P_W(YG) Gᵀ) = sym(YH) − sym(Diag(diag(YK)) Kᵀ)`.

If `L_W(Y) = T` has a solution `Y ⪰ 0` with `Yh = 0` on `ker Gᵀ`, then the tangent-constrained YHO
optimum is `U* = P_W(YG)/‖P_W(YG)‖_F`. Its floor is `1/‖P_W(YG)‖_F = 1/√tr(YT)`, and it matches
the template exactly: `A(U*) ∝ T`.

*Proof.* For tangent `U`, `⟨P_W(YG), U⟩ = ⟨YG, U⟩ = tr(Y A(U)) ≥ z·tr(YT)`, and
`tr(YT) = ⟨YG, P_W(YG)⟩ = ‖P_W(YG)‖²` (`P_W` is an orthogonal projector). Then Cauchy–Schwarz. ∎

*If no PSD solution exists,* strong duality still holds: Slater's condition is met by `U = εG`. The dual
`min_{Y⪰0, tr(YT)=1} ‖P_W(YG)‖_F` has a rank-deficient optimum `Y*`. Complementary slackness
`(A(U*) − z*T)Y* = 0` says the template is matched on `range Y*` and over-delivered elsewhere.

**Corollary.** If `K = GWᵀ = 0` (no neuron's gradient points along another neuron's weight),
then `L_W` is the plain Lyapunov operator. Projected YHO then equals YHO, and in the isotropic case Muon is
already tangent. **`K` is the whole coupling.**

*Checked (T2):* when `Y ⪰ 0`, the closed form equals the SDP optimum to ≤1.4e-7 relative error, across 8 shapes × 30
instances. `Y` is PSD in 100% of cases for 4×16, 8×16 and 8×12, in 93% for 8×9 and 57% for 8×8.
For tall shapes on identifiable axes it is 83–100%. Under YHO's anisotropic template (Σ ≠ I, δ > 0) it is PSD in only 1–2 of 15
square and tall instances, but the theorem stays exact whenever it applies. The tangent optimum keeps a median
90–99.6% of Muon's floor in the isotropic case (worst instance 78%).

---

## 3. Projected Muon: an exact error formula, a bound, and the tall-layer artefact

Write `G = PΣVᵀ` (thin SVD, rank r), `O = PVᵀ` (Muon), and `B = WV`. Let
`dᵢ = ⟨oᵢ, wᵢ⟩` be **the radial fraction of Muon's step for neuron i**, which is what tangent
projection deletes. Then the response of `P_W(O)`, whitened by `S = (GGᵀ)^{1/2}` on `range G`, is

  `I − sym(Σ^{-1/2} N Σ^{1/2})`, with `N = Pᵀ Diag(d) B`.

So projected Muon's relative floor on identifiable axes is exactly `1 − ε` with
`ε = λ_max(sym(Σ^{-1/2}NΣ^{1/2}))`. Since `‖N‖ ≤ ‖d‖_∞‖W‖₂`,

  **`ε ≤ c·√(σ₁/σ_r)`, where `c = max_i |⟨oᵢ, wᵢ⟩| · ‖W‖₂`.**

*Checked (T3):* 0 violations in 1440 instances. As a predictor, `c√(σ₁/σ_r)` has Spearman correlation 0.986 with ε. No
failures occur below 10, and 40% fail above it. The first bound I derived, `‖GWᵀ‖/σ_min`, is also valid but
useless (median 300–750 even where ε ≈ 0.7). The scale-free radial fraction is the right quantity.

**RMT reading.** `|dᵢ| ~ n^{-1/2}`, and `‖W‖₂ ≈ 1 + √(m/n)`. The condition number `σ₁/σ_r` stays bounded
away from aspect ratio 1, but it diverges at the Marchenko–Pastur *hard edge* when m ≈ n. That is why
**square** layers are the worst case. Median ε by shape: 16×256 0.005, 16×64 0.04, 32×64 0.12,
32×32 0.71, 64×64 0.72, with restricted failure rates of 0 / 0 / 0 / 27% / 24%.

**The tall artefact (T3, T5).** YHO's Definition 1 takes the infimum over all `h` with `Gᵀh ≠ 0`.
For `h = a + tb` with `b ∈ ker Gᵀ`: `bᵀA b = (Uᵀb)·(Gᵀb) = 0`, so
`hᵀAh/hᵀTh = (aᵀAa + 2t·aᵀAb)/aᵀTa → −∞` unless `GUᵀb = 0`. The floor is therefore **discontinuous**
in `U`: a leak of size 1e-6 into `ker Gᵀ` sends it from 0.408 to −∞, while the identifiable-axis floor
moves only in the 13th digit. YHO's own optimum avoids the leak because `Yh = 0` on `ker Gᵀ`.
Tangent projection reintroduces it: `P_W(YG)ᵀb = −Wᵀ(diag(YK) ∘ b)`. With the floor restricted to
`range G`, projected Muon on 64×32 and 64×16 goes from 100% failures to **0%**, with a median floor kept of 73%.

The cross term `aᵀAb` pairs the update's output motion along a gradient-free axis with
another axis's gradient. No loss changes along `b` to first order. The handoff's attention
experiment, where enforcing the strict floor lost in 20/20 seeds, fits reading this as a definitional artefact.
**Recommendation: read YHO's floor on identifiable axes.**

---

## 4. Equal-angle steps: an exact Hadamard criterion

For any row-rescaled step `U = Diag(s)G` with `s > 0`, write `H = DRD` (D = row norms, R = gradient-row
correlation) and `ℓ = log s`. Then

  `A(U) = (D·Diag(√s)) · [R ∘ cosh((ℓᵢ − ℓⱼ)/2)] · (Diag(√s)·D)`,

and `R ∘ cosh(Δℓ/2) = sym(Diag(√s) R Diag(√s)^{-1})`. So the response is PSD **iff the diagonally
similar matrix `Diag(√s)R Diag(√s)^{-1}` has its field of values in the right half-plane.** The kernel
`cosh(Δℓ/2)` has rank 2 and signature (1,1), so heterogeneous rescaling always pulls PSD-ness down.

Equal-angle tangent SGD (`sᵢ = θ/‖gᵢ‖`) is this family with `ℓ = −log‖gᵢ‖`. For two rows the criterion is
`|R₁₂| < 1/cosh(½ log(a/b)) = 2√(ab)/(a+b)`, which recovers the handoff's AM–GM criterion. In n = 2, every
positive-coverage tangent step lies in this family, which is why the 2×2 example is so rigid.

*Checked (T4):* congruence holds to 5e-16. For 16×64 with log-normal row-norm spread σ and shared
correlation ρ, the equal-angle failure rates are:

| ρ \ σ | 0 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| 0 | 0 | 0 | 0.32 | 0.98 |
| 0.3 | 0 | 0.16 | 0.96 | 1 |
| 0.6 | 0 | 0.84 | 1 | 1 |
| 0.9 | 0 | 1 | 1 | 1 |

**Row-norm heterogeneity is the main driver; correlation amplifies it.** Per-neuron gradient
norms in real networks are heavy-tailed, so naive equal-angle steps likely break the
all-axis certificate routinely. This is measurable on checkpoints. (The simple sufficient
certificate `λ_min(R) > ‖cosh(Δℓ/2) − 1‖` is valid but far too loose to use.)

---

## 5. Equal speed versus caps: the optimum is already equal-speed

**Theorem B.** With equal row caps `‖uᵢ‖ ≤ θ`, tangency, and the floor on identifiable axes, let
`(U*, Y*)` be a saddle point of `max_U min_{Y⪰0, tr(YT)=1} ⟨U, P_W(YG)⟩`. Sion's theorem applies: the
U-set is compact and convex, and the objective is bilinear. Let `rᵢ` be row i of `P_W(Y*G)`. Then
`U*` maximizes a row-separable linear function over the caps, so `uᵢ* = θ rᵢ/‖rᵢ‖` for every `rᵢ ≠ 0`.
Optimal primal points pair with every optimal dual point. So **if some dual optimum has no zero row,
every optimal capped step has all caps tight. The equal-speed optimum then equals the convex cap optimum,
and a single SDP computes it.**

A cap can be slack only if every dual optimum has `Σⱼ Y*ᵢⱼ gⱼ ∥ wᵢ`. When `wᵢ ∉ rowspace G`, this means `Y*eᵢ = 0`.
That needs a rank-deficient `Y*` on `range G`, with neuron i's axis inside its kernel. This is easy when
the gradient rank r is tiny and rare when r is large.

*Checked (T6, T10, T11):* a penalty convex–concave procedure lower-bounds the nonconvex
equal-speed optimum.

| case | all caps tight | equal-speed / cap floor |
|---|---|---|
| 2×2 | 45% | 0.69 median, can be ≤ 0 (the handoff's obstruction) |
| 3×3 | 45% | 45% of instances below 0.99 |
| 6×6 | 60% | worst 0.93 |
| 16×16 | 95% | worst 0.995 |
| 32×32, 64×16 | 100% | 1.000 |
| 32×32, gradient **rank 2 / 4 / 8 / 16** | 42% / 67% / 100% / 100% | 2.9% / 1.0% / 0 / 0 of rows slack |

This revises the handoff's "candidate theorem". Nullspace completion (`dim ker G ≥ 2`) is
sufficient for *arbitrary* capped directions, but the *optimal* capped direction needs no completion.
It is already equal-speed whenever the dual is non-degenerate, square full-rank layers included.
The quantity that controls the conflict is the **gradient rank**, not layer width. Note also
that completion is free only for first-order descent. In YHO's own feature-motion metric
`hᵀUΣₓUᵀh`, it adds `tᵢ² qᵢᵀΣₓqᵢ`, because `Gq = E[δ(x·q)] = 0` means decorrelation, not zero
input variance. That is consistent with completion beating the cap in only 7/20 seeds in the handoff.

---

## 6. How much does each constraint cost? (YHO's own anisotropic template)

T8 uses Σ with geometric spectrum 1 → 0.01, δ = 0.3·σ_max(C^{1/2}), and identifiable axes for tall shapes. Values
are medians over 10 instances, as a fraction of the **unconstrained YHO** floor.

| shape | tangent, Frobenius opt | tangent, equal caps opt | equal-speed (CCP) | projected Muon | equal-angle tangent SGD |
|---|---|---|---|---|---|
| 8×16 | 0.976 | 0.915 | 0.915 | 0.532 | 0.174 |
| 12×12 | 0.863 | 0.758 | 0.752 | 0.287 | 0.000 |
| 16×16 | 0.911 | 0.861 | 0.861 | 0.358 | 0.000 |
| 24×12 | 0.907 | 0.848 | 0.848 | 0.385 | 0.092 |

The cost decomposes as follows:
- tangency costs 2–14%;
- per-row (ℓ∞-type) budgets instead of Frobenius cost 5–11%;
- equal speed instead of caps costs ≈0%;
- the naive constructions cost 50–100%.

**Cheap approximations (T9), as a fraction of the cap optimum.** The KKT form suggests
"solve `L_W(Y) = T`, clip `Y` to PSD, then row-normalize `P_W(YG)`". It reaches 0.97–0.99 on wide
isotropic layers (worst 0.88) and 0.79–0.80 anisotropic, versus 0.83–0.89 for row-normalized projected Muon (isotropic; 0.52–0.62 anisotropic)
and about 0.2 for tangent SGD. Square layers are fragile for every cheap method (median 0–0.85), and
there you need the SDP.

---

## 7. Muon's I/O geometry: Muon and nGPT differ in the output norm

Muon is steepest descent in the spectral norm, `‖·‖_{RMS→RMS} = √(n/m)‖·‖₂` (Bernstein; Jordan's
post scales updates by `√max(1, m/n)`). That bounds the worst-case output change over *all inputs*.
YHO reaches the same polar factor through a different worst case, over *output axes*, with an
input metric Σ. The two coincide exactly when Σ ∝ I and δ = 0.

The useful generalization is the **axis-set max-min**. Take `Z_𝓗(U) = min_{h∈𝓗} hᵀA(U)h / hᵀTh`.

| geometry | ball | steepest step | symmetry (output × input) | axis set 𝓗 whose max-min it solves |
|---|---|---|---|---|
| ℓ2→ℓ2 (spectral) | `‖U‖₂ ≤ 1` | `polar(G)`: Muon | O(m) × O(n) | all unit output axes (YHO, isotropic, δ = 0) |
| ℓ2→ℓ∞ (max row norm) | `‖uᵢ‖ ≤ θ` | `θ gᵢ/‖gᵢ‖`: **nGPT equal angle** | signed perms × O(n) | **neuron axes `{eᵢ}`** (separable, by Cauchy–Schwarz) |
| ℓ1→ℓ2 (max column norm) | `‖uʲ‖ ≤ θ` | column-normalized G | O(m) × signed perms | input-side analog |
| ℓ1→ℓ∞ (max entry) | `|uᵢⱼ| ≤ θ` | `sign(G)` (sign descent / Adam-like) | signed perms × signed perms | — |
| Frobenius | `‖U‖_F ≤ 1` | `G/‖G‖`: normalized SGD | O(m) × O(n) | YHO's δ → ∞ endpoint |

Both identities were checked numerically by SDP (T7: errors 1e-9 and 3e-7).

Consequences:
- **The conflict is purely output-side.** Muon and nGPT share the ℓ2 input geometry and its O(n)
  right-invariance (the rotation/deformation split in §8 lives there). They differ only in whether output space
  has a privileged basis. The tangency constraint `diag(UWᵀ) = 0` and equal speeds `diag(UUᵀ) = θ²`
  are *diagonal* conditions, invariant only under signed permutations. YHO's Löwner condition is
  O(m)-invariant. This is the classic diagonal-versus-spectrum tension (Schur–Horn).
- **Muon is already equal-speed on wide layers.** For m ≤ n, `polar(G)` has orthonormal rows, so every
  `‖oᵢ‖ = 1`. On tall layers, `‖oᵢ‖² =` leverage scores of `range G`, so Muon moves high-leverage
  neurons faster. nGPT's equal angle overrides exactly that. Tangency, not speed, is what Muon
  violates, through the radial fractions `dᵢ` (§3).
- **Equal angle is "YHO in ℓ∞ output geometry".** It is the exact max-min of per-neuron relative
  descent under row caps. So each method is optimal for *its own* certificate. Asking equal angle
  to satisfy the O(m)-invariant certificate is asking it to honour a symmetry it was not designed for.

---

## 8. Rotation/deformation and the elliptope (dimension check)

The handoff's null `E f_D` is orbit–stabilizer on the oblique manifold OB(m,n) = (S^{n−1})^m.
Its tangent dimension is `m(n−1)`. The right O(n)-orbit of a rank-r `W` has dimension
`n(n−1)/2 − (n−r)(n−r−1)/2`. For m ≤ n this gives deformation share `(m−1)/(2(n−1))`, and for m ≥ n it gives
`1 − n/(2m)`. Both match the handoff's formulas (verified algebraically). The deformation component is the
horizontal lift of motion of the correlation matrix `WWᵀ` on the elliptope (Chen's submersion). It is
orthogonal to the conflict studied here, which lives on the output side. That is a reason to expect the deformation
statistic and the YHO floor to carry *independent* information in the proposed checkpoint study.

---

## 9. Is this a feature of YHO or a useful research direction?

**Features or artefacts of YHO:**
- the all-axis (strict) floor's discontinuity in tall and rank-deficient layers. Fix: use identifiable axes;
- template matching relies on Lyapunov positivity. Any linear constraint on `U` that does not
  commute with the O(m) action perturbs `L` and can break it.

**Genuine but narrow geometry:**
- the equal-angle obstruction is real only when the dual degenerates. That needs small gradient rank,
  with n = 2 as the extreme case;
- tangency costs a few to about 14% of the floor at the optimum.

**What's worth pursuing:**
1. **Privileged-output-basis hypothesis (testable).** Choose each layer's output geometry by its
   consumer. Layers feeding elementwise nonlinearities (MLP up/gate) have a privileged neuron basis,
   which favours ℓ2→ℓ∞ / equal angle. Layers whose consumers are rotation-invariant (attention value/out, residual
   writes; Q/K up to RoPE's 2-planes) favour ℓ2→ℓ2 / Muon / YHO. Prediction: per-layer geometry assignment
   beats a uniform choice in nGPT at matched compute.
2. **Cheap diagnostics for real checkpoints.** These cost O(mn) given Muon's polar:
   - Muon radial fractions `dᵢ = ⟨polar(G)ᵢ, wᵢ⟩`, the condition number `σ₁/σ_r`, and the exact ε from §3;
   - the log-spread of per-neuron gradient norms together with `R` (the §4 criterion);
   - the effective gradient rank (the §5 driver).

   Test whether they predict held-out loss alongside the handoff's deformation excess.
3. **Near-low-rank gradients.** Real gradients have low *stable* rank but full exact rank. Whether
   the δ-template's soft down-weighting reproduces the rank-2/4 degeneracy of §5 is open, and it decides
   whether equal angles ever cost anything at scale.

**What not to claim:** none of this shows the floor matters for learning. The handoff's paired
experiments showed better certificates coexisting with worse KL, and nothing here changes that.
All evidence is synthetic, small, and first-order.

---

## 10. Reproduce

```bash
pip install numpy scipy cvxpy
python scripts/cpu_yho_tangent.py T1 T2 T4 T5 T6 T7   # ~3 min
python scripts/cpu_yho_tangent.py T3                   # ~10 s
python scripts/cpu_yho_tangent.py T8 T9 T10            # ~4 min
python scripts/cpu_yho_tangent.py T11                  # ~6 min
```
Each invocation seeds `default_rng(0)` and runs the selected tests in order, so the numbers depend
on the argument list used. The ones above are the runs recorded in `results/cpu_yho_tangent.json`.
SDPs use Clarabel, falling back to SCS. The equal-speed values are CCP *lower bounds* on a nonconvex problem.
