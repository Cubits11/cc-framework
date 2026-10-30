# Numerical contract for the finite-atom LP

The compact-polytope argument in [the theorem ledger](theorem_ledger.md) gives
sharp mathematical endpoints. `identified_region` and the witness-producing
`frechet_bounds` path approximate those optima with SciPy/HiGHS in binary64.
An optimal solver status is numerical evidence, not an exact-arithmetic proof
or a certified outward-rounded enclosure. In particular, a finite-sample outer
coverage theorem applies to the exact optimization problem; its floating-point
implementation inherits numerical error as well as sampling assumptions.

## Declarations and identities

`AssumptionSet.with_marginal_interval` and `with_pairwise_joint_interval`
preserve both finite endpoints exactly as supplied in binary64. They reject
out-of-range or reversed intervals, even if the violation is below solver
tolerance. A nonzero width never becomes an asserted point because it is small.

`AssumptionSet.stable_hash()` serializes every finite binary64 constraint RHS,
coefficient, and floating metadata value with the round-trip `.17g` format.
Only signed zero is normalized. Thus `0`, `1e-12`, and `1e-10` have distinct
identities. Names, constraint order, label order, senses, and metadata remain
bound as before; descriptions remain excluded.

This is a defect correction with compatibility effects: artifacts produced
using the old zeroing rule for small nonzero floats must be regenerated from
their declarations. An old hash cannot be used to recover the erased value.
No fallback accepts a legacy hash for a different declaration.

## Solving and witness validation

For a nonzero RHS, each LP row is divided by its absolute RHS before solving.
A zero-RHS row is divided by its largest absolute coefficient. These are
algebraically equivalent constraints, not changes to the scientific inputs.
Exactly matching lower and upper rows are encoded as an equality internally,
while the original declarations, active-constraint names, and hashes remain intact.
The objective has a constant offset removed and its remaining range normalized;
reported objectives are evaluated with the original coefficients and witnesses.

Both LP paths explicitly pass primal and dual tolerances to HiGHS. The default
is `1e-9` for identification and `1e-10` for the Fréchet-class LP. A requested
`feasibility_tol` below `1e-10`, non-finite, or non-positive is rejected instead
of allowing HiGHS to replace it with its looser default. These bounds and the
default matrix coefficient thresholds come from the [HiGHS options](https://ergo-code.github.io/HiGHS/dev/options/definitions/).

Prepared constraint coefficients must be finite, strictly below `1e15` in
absolute value, and either zero or strictly above `1e-9`. Otherwise the model
is rejected with `ValueError` mentioning numerical resolution. Normalized
nonzero objective coefficients must also exceed `1e-9`. For a unit event row,
this puts the nonzero RHS resolution boundary near `1e-15`; it is not a universal
probability floor, because general linear constraints have different scales. Rows
are prepared in their nearest-face form (below). The boundary therefore applies to
a declared value's distance from either face: `P(E) = 1 - 1e-16` is refused, just
as `P(not E) = 1e-16` is. A marginal-only closed-form calculation need not use the
LP and does not inherit that range.

Residuals are checked against the original rows using
`tol * abs(rhs) + 100 * eps * (abs(row) @ abs(witness) + abs(rhs))`.
This prevents a small declared probability from being lost under a unit-scale
absolute allowance. Zero-RHS event constraints receive roundoff allowance
rather than an absolute `tol` of positive mass.

## From solver output to endpoint

`cc.kernel._numerics.solve_atom_lp` is the only path from HiGHS to an endpoint
for `identified_region` and the LP branch of `frechet_bounds`. It first rewrites
each row as its exactly equivalent nearest-face representative (see "Simplex
gauge equivalence"). It then keeps four objects apart:

1. **Solver output.** A HiGHS status and vector. HiGHS tolerances are absolute
   and apply to its own internally scaled model; its reported row activity is
   not recomputed from the returned vector. On the reproduced case below SciPy's
   `con` was exactly zero while the recomputed scaled residual was `7.4e-8`. A
   status is evidence about the backend's model, not about the returned vector.
2. **Admissible candidate.** A finite atom vector with every atom in
   `[-tol, 1 + tol]` and every original row, including `sum(x) = 1`, within the
   residual allowance. Only an admissible candidate's optimal value is taken as
   the solver's endpoint claim.
3. **Probability witness.** Every atom in `[0, 1]` exactly and every original row
   within its allowance. An admissible candidate that already is a witness is
   returned unchanged. Otherwise it is clipped to `[0, 1]` and re-validated
   against every original row. Mass is never renormalized or moved to another atom.
4. **Endpoint.** Exactly `float(c @ witness)`. No snap, clamp, or midpoint
   moves it after validation. Because a witness's total may differ from 1 by its
   row allowance, a probability endpoint can exceed `[min(c), max(c)]` by that
   much. It is then reported as the witness's value, not moved.

Clipping is accepted only when it moves the reported value by no more than an
allowance, in either direction. With `q = (c - min c) / (max c - min c)` and
`d = witness - candidate`, the movement is `max(|q @ d|, |(1 - q) @ d|)`. That is
the same number for every objective `alpha * c + beta`, including negative
`alpha`, which exchanges `q` and `1 - q`. The allowance is
`tol * min(v, 1 - v) + 100 * eps * (sum|witness| + 1)`, where `v` is the solver's
canonical value at the normalized candidate. The witness is never renormalized.

The band is two-sided. A one-sided band would accept clips that move an
endpoint outward, which would change the public meaning of the result to a
conservative outer enclosure. Both versions gave identical outcomes on every
case in the audit, so the stricter symmetric band costs nothing observed. The
band protects against repair drift; it does not certify optimality.

### Simplex gauge equivalence

Let `S = {x : sum(x) = 1}`. Every declaration and query in this module is
evaluated on `S`.

Lemma G1 (rows). For `alpha != 0` and any `beta`, the set `{x in S : a @ x = b}` equals
`{x in S : (alpha a + beta 1) @ x = alpha b + beta}`. For inequalities, the set
`{x in S : a @ x <= b}` equals the same transformed set with `<=` if `alpha > 0` and with
`>=` if `alpha < 0`.

Proof. On `S`, `(alpha a + beta 1) @ x = alpha (a @ x) + beta`. Subtract `beta` and divide by
`alpha`, reversing the inequality when `alpha < 0`. ∎

Lemma G2 (objectives). On `S`, `(alpha c + beta 1) @ x = alpha (c @ x) + beta`. For `alpha > 0`
the minimizers coincide, and `min(alpha c + beta 1) = alpha min(c) + beta`. For `alpha < 0` the
minimum and maximum problems exchange. ∎

Numerical policy should therefore depend only on the equivalence class.
These transformations are exact in the reals only. In binary64, the computed
transform `fl(alpha a + beta)`, `fl(alpha b + beta)` can differ from the exact one. Two
stored declarations are equivalent only if the transform is exact, as checked in
rationals. For example, `1 - 1e-11` is not exactly representable, but `1 - b` is
exact whenever `b >= 0.5`. Status:

- The repair band is invariant (tested for `4c`, `c + 2`, `4c + 1000`, `-c`, and `-4c + 7`).
- Rows: `tol * abs(rhs)` on rows as declared is not invariant, because it changes
  under `beta`-shifts. `nearest_face_rows` therefore rewrites each row
  `a @ x (= or <=) b` as `(a - m) @ x (= or <=) b - m`. Here `m` is the row extreme nearer `b`,
  and the rewrite is made only if every subtraction is exact (Knuth TwoSum). This
  is Lemma G1 with `alpha = 1`. The RHS then measures the distance to the binding
  face, so rare complements get the same relative protection as rare values.
  The allowance on the rewritten row implies the declared row's own allowance,
  up to the simplex residual. This is a deliberate semantic policy. It trades
  availability for representation invariance: the generated sweep had 17
  unresolved cases against 5 under the old policy, including 2 queries the old
  policy answered exactly. In return, disagreements between equivalent row
  encodings fell from 175 to 0. The audit compared this policy (C) with the old
  one (A) and with an allowance-only variant (B); see "Sharpness".
- Reported values remain gauge-equivariant only up to `|beta| * |sum(w) - 1|`,
  because the reported value of `alpha * c + beta` is `alpha * (c @ w) + beta * sum(w)`
  and a witness's total is 1 only within its allowance.

### Atom basis

An atom vector means something only together with the label order that indexes
its atoms. `LinearQuery` and `LinearConstraint` record that order as
`guardrails` when built by a factory. `identified_region` and `AssumptionSet`
refuse an object whose recorded order differs from the assumption set's.
`.in_basis(labels)` re-indexes such an object by the exact atom permutation.

Objects built directly from raw coefficients record no basis. They are
basis-unverified, and their meaning rests on the caller. Before this rule, a `P(A)` query built under `("B", "A")` was silently
evaluated as `P(B)` under `("A", "B")`.

### Why the bound envelope cannot be the row envelope

Nonnegativity `x_j >= 0` is a zero-RHS row. Under the residual policy its
allowance is `100 * eps * abs(x_j)`, so no negative mass is admissible in a
witness. HiGHS instead accepts bound violations up to its absolute tolerance.
Clipping `x_j = -delta` changes row `i` by `A[i, j] * delta`, which survives only if
the resulting residual stays within `tol * abs(b_i)` plus roundoff. For
`P(B) = 1e-11` and `delta = 8.274e-19` the clip lands at `82.7` allowances.
With `delta` near a `1e-9` solver tolerance, any row with `abs(b_i) < 1` can break: a
generated case broke a row with RHS `0.319` at `3.13` allowances. A candidate can
therefore be acceptable to the backend and still have no valid nearby witness.
Such an attempt is unresolved, not infeasible.

### Exact face reduction

Lemma. Let `x >= 0`, `sum(x) = 1`, and `a @ x = b`. Then `b` lies between `min(a)` and
`max(a)`. If `b = max(a)`, then `x_j = 0` whenever `a_j < max(a)`; if `b = min(a)`, or if
`a @ x <= b` with `b = min(a)`, then `x_j = 0` whenever `a_j > min(a)`.

Proof. `max(a) - a @ x = sum_j (max(a) - a_j) x_j` is a sum of nonnegative terms equal
to `max(a) - b = 0`. Each term is therefore zero. The minimum case is symmetric,
and for an inequality `a @ x - min(a) >= 0` must also be `<= 0`. Applying the
lemma on the support left by earlier applications gives a fixpoint. ∎

`structurally_zero_atoms` applies this with exact comparisons on the stored
binary64 rows. It requires a simplex row in the system. Fixing those atoms at bound
`(0, 0)` does not change the exact feasible set or any exact optimum. For an
indicator row, `P(E) = 1` removes the `E = 0` face and `P(E) = 0` removes the `E = 1`
face. This is not a special case for one marginal: any extreme right-hand side
of any declared row triggers it.

### Attempts and consensus

With face-reduced bounds, the attempts are `highs-ds` with presolve, `highs-ds`
without presolve, and `highs-ipm` without presolve. The algorithms are named
explicitly instead of relying on the `highs` heuristic. Under HiGHS 1.12.0 the two
choices were bitwise identical on 12,800 recorded solves. When `tol > 1e-10`, the
three attempts are repeated with HiGHS' strictest supported tolerance, `1e-10`.
Validation is always at the requested `tol`, so this puts backend bound noise
inside CC's row allowance instead of loosening anything.

| Attempt outcomes | Public result |
| --- | --- |
| Any attempt yields a validated witness | The first such witness |
| Every attempt reports HiGHS status 2 | `IdentificationInfeasibleError` / `FrechetClassInfeasibleError` |
| Anything else (status 1 or 4, malformed candidate, failed clip, endpoint drift) | `ComputationUnresolvedError` |
| Both endpoints validated but reversed beyond `tol` | `ComputationUnresolvedError` |

The infeasibility error is solver-reported infeasibility, unanimous across
attempts. It is not an exact Farkas certificate. `ComputationUnresolvedError`
is a `RuntimeError`, not a subclass of either infeasibility error. It asserts
neither feasibility nor infeasibility of the declarations.

### What is guaranteed by whom

| Statement | Who earns it |
| --- | --- |
| Status 0 and a vector within absolute tolerances of HiGHS' scaled model | HiGHS |
| Returned atoms are a probability vector in `[0, 1]` | CC witness check |
| An atom vector refers to the guardrail order it is used with | CC refuses mismatched factory-built objects; raw arrays are caller-asserted |
| Every declared row holds to its nearest-face allowance plus roundoff | CC witness check, on the exactly equivalent nearest-face rows |
| Equivalent encodings give the same result | Not guaranteed; nearly always in the audit (see "Sharpness") |
| The reported value is attained by the returned law | CC: value is computed from the witness |
| The reported value is optimal | HiGHS' claim only; not checked by CC |
| The reported value is the exact sharp endpoint | Not guaranteed; see "Sharpness" below |
| The reported interval contains the exact interval | Not guaranteed; endpoints may lie inside it by up to their band |
| The declarations are infeasible | Unanimous HiGHS status 2; not an exact certificate |

### Sharpness

A witness satisfies each row only to its allowance, so the LP effectively
optimizes over a slightly relaxed polytope. Relaxation can only widen the
reported interval; narrowing can come only from solver suboptimality. An
endpoint that is a small difference of large rows is resolved only to about the
allowance of those rows. Nearest-face rows make that allowance the distance to
the binding face. As a result, `P(A) = 1` with `P(B) = P(A and B) = 1 - 3.3e-10`
now returns the exact `P(A and not B) = 3.3e-10`, the same as the complement
encoding (regression test). Before, it returned `[0, 3.3e-10]`.

Exact rational vertex enumeration over every enumerable generated case gives
3,000 endpoints. The table compares the shipped policy (C) with the previous
row policy (A) under the shipped band:

| | Exact | Inward ≤ band | Inward > band | Outward ≤ band | Outward > band | Unresolved |
| --- | --- | --- | --- | --- | --- | --- |
| C (shipped) | 2,687 | 138 | 0 | 161 | 4 | 10 |
| A (previous rows) | 2,458 | 244 | 0 | 287 | 9 | 2 |

Endpoints are therefore not certified sharp. They are also not a certified
outer enclosure: an endpoint may lie inside the exact interval by up to its band.

Small positive atom masses are retained. Endpoints are evaluated from their own
witnesses. No positive-width interval is replaced by its midpoint. If roundoff
reverses endpoints within tolerance, the two values and their associated
witnesses are ordered together.

## Evidence and limits

`tests/unit/kernel/test_rare_probabilities.py` exercises exact rates from
`1e-12` through `1e-8`, narrow intervals, rare pairwise atoms, AND/OR agreement,
objective attainment, conservation, hash separation, and explicit refusals.
Rare-value checks use relative error with zero absolute allowance, so losing
half a probability fails even when its absolute error is below `1e-9`.
General randomized LP parity tests restrict their solve assertions to supported
row scales; separate refusal tests cover inputs beyond that range.

`tests/unit/kernel/test_lp_witness_semantics.py` covers:

- the reproduced case `P(A) = 0.001`, `P(B) = 1e-11`, `P(C) = 1`, `P(D) = 1e-10`:
  the union is exactly `[1, 1]` on both paths, all 24 event orders give it, and so do
  equivalent encodings;
- every candidate/witness transition, using scripted solver outputs;
- all 64 three-attempt retry sequences;
- face-reduction soundness;
- the nine constructively feasible cases on which the previous kernel raised
  infeasibility (`tests/fixtures/kernel/lp_false_infeasible_regressions.json`);
- generated dyadic laws whose declarations are exact binary64 moments.

Generated cases must never become infeasible. Their endpoints must bracket the
generating law, and an independent exact-rational dual bound must confirm each
endpoint to within its band. That bound is computed from HiGHS multipliers, but
it is sound for any multipliers, so it is used as a test oracle. It is not a
returned certificate.

`audit/2026-10-30-lp-numerical-semantics/` records the solver matrix and a
4,800-case generated sweep (tol `1e-9`; 2–5 events; rare masses down to about
`1e-13`; exact, pairwise, interval, and mixed declarations):

- The previous kernel raised false infeasibility on 9 cases.
- This contract gives 4,783 witnessed results and 17 unresolved, with no false
  infeasibility and no endpoint excluding its generating law.
- Of the 9,566 endpoints, 9,565 were within their band of an exact-rational dual
  bound. The remaining one equals the exact optimum; the dual bound was loose.
- On the 3,000 enumerable endpoints, exact vertex enumeration found:

  | | Exact | Wrong beyond band | Unresolved |
  | --- | --- | --- | --- |
  | Previous kernel | 2,406 | 18 (1 narrower than the truth) | 2 false infeasible |
  | This contract | 2,687 | 4 (none narrower) | 10 |

`tests/unit/kernel/test_lp_witness_semantics.py` also covers:

- basis binding and exact re-indexing;
- bitwise endpoint = witness value on both paths;
- clip-acceptance invariance under `4c`, `c + 2`, `4c + 1000`, `-c` and `-4c + 7`, with
  mass moved inside and outside the objective;
- exactness of the nearest-face rewrite;
- agreement of the near-one and complement encodings.

`audit/2026-10-30-lp-numerical-semantics/row_semantics_experiment.py` compares
the row policies.

These results come from one platform and dependency set (macOS arm64, Python
3.14.7, NumPy 2.5.4, SciPy 1.18.1, HiGHS 1.12.0). Other versions can change
which cases are unresolved; the outcome classes above remain the contract.

These checks do not certify every conditioning pattern, prove solver optimality
in exact arithmetic, validate the measurement process, or establish deployment
safety. They repair implementation semantics without introducing a new theorem
or moving an empirical study up the evidence ladder. `frechet_sensitivity` and
`stress` do not yet use this contract. Their reproduced defects are strict
xfails in `tests/unit/kernel/test_lp_island_known_defects.py`:

- `frechet_sensitivity` rare marginals erased to `[0, 0]`;
- stress marginal drift;
- stress refusing a positive conditioning probability as zero;
- stress silently renormalizing a supplied law.
