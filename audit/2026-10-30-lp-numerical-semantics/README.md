# LP numerical semantics: solver output, witness, endpoint — 2026-10-30

**Validity layer:** implementation, plus theory used by it. The theory is a convex
face lemma and a safe dual-bound inequality, both conditional mathematical
statements proved below. No measurement was collected. Every generated law is a
synthetic, asserted input, so none of this moves an empirical claim up the
evidence ladder. The only change to scientific claims narrows one: the
infeasibility non-claim in theorem T4.

## State at start

| Item | Value |
| --- | --- |
| Root | `/Users/pranavbhave/Developer/GitHub/cc-framework` |
| Branch | `feat/cc-worldlab-two-guardrail` |
| HEAD | `bf5740c266ff495319442402e0fa7d6aa23ccafa` |
| Uncommitted work | 22 tracked files modified, untracked kernel `_numerics.py`, contract doc, rare-probability tests, and more |

The uncommitted work includes the earlier rare-probability repair. Row scaling,
relative residuals, and the three-attempt retry are what produced this wound.
The sibling worktree `cc-numerics-repair` (branch
`repair/numerical-semantics-2026-10-30`, same HEAD) held byte-identical copies
of every numerics file. It served as the pre-patch kernel for before/after runs.

Environment for every number below:

- Python 3.14.7, NumPy 2.5.4, SciPy 1.18.1
- HiGHS 1.12.0 (githash `4f96ee8`, via `scipy.optimize._highspy`)
- macOS 26.6.2, arm64

## Second pass: semantic integrity

Sections A–L describe the first pass. The second pass changed several things:

- the shipped row representation;
- the repair band;
- endpoint handling;
- basis binding;
- public wording.

Where numbers differ, the figures in this section are current. Source hashes are
in `summary.json`.

### 1. Atom-basis provenance (was RED)

Reproduced. `LinearQuery.marginal(("B", "A"), "A")` against `("A", "B")`
assumptions returned 0.83, which is `P(B)`, instead of `P(A) = 0.17`. A constraint
`P(A) = 0.3` built under `("B", "A")` silently became `P(B) = 0.3`. Only the vector
length was checked.

Repair:

- Factory-built queries and constraints now record `guardrails`.
- `AssumptionSet` and `identified_region` refuse a different recorded order.
- `.in_basis(labels)` applies the exact atom permutation (tested on all 3! orders).
- Raw coefficient vectors still carry no basis and are caller-asserted.

Mutations that disable the check or the permutation are killed by tests.

### 2. Simplex gauge (proved)

These hold on `S = {sum(x) = 1}`:

- **G1 (rows):** `(a, b) ~ (alpha a + beta 1, alpha b + beta)` for `alpha != 0`. The
  inequality sense flips when `alpha < 0`.
- **G2 (objectives):** `c ~ alpha c + beta 1`. For `alpha > 0` the endpoints map
  affinely; a negative `alpha` exchanges min and max.

Proofs are in `docs/theory/numerical_contract.md`. Stored declarations are
equivalent only if the binary64 transform is exact. `1 - b` is exact for
`b >= 0.5`; `b + 1` usually is not for rare `b`. Three generated cases had no
exactly representable complement or shift, and were skipped, not mutated.

### 3. Row semantics, compared experimentally

`row_semantics_experiment.py` ran three policies through the shipped pipeline:

- **A:** `tol * |rhs|` on rows as declared.
- **B:** a nearest-face allowance on rows as declared.
- **C:** exact nearest-face representative rows, solved and validated.

Each policy ran on the 4,800-case sweep, the 3,000-endpoint exact oracle, 3,675
exact-equivalent re-encodings, and targeted cases near 0 and 1. The re-encodings
were ×4, `+ 1` (simplex), complement, sign flip, equality versus paired bounds,
redundant complements, and the objective transforms ×4, +2 and negation.

Final, under the shipped band:

| Policy | False infeasible | Unresolved | Inward > band | Outward > band | Exact | Representation disagreement | Later / strict-tol attempts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0 | 5 | 0 | 9 | 2,458 | 175 (of 3,675) | 224 / 7 |
| B | 0 | 8 | 0 | 4 | 2,497 | 55 | 290 / 8 |
| **C (shipped)** | 0 | 17 | 0 | 4 | **2,687** | **1** | 236 / 7 |

C was chosen because it is the only policy whose conclusions follow the
equivalence class. It also has the most exact endpoints and the fewest outward
errors, and it resolves every targeted near-face case exactly. A misses three of
those, B one.

Its cost is real. On the oracle subset, 2 of C's 5 unresolved queries were
answered exactly by A. Over the full sweep, C leaves 17 of 4,800 unresolved
against A's 5.

C's one remaining disagreement is an objective transform, not a row encoding:
VALID for `c` and UNRESOLVED for `-c` on one case. It is weaker, never
contradictory, but it is still representation dependence. The rewrite happens only when TwoSum shows
every subtraction exact. A consequence: values within about `1e-15` of a face
(for example `1 - 1e-16`) are now refused, exactly as their complements were.

### 4. Objective affine attack (was RED)

Reproduced on the first-pass band. With the same candidate, minimizing `c`
rejected the clip, but `c + 2` and `4c + 1000` accepted it. The first redesign
measured drift at the normalized law. It fixed the shifts, but it was falsified
twice:

- `-c` did not swap min and max;
- the sweep found it accepted a clip that moved the reported value by
  `3.5e-10`, beyond its allowance. That reintroduced the pre-patch inward error
  on `K3 rare 1e-9 exact s1 pred`.

Shipped: movement `max(|q @ d|, |(1 - q) @ d|)` with `q` the canonical objective.
That is exactly invariant for `alpha > 0` and `beta`, and symmetric under
`alpha < 0`. It bounds the reported value's movement. Tested on `c`, `4c`,
`c + 2`, `4c + 1000`, `-c` and `-4c + 7`, with mass moved inside and outside the
objective's support.

### 5. Band sidedness

In the first run, one-sided and two-sided bands gave identical outcomes for
every policy, so the extra rejections cost nothing observed. The shipped band
is two-sided. The public result is therefore described as numerical bounds with
validated witnesses, neither certified sharp nor certified outer.

### 6. Endpoint bound to witness

`_snap_to_objective_range` was deleted. The LP-path `_clip01` in
`frechet_bounds` was removed. `reported == float(c @ witness)` is now tested
bitwise on both paths.

### 7. Language

The following docstrings no longer claim more than the code earns:

- `IdentificationInfeasibleError` and `FrechetClassInfeasibleError` now say
  "solver-reported, not an exact certificate".
- `IdentificationResult`, `FrechetBoundResult`, `identified_region`,
  `frechet_bounds`, and the module docstrings now describe numerical endpoints
  attained by witnesses, with optimality being HiGHS' claim and sharpness not
  certified.
- `solver_status="optimal"` is kept as a value and documented as a HiGHS label.

The theorem statements, which concern the exact LPs, are unchanged.

### 8. Stress, two more defects (strict xfails)

These are distinct from the Wasserstein marginal drift:

- A positive conditioning probability of `5e-11` is refused as "zero-probability".
- A supplied pmf with `-5e-11` mass is silently clipped and renormalized. The
  stress result then describes a law the caller never supplied, with every atom
  changed.

### 9. Certificates (research only; `certificate_probe.py`)

SciPy's bundled HiGHS exposes `getBasis`, `getDualRay` and basis solves.

- **Basis to exact certificate:** solving the basic system and `B.T y = c_B` in
  rationals over the stored rows gave exact certificates with gap 0:
  - 11 of 24 endpoints with declared rows;
  - 20 of 22 with nearest-face rows. Every reconstructed vertex equalled the
    exact oracle.

  All exact dual bounds were sound. On rows as declared, a basis from the
  relaxed problem reconstructs to an exactly infeasible vertex, which is
  precisely where sharpness fails.

  The denominators differ because the populations differ. Both runs posed the
  same 12 feasible LPs (24 endpoints), drawn from the wound, the complement
  case, and the 11 first-pass outward cases. On nearest-face rows, a single
  default HiGHS run reported one of them (2 endpoints) infeasible, leaving 22.
  On the 22 endpoints solved in both runs, exact certification went from 11 to
  20. The dropped case was not certified in the declared-row run either. The fraction is about the probe, not the shipped pipeline, which
  resolved that case.
- **Farkas:** exact certificates for all three genuinely infeasible fixtures.
- **Single runs are not proof:** one default HiGHS run reported two feasible
  cases infeasible, with no ray and so no certificate. The shipped six-attempt
  consensus returned a validated result for them.

A next interface could return: a rigorous outer bound, an exactly reconstructed
attained value, and a certified gap. This would need no new dependency for
small atom spaces, but it would use a private SciPy API.

### 10. Decision table

| Property | Status | Basis |
| --- | --- | --- |
| ORIGINAL A/B/C/D WOUND | PROVED | Truth `[1, 1]` derived; the kernel returns it with validated witnesses; exact basis certificates (gap 0) for both endpoints in the probe |
| COORDINATE-BASIS SAFETY | PROVED for factory-built objects | Enforced by construction and tested; raw coefficient vectors cannot carry a basis and remain caller-asserted |
| ROW REPRESENTATION INVARIANCE | EMPIRICALLY SUPPORTED | G1 proved; rewrite only when exact; 0 disagreements across all row re-encodings; the solver path is not proved invariant |
| OBJECTIVE REPRESENTATION INVARIANCE | FALSIFIED (strictly) | Repair acceptance is invariant by construction, and reported values move by at most `|beta| * |sum(w) - 1|`. But one case is VALID for `c` and UNRESOLVED for `-c`: a weaker, never contradictory, conclusion that still depends on the representation |
| EXACT WITNESS ATTAINMENT | UNRESOLVED | Witnesses are tolerance-feasible only; exact reconstruction works in 20/22 probe endpoints but is not shipped |
| SHARPNESS | FALSIFIED | 4 outward-beyond-band and 138 inward-within-band of 3,000 exact endpoints |
| OUTER-ENCLOSURE SAFETY | FALSIFIED (strictly) | Endpoints may lie inside the exact interval by up to their band (138 cases); none beyond band; a rigorous enclosure needs the dual bound |
| INFEASIBILITY CERTIFICATION | UNRESOLVED | The shipped kind is unanimous solver report; exact Farkas certificates work in the probe; single runs falsely report infeasible |
| STRESS RARE-PROBABILITY SAFETY | FALSIFIED | Three reproduced defects, pinned as strict xfails, not fixed |
| READY TO COMMIT NUMERICAL MEMBRANE? | UNRESOLVED (owner decision) | The exact commit tree passes everything except two sets of pinned artifacts. The evidence cards are stale because hashed sources changed. The claim-governance capsule (5 tests) passes at pristine HEAD but not with this change: the included pre-session repair moves extremal witnesses and endpoints by about 2e-17, and the capsule pins output bytes. This session's membrane adds no capsule drift; the pre-session kernel produces byte-identical outputs |

## A. Empirical findings

Case: `P(A) = 0.001`, `P(B) = 1e-11`, `P(C) = 1`, `P(D) = 1e-10` as exact marginals;
query `P(A or B or C or D)`.

The pre-patch result was `IdentificationInfeasibleError` with "cleaned LP solution
violates equality constraints by 8.274e-19". Every figure in your trace
reproduced exactly, OBSERVED in `diag_matrix.txt` / `diag_matrix.json.gz` (160 runs).

| Sense | Attempt | Outcome |
| --- | --- | --- |
| min | `highs` / `highs-ds`, presolve on or off | D row residual `7.446633e-18`, which is `74.46` allowances; scales as `1/tol` (744.3 at `1e-10`, 0.7447 at `1e-7`) |
| min | `highs-ipm` | All rows exact; strict probability vector; value 1 |
| max | `highs` / `highs-ds` | B row residual `-2.270932e-17`, which is `2271` allowances |
| max | `highs-ipm`, default `ipm_optimality_tolerance` | 1 IPM iteration and 2 crossover iterations; all rows exact; `x[2] = -8.274037099909037e-19` |
| max | clip `x[2]` to 0 | B row lands at `82.74` allowances; no normalization correction occurred |
| max | `highs-ipm` with `ipm_optimality_tolerance` `1e-10` or `1e-12` | 14 iterations; strict, valid |

Further observations, all OBSERVED:

- `highs` and `highs-ds` were bitwise identical on all 12,800 paired solves of
  the design corpus. Presolve on and off were identical on the wound.
- SciPy documents `con` as `b_eq - A_eq @ x`. In this SciPy version it is
  HiGHS' internal slack: `con` was exactly 0 while the recomputed scaled residual
  was `7.4e-8` (`_linprog_highs.py` lines 362–364).
- The pre-patch error message reported the largest *absolute* residual. That
  was the harmless C row (`1.110e-16`, 1e-7 allowances), not the failing B row
  at 2271 allowances.
- Loosening the solver tolerance to `1e-7` makes simplex "pass" only because CC's
  allowance grows with it. This was a diagnostic only, never adopted.

**Shipped kernel against pre-patch kernel.** `sweep.py` covers 4,800
constructive cases, tol `1e-9`. The pre-patch kernel came from the
byte-identical worktree; hashes are in `summary.json`.

| Kernel | Valid | Unresolved | False infeasible | Flags among valid |
| --- | --- | --- | --- | --- |
| pre-patch | 4,791 | 0 | **9** | 1 endpoint not dual-certified |
| shipped | 4,798 | 2 | **0** | 2 not dual-certified (oracle loose; see below) |

Neither kernel had a non-probability witness, a row violation, a value not
taken from its witness, or an endpoint excluding the generating law.

**Exact rational vertex enumeration.** `exact_vertex_oracle.py` covers 3,000
endpoints: all equality-only cases with K <= 3, and K = 4 with exact marginals.

| Kernel | Exact | Inward ≤ band | **Inward > band** | Outward ≤ band | **Outward > band** | Infeasible |
| --- | --- | --- | --- | --- | --- | --- |
| pre-patch | 2,406 | 262 | **1** | 310 | **17** | 2 |
| shipped | 2,462 | 247 | **0** | 280 | **11** | 0 |

The pre-patch kernel was also returning wrong "valid" endpoints. In one case
it gave a rare identified lower bound of 0 where the exact value is
`8.38e-13`, together with an upper bound off by `6e-5` relative.

## B. Mathematical reconstruction

DERIVED. For any law with `P(C) = 1`: `P(A or B or C or D) >= P(C) = 1` and `<= 1`.
So every feasible law gives 1, and the identified set is `[1, 1]` once the
feasible set is nonempty.

Constructive witness, checked in `fractions.Fraction`:

- `x[A,C] = p_A`, `x[B,C] = p_B`, `x[C,D] = p_D`
- `x[C only] = 1 - p_A - p_B - p_D`
- every other atom 0

All rows hold exactly under both semantics:

- the stored binary64 values, where `P(A) = 1152921504606847/2**60 != 1/1000`;
- the decimal intent (`Fraction(Decimal("0.001"))`).

The float rounding of that law also passes CC's strict witness check. A solver
path may therefore remain unresolved here, but it may never conclude that the
set is empty.

## C. Numerical mechanism

Atom indexing is little-endian. Atom 2 is `(A, B, C, D) = (0, 1, 0, 0)`, VERIFIED
with `atom_matrix(4)[2]`. With `x >= 0`, `P(C) = 1` forces every `C = 0` atom
(0, 1, 2, 3, 8, 9, 10, 11) to be exactly zero, individually.

The IPM satisfied `P(B) = 1e-11` through signed cancellation:
`x[2] + x[14] = -8.27e-19 + 1.0000000827e-11`. That is acceptable numerically but
is not a probability law.

The simplex failures have a different source. A basic rare atom such as
`x[12] = 9.0000007e-11` is off by about `8e-8` relative. The `0.999` atom absorbs
the difference in the simplex row, because its ulp is `1.1e-16`. The scaled rare
row has coefficient `1e10`. HiGHS checks basic solutions with absolute
tolerances and does not re-assess residuals of basic variables
([HiGHS KKT guide](https://ergo-code.github.io/HiGHS/dev/guide/kkt/)).

**The contract fracture**, DERIVED and generalized. HiGHS' bound tolerance is
absolute. CC's row allowance is `tol * |b_i|` plus roundoff. Nonnegativity
`x_j >= 0` is a zero-RHS row, so under CC's own residual policy its allowance is
about `100 * eps * |x_j|`: no negative mass is admissible. Clipping `x_j = -delta`
changes row `i` by `A_ij * delta`. Write `r_i` for the row's residual before
clipping. The clip survives iff

    |r_i + A_ij delta| <= tol |b_i| + roundoff

The fracture is not specific to rare rows. In a generated case, all three
attempts returned `x[6] = -1.00e-09`, sitting exactly at the solver tolerance.
Clipping it broke a row with RHS `0.319` at 3.13 allowances.

## D. Solver comparison matrix

`tol = 1e-9`, default IPM optimality tolerance. Values are worst-row
residual/allowance; "pre-patch" is the replayed old validator / cleaner.

| Face-reduced | Sense | `highs-ds` presolve on | `highs-ds` presolve off | `highs-ipm` presolve off | pre-patch outcome |
| --- | --- | --- | --- | --- | --- |
| no | min | D 74.46 | D 74.46 | 0 | IPM valid |
| no | max | B 2271 | B 2271 | 0, `x[2] = -8.27e-19` | clip breaks B (82.74) → false infeasible |
| yes | min | 0 | D 74.46 | 0 | — |
| yes | max | 0 | D 0.133 | 0 | — |

Face reduction removes the signed cancellation in all eight configurations.
FALSIFIED: "face reduction fixes simplex inaccuracy". Dual simplex without
presolve still misses D on the face-reduced minimum.

## E. State machine

Implemented in `src/cc/kernel/_numerics.py::solve_atom_lp`.

    for solver_tol in (tol, 1e-10 if tol > 1e-10):
      for (method, presolve) in (ds, on), (ds, off), (ipm, off):     # face-reduced bounds
        status 2                       -> SOLVER_REPORTED_INFEASIBLE (attempt)
        status != 0 or x is None       -> UNRESOLVED (attempt)
        x not finite / outside [-tol, 1+tol] / any original row outside allowance
                                       -> UNRESOLVED (attempt): not an admissible candidate
        x in [0,1] exactly             -> STRICT WITNESS: return x unchanged
        clip(x) passes every row and does not worsen v beyond its allowance
                                       -> REPAIRED WITNESS: return clip(x)
        otherwise                      -> UNRESOLVED (attempt)
    all attempts SOLVER_REPORTED_INFEASIBLE -> IdentificationInfeasibleError / FrechetClassInfeasibleError
    anything else                           -> ComputationUnresolvedError
    validated endpoints reversed beyond tol -> ComputationUnresolvedError

States now distinguished:

- solver output
- admissible candidate
- strict witness
- repaired witness
- solver-reported infeasibility
- unresolved computation

Sharpness, DERIVED and then OBSERVED. A witness satisfies rows only to
`tol * abs(rhs)`, so the LP optimizes over a relaxed polytope. Relaxation can
only widen the interval; narrowing can only come from solver suboptimality,
which the dual oracle bounds.

An endpoint that is a small difference of large rows is resolved only to about
`tol * abs(rhs)` of those rows. In the minimal case, `P(A) = 1` and
`P(B) = P(A and B) = 1 - 3.3e-10` give `[0, 3.3e-10]` for an exact `3.3e-10`.
Declaring the equivalent complements `P(not B) = 3.3e-10` gives the exact point.
That is a representation-sensitive scientific conclusion: the allowance is
relative to `abs(rhs)`, not to `1 - rhs`.

States not distinguished, and not claimed:

- certified optimum
- proved infeasibility

## F. Competing repairs, ranked by evidence

Design corpus: 4,800 dyadic constructive cases at `tol = 1e-9` (3 seeds), plus
3,200 at `1e-10`. Produced by the scratch harness in `design_experiments/`,
which used a two-sided band and argmax as options.

| Rank | Pipeline | Unresolved at `1e-9` / `1e-10` | False infeasible | Notes |
| --- | --- | --- | --- | --- |
| 1 | **face + clip + strict backend pass** (shipped) | 2 / 3 | 0 | Equal to rank 2 at both tolerances |
| 2 | face + clip + support least-squares + strict pass | 2 / 3 | 0 | Support repair adds nothing once face + strict pass exist |
| 3 | clip + support + strict pass (no face) | 3 / 4 | 0 | |
| 4 | face + clip + support (no strict pass) | 4 / – | 0 | |
| 5 | clip + strict pass | 4 / 5 | 0 | |
| 6 | face + clip | 7 / – | 0 | |
| 7 | clip only (with unresolved semantics) | 10 / – | 0 | |
| — | pre-patch kernel | — | **9 / 4** | |

The remaining candidates:

- **A, raw passthrough.** Rejected as a witness: on the wound it returns
  `-8.27e-19` probability.
- **C, clip + argmax.** Never used once in the corpus, and it fails identically
  to clipping on the wound (82.7). Removed.
- **D, support least-squares.** It repairs the wound unreduced. That makes it
  the natural fallback if face reduction were dropped, but it was not needed.
- **E, L-infinity projection LP.** Cannot be posed: `scale_rows` refuses it,
  because its right-hand sides are the raw `~1e-19` coordinates (coefficient range
  above `1e15`). This is the recursion made concrete: the repair LP is less
  well-posed than the LP it repairs.
- **G, exact rational fallback.** Researched only (section K).

The objective band, two-sided in the design corpus, rejected 63 of 1,506
otherwise-valid clip repairs. Later attempts rescued all 63. The shipped band is
one-sided, matching the min/max formulation: a lower endpoint may not rise, and
an upper endpoint may not fall, beyond the allowance.

## G. Minimal patch

- `src/cc/kernel/_numerics.py`: `ComputationUnresolvedError`, `AtomLPSolution`,
  `structurally_zero_atoms`, `solve_atom_lp`, candidate/witness checks that
  name the worst row by allowance ratio.
- `src/cc/kernel/sensitivity.py`, `src/cc/kernel/frechet_classes.py`: both LP
  paths call `solve_atom_lp`; reversed validated endpoints raise unresolved; old
  clean/validate code is removed. Explicit `highs-ds` replaces `highs`.
- `src/cc/kernel/strict.py`, `src/cc/kernel/__init__.py`: export the new error.

## H. Regression suite

- `tests/unit/kernel/test_lp_witness_semantics.py` (201 tests):
  - the wound on both paths, with exact ground truth for binary and decimal
    semantics, and the atom-2 face;
  - face-reduction cases and fixpoint;
  - every candidate state, via a scripted solver;
  - all 64 three-attempt retry sequences, plus strict-pass consensus;
  - reversed endpoints;
  - the nine pre-patch false-infeasible cases
    (`tests/fixtures/kernel/lp_false_infeasible_regressions.json`), each
    re-verified feasible in exact rationals;
  - a non-face rare case, showing the repair is not special-casing `P(C) = 1`;
  - 81 generated constructive configurations;
  - 24 event orders and equivalent encodings (equality vs. bounds, ×3 row
    scaling, redundant rows, explicit face row);
  - objective ×4 and +2 relations.
- Generated and fixture cases assert: never infeasible; strict witnesses; values
  from witnesses; endpoints bracket the generating law; each endpoint within its
  band of an exact-rational dual bound.
- Mutation check: eight targeted mutations of `_numerics.py` were each killed by
  a specific test. They were: no row check after clip, no face reduction, any
  infeasible report ⇒ infeasible, no band, two-sided band, no strict pass, raw
  signed passthrough, and an unsound face rule. The source was restored and
  verified by sha256.
- `tests/unit/kernel/test_lp_island_known_defects.py`: five strict xfails
  (constrained to `AssertionError`) pin the defects in section L. One passing
  test pins the sharp complement encoding.

## I. Other LP islands

| Question | `sensitivity` / `frechet_classes` (now) | `frechet_sensitivity` | `stress` (Wasserstein / KL) |
| --- | --- | --- | --- |
| Scaling | rows by RHS, objective range | none | none |
| Status interpretation | status 2 vs. other, consensus | any non-success ⇒ infeasible | any non-success ⇒ `RuntimeError` |
| Raw candidate validated | yes | after cleaning only | no |
| Clipping | validated clip only | yes, ±tol | yes, then `/sum` renormalization |
| Box tolerance | `tol`, candidate only; witness exact | `tol + 1000 eps` | none |
| Row feasibility | relative `residual_tolerance` | absolute `tol + 1000 eps` | none (KL budget only) |
| Numerical failure ⇒ infeasibility | no | **yes** | no (`RuntimeError`) |
| Objective checked | value from witness, band on repair | snapped to range; **midpoint collapse** | clipped value |
| Retry | 3 attempts × 2 tolerances | none | none |
| Reproduced defect | — | `[1e-11, 1e-11]` any ⇒ **[0, 0]** (truth `[1e-11, 2e-11]`) | rare marginal moved up to **107%** |

## J. Contract documentation changes

- `docs/theory/numerical_contract.md`:
  - the four objects;
  - the box-versus-row derivation;
  - the face lemma with proof;
  - the attempt/consensus table;
  - a "who guarantees what" table;
  - evidence and limits.
- `docs/api.md`: meaning of the three outcomes.
- `docs/theory/theorem_ledger.md` T4: infeasibility error = unanimous
  solver-reported infeasibility, not a Farkas certificate.
- `CHANGELOG.md`: fix and compatibility notes.

## K. Research frontier

**Release-blocking — status at handoff**

- The known wound passes.
- No negative-probability witness is returned from `identified_region` or the
  `frechet_bounds` LP.
- No malformed candidate becomes infeasibility on those paths, and retry
  semantics are separated.
- Constructive cases never become infeasible, and repairs are banded.
- The contract is documented.
- Outside these paths: `frechet_sensitivity` still converts malformed candidates
  into `IdentificationInfeasibleError`, and it and `stress` return false values
  (section L).

**Next hardening**

1. Route `frechet_sensitivity` through `solve_atom_lp` and remove its midpoint
   collapse.
2. Scale and validate the stress LP, and drop its renormalization.
3. Label active constraints with `residual_tolerance`.
4. Expose a **dual certificate** status. Tractable now: for any multipliers `y`
   and `z <= 0`, every exactly feasible `x` in `[0,1]^n` satisfies

       c @ x >= b @ y + b_ub @ z + sum_j min(0, (c - A.T y - A_ub.T z)_j)

   This can be evaluated in rationals from HiGHS marginals. All 9,596 endpoints
   of the design corpus were within their band of such a bound. That would turn
   "solver-optimal" into "certified to within gap".
5. A version matrix with the minimum dependencies (NumPy 1.26, SciPy 1.11). Not
   run: no compatible wheels exist for Python 3.14.
6. Decide on a complement-symmetric row allowance (section L, item 3).
7. Reconstruct an exact rational witness on the witness support for small atom
   spaces, then check it against the exact-rational dual bound. This would make
   rare endpoints sharp and certified. `exact_vertex_oracle.py` shows that exact
   arithmetic is cheap at these sizes.

**Long-horizon** (primary sources)

| Technique | Guarantee and fit |
| --- | --- |
| Exact rational simplex from floating-point bases — Applegate, Cook, Dash, Espinoza, *Oper. Res. Lett.* 35 (2007), [doi:10.1016/j.orl.2006.12.010](https://doi.org/10.1016/j.orl.2006.12.010) | Exact optimal solutions over the rationals. Fits CC sizes (≤ 2**10 atoms) as a test oracle; a production fallback would add a GMP-backed dependency. |
| LP iterative refinement — Gleixner, Steffy, Wolter, *INFORMS J. Comput.* (2016), [doi:10.1287/ijoc.2016.0692](https://doi.org/10.1287/ijoc.2016.0692) | Arbitrarily accurate or exact solutions via repeated limited-precision solves, as in SoPlex. |
| Precision boosting with iterative refinement — Eifler, Nicolas-Thouvenin, Gleixner, [arXiv:2311.08037](https://arxiv.org/abs/2311.08037); [SoPlex exact mode](https://soplex.zib.de/doc/html/EXACT.php) | Exact LP with fallback precision. Heavy dependency. |
| Safe bounds — Neumaier and Shcherbina, *Math. Program.* 99 (2004), [doi:10.1007/s10107-003-0433-3](https://doi.org/10.1007/s10107-003-0433-3) | Rigorous objective bounds from approximate duals with finite simple bounds, as used above. A later [review](https://www.reliable-computing.org/archive/preprints/safe-bounds-review-revision-2.pdf) reports errors in its published formulas. The bound used here was proved directly and checked in exact arithmetic. |
| Tolerance-aware precision boosting — Casablanca, Sidaway, Soudjani, Zuliani, [arXiv:2609.11721](https://arxiv.org/abs/2609.11721) (v3, 29 Oct 2026) | Conditions under which a precision-boosted simplex reaches the exact basis, plus a delta-complete certified gap. Only the abstract was read; assumptions unverified. |
| Farkas certificates | HiGHS can return dual rays, but SciPy does not expose them. Checking one in rationals, like the bound above, would turn "solver-reported" into "proved" infeasibility. |

## L. Residual wounds

Anything listed here can still produce a claim stronger than the computation earned.

1. `frechet_sensitivity.sharp_frechet_bounds` returns `[0, 0]` for `P(A or B)` with
   `P(A) = P(B) = 1e-11`. It also collapses near-equal endpoints to their
   midpoint, and its numerical failures raise `IdentificationInfeasibleError`.
   Not in `cc.kernel.strict`. Pinned by a strict xfail.
2. `stress.stress_test` claims fixed marginals but moves rare ones by 99–107%.
   Its LP runs unscaled at HiGHS default tolerances. Pinned by a strict xfail.
3. **Encoding-dependent sharpness, in the strict kernel.** *Second pass:*
   addressed by nearest-face rows. The near-one example is now exact under both
   encodings. One outcome-class disagreement remains in 3,675 re-encodings
   (VALID for `c`, UNRESOLVED for `-c`).
4. `active_constraints*` use an absolute `tol`. For `P(A)` in `[0, 1e-11]`, the
   upper bound is labelled active at `P(A) = 0`. In the strict kernel. Pinned by
   a strict xfail.
5. Optimality is the solver's claim. CC certifies attainment (inner), not
   optimality (outer). The corpus dual check passed, but the check is not
   shipped.
6. Infeasibility is unanimous solver-reported infeasibility, not a certificate.
7. *Second pass:* `_snap_to_objective_range` and the LP-path `_clip01` were
   removed. Endpoints are exactly their witnesses' values.
8. Two generated K = 5 pairwise cases with atoms near `1e-9` remain unresolved.
   That is honest, but it is a capability limit.
9. All numbers come from one platform and dependency set.

## Epistemic ledger

| Claim | Status | Evidence | Counterevidence searched | Remaining uncertainty |
| --- | --- | --- | --- | --- |
| The mixed-scale model is feasible | DERIVED, checked | Exact rational law, for binary and decimal semantics | Looked for a contradiction in rows; none | None, given the stored floats |
| The union endpoint is exactly 1 | DERIVED | `P(C) = 1` ⇒ union = 1 for every feasible law | — | None |
| Dual simplex is inaccurate on this formulation | OBSERVED | 74.46× / 2271×; identical with presolve on and off; `highs` ≡ `highs-ds` | Tolerance sweep, face reduction | Mechanism (LU on 1e10-scaled rows) is a HYPOTHESIS, not instrumented |
| IPM gives a row-feasible but signed candidate | OBSERVED | `x[2] = -8.274e-19`; rows exact | Tighter IPM optimality tolerance removes it | Why the IPM stopped after 1 iteration is not investigated (objective constant on the feasible set) |
| Clipping destroys the B marginal | OBSERVED | 82.74 allowances | — | — |
| Normalization was involved | FALSIFIED | No correction occurred; argmax never used in the corpus | — | — |
| Face reduction removes the pathology | Partly FALSIFIED | Removes the signed cancellation (8/8); does not fix ds without presolve | 4,800-case corpus | — |
| Projection is sufficient | FALSIFIED as posed | `scale_rows` refuses the repair LP | Support least-squares works instead | An unscaled or differently scaled projection is untested |
| Objective preservation is certified | No — drift only | One-sided band against the solver value | Two-sided band costs 63 repairs, all rescued | Optimality itself is uncertified (ledger row below) |
| Endpoints are near-optimal (not too narrow) | OBSERVED on corpus | 9,594/9,596 within band of an exact-rational dual bound; exact enumeration shows 0 of 3,000 inward beyond band | Exact vertex oracle | Not shipped; one environment |
| Endpoints are sharp | FALSIFIED for rare endpoints that are differences of large rows | 11 of 3,000 outward beyond band (pre-patch 17, plus 1 inward); complement encoding changes the result | Exact vertex oracle; metamorphic complement test | Owner decision on a complement-symmetric allowance |
| All-infeasible consensus is reliable enough for the public exception | DECISION | All 5 infeasible fixtures give status 2 on every attempt | No feasible corpus case got status 2 | Not a proof; Farkas check unbuilt |
| Fréchet shared the wound | OBSERVED, fixed | OR gave `FrechetClassInfeasibleError`; now `[1, 1]` | — | — |
| Other LP islands share the contract problem | OBSERVED | `frechet_sensitivity` `[0, 0]`; stress marginals 107% off; active labels | — | Not fixed here |
| No regression elsewhere | CORRECTED in the second pass | Full suite: 1,427 passed, 6 failed, 9 skipped. The capsule failures were called pre-existing because they matched the pre-session working tree. Against pristine HEAD they pass; the included pre-session repair causes them through roughly 2e-17 drift in extremal witnesses | Pristine-HEAD run; capsule byte comparison across three kernels | The capsule's expected artifacts must be regenerated |

## Reproduce

    PYTHONPATH=src python audit/2026-10-30-lp-numerical-semantics/diag_matrix.py /tmp/diag.json
    PYTHONPATH=src python audit/2026-10-30-lp-numerical-semantics/sweep.py /tmp/post.json 3
    PYTHONPATH=<pre-patch src> python audit/2026-10-30-lp-numerical-semantics/sweep.py /tmp/pre.json 3
    PYTHONPATH=src python audit/2026-10-30-lp-numerical-semantics/exact_vertex_oracle.py \
        /tmp/pre.json /tmp/post.json /tmp/exact.json
    PYTHONPATH=src python -m pytest tests/unit/kernel/test_lp_witness_semantics.py \
        tests/unit/kernel/test_lp_island_known_defects.py -o addopts=-q

## Owner exercise

Take a law in which `P(E) = 0.6` for some event and every atom is positive.
Predict first, then check with `structurally_zero_atoms`:

1. Can a solver candidate for it contain a negative atom whose clip breaks a
   row?
2. Which row would break, and by how many allowances, if the atom sits at
   `-1e-9` and the row's RHS is `0.25`?

Then explain why a passing test of that case would not show that you
understood it.
