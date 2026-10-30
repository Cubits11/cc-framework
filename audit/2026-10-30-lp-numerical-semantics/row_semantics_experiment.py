"""Row semantics A/B/C and repair-band sidedness through the shipped pipeline.

Row policies (``C`` is shipped since this experiment; ``A`` was shipped before):

- ``A``: allowance ``tol * |rhs| + roundoff`` on rows as declared.
- ``B``: allowance ``tol * min(rhs - min(row), max(row) - rhs) + roundoff`` when
  the RHS lies inside the row's simplex activity range; otherwise as ``A``.
- ``C``: each row ``a @ x (= or <=) b`` is replaced by ``(a - m) @ x (= or <=) b - m``.
  ``m`` is the row extreme nearer to ``b``. On the simplex the two are the same
  set, so the senses are unchanged. The replacement is made only when every
  subtraction is exact in binary64; otherwise the declared row is kept. The
  solver and validation then see the near-face representative under ``A``.

The first run of this script compared a one-sided band (``one``) with a
two-sided one (``two``) at source with the one-sided band shipped; outcomes
were identical (README). The shipped band is now the symmetric two-sided
measure, so ``band`` is recorded but no longer changes behaviour.

Usage (from the repository root), one process per policy:

    PYTHONPATH=src python audit/2026-10-30-lp-numerical-semantics/row_semantics_experiment.py C final OUT.json
"""

from __future__ import annotations

import collections
import itertools
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exact_vertex_oracle as ev
import sweep as sw

from cc.kernel import _numerics
from cc.kernel import sensitivity as s

EPS = float(np.finfo(np.float64).eps)
TOL = 1e-9
SHIPPED_TOLERANCE = _numerics.residual_tolerance
SHIPPED_MATRICES = s._constraint_matrices
SHIPPED_NEAREST_FACE = _numerics.nearest_face_rows
SHIPPED_SOLVE = s.solve_atom_lp
SHIPPED_WITNESS = _numerics._probability_witness
STATS: collections.Counter[str] = collections.Counter()
ENDPOINTS: list[tuple[str, bool, float, bool]] = []


def nearest_face_tolerance(matrix, rhs, solution, tol):
    low, high = matrix.min(axis=1), matrix.max(axis=1)
    inside = (high > low) & (rhs >= low) & (rhs <= high)
    scale = np.where(inside, np.minimum(rhs - low, high - rhs), np.abs(rhs))
    return tol * scale + 100.0 * EPS * (np.abs(matrix) @ np.abs(solution) + np.abs(rhs))


def nearest_face_rows(matrix, rhs):
    if matrix is None:
        return matrix, rhs
    rows, values = matrix.copy(), rhs.copy()
    for i in range(matrix.shape[0]):
        a, b = matrix[i], float(rhs[i])
        low, high = float(a.min()), float(a.max())
        if not (high > low and low <= b <= high):
            continue
        shift = low if b - low <= high - b else high
        if shift == 0.0:
            STATS["row_already_near_face"] += 1
            continue
        a_new, b_new = a - shift, b - shift
        exact = Fraction(b_new) == Fraction(b) - Fraction(shift) and all(
            Fraction(float(u)) == Fraction(float(v)) - Fraction(shift)
            for u, v in zip(a_new, a, strict=True)
        )
        if not exact:
            STATS["row_shift_inexact_kept"] += 1
            continue
        STATS["row_shifted_to_near_face"] += 1
        rows[i], values[i] = a_new, b_new
    return rows, values


def canonical_matrices(assumptions):
    a_eq, b_eq, a_ub, b_ub = SHIPPED_MATRICES(assumptions)
    a_eq, b_eq = nearest_face_rows(a_eq, b_eq)
    a_ub, b_ub = nearest_face_rows(a_ub, b_ub)
    return a_eq, b_eq, a_ub, b_ub


def recording_solve(*args, **kwargs):
    solved = SHIPPED_SOLVE(*args, **kwargs)
    ENDPOINTS.append((solved.method, solved.presolve, solved.solver_tol, solved.clipped))
    return solved


def recording_witness(*args, **kwargs):
    witness, defect = SHIPPED_WITNESS(*args, **kwargs)
    if defect is not None:
        STATS["clip_rejected_by_rows" if "breaks" in defect else "clip_rejected_by_band"] += 1
    elif witness is not args[0]:
        STATS["clip_accepted"] += 1
    return witness, defect


def install(row: str, band: str) -> None:
    del band
    _numerics.residual_tolerance = nearest_face_tolerance if row == "B" else SHIPPED_TOLERANCE
    # C is the shipped rewrite inside solve_atom_lp; A and B solve declared rows.
    _numerics.nearest_face_rows = (
        SHIPPED_NEAREST_FACE if row == "C" else (lambda matrix, rhs: (matrix, rhs))
    )
    s._constraint_matrices = SHIPPED_MATRICES
    _numerics._probability_witness = recording_witness
    s.solve_atom_lp = recording_solve


def identify(assumptions, coefficients):
    try:
        r = s.identified_region(s.LinearQuery("q", coefficients), assumptions, feasibility_tol=TOL)
    except s.IdentificationInfeasibleError:
        return "INFEASIBLE", None
    except s.ComputationUnresolvedError:
        return "UNRESOLVED", None
    original = SHIPPED_MATRICES(assumptions)
    for w in (r.lower_solution, r.upper_solution):
        a_eq, b_eq, a_ub, b_ub = original
        if np.any(np.abs(a_eq @ w - b_eq) > SHIPPED_TOLERANCE(a_eq, b_eq, w, TOL)) or (
            a_ub is not None and np.any(a_ub @ w - b_ub > SHIPPED_TOLERANCE(a_ub, b_ub, w, TOL))
        ):
            STATS["declared_row_outside_policy_A"] += 1
    return "VALID", (r.lower_bound, r.upper_bound)


def face_band(value: float) -> float:
    return TOL * max(0.0, min(abs(value), abs(1.0 - value))) + 200.0 * EPS


def exact_float_rows(rows):
    return all(Fraction(float(v)) == v for v in rows)


def encodings(assumptions):
    """Exact-equivalent encodings of an equality-only assumption set."""
    labels = assumptions.guardrails
    a_eq, b_eq, _, _ = SHIPPED_MATRICES(assumptions)
    rows = [(a_eq[i], float(b_eq[i])) for i in range(1, a_eq.shape[0])]
    ones = np.ones(a_eq.shape[1])

    def build(transformed):
        built = s.AssumptionSet.empty(labels)
        for k, (a, b) in enumerate(transformed):
            built = built.with_linear_constraint(f"r{k}", a, "==", b)
        return built

    out = {"paired_bounds": assumptions, "equality": build(rows)}
    out["times_4"] = build([(4.0 * a, 4.0 * b) for a, b in rows])
    out["sign_flip"] = build([(-a, -b) for a, b in rows])
    shifted = [(a + 1.0, b + 1.0) for a, b in rows]
    if all(Fraction(b2) == Fraction(b) + 1 for (_, b), (_, b2) in zip(rows, shifted, strict=True)):
        out["plus_simplex"] = build(shifted)
    else:
        STATS["plus_simplex_not_representable"] += 1
    complements = [(ones - a, 1.0 - b) for a, b in rows]
    exact_complements = [
        (ca, cb)
        for (a, b), (ca, cb) in zip(rows, complements, strict=True)
        if Fraction(cb) == 1 - Fraction(b)
    ]
    if len(exact_complements) == len(rows):
        out["complement"] = build(complements)
    else:
        STATS["complement_not_representable"] += 1
    out["redundant_complements"] = build(rows + exact_complements)
    return out


def metamorphic(bases):
    comparisons = disagreements = plain_disagreements = 0
    worst = []
    for key, assumptions, coefficients, exact in bases:
        base_outcome, base_value = identify(assumptions, coefficients)
        variants = {name: (enc, coefficients, None) for name, enc in encodings(assumptions).items()}
        if np.all(np.isin(coefficients, (0.0, 1.0))):
            eq = variants["equality"][0]
            variants["objective_x4"] = (eq, 4.0 * coefficients, lambda lo, hi: (lo / 4.0, hi / 4.0))
            variants["objective_plus_2"] = (eq, coefficients + 2.0, lambda lo, hi: (lo - 2.0, hi - 2.0))
            variants["objective_negated"] = (eq, -coefficients, lambda lo, hi: (-hi, -lo))
        for name, (enc, coeffs, back) in variants.items():
            if name == "paired_bounds":
                continue
            outcome, value = identify(enc, coeffs)
            if value is not None and back is not None:
                value = back(*value)
            comparisons += 1
            if outcome != base_outcome:
                disagreements += 1
                plain_disagreements += 1
                worst.append((float("inf"), name, key, base_outcome, outcome))
                continue
            if value is None:
                continue
            gap = max(abs(value[0] - base_value[0]), abs(value[1] - base_value[1]))
            if gap > max(face_band(exact[0]), face_band(exact[1])):
                disagreements += 1
                worst.append((gap, name, key, base_value, value))
            if gap > TOL * max(abs(exact[0]), abs(exact[1])) + 200.0 * EPS:
                plain_disagreements += 1
    worst.sort(key=lambda item: -item[0])
    return comparisons, disagreements, plain_disagreements, [str(w) for w in worst[:8]]


def targeted_bases():
    near_one = float.fromhex("0x1.fffffffd2dfe6p-1")
    rare = 1e-11
    near_one_rare = 1.0 - 2.0**-36
    cases = []
    for name, assumptions in (
        ("complement_near_one", s.AssumptionSet.empty(("A", "B"))
         .with_marginal_interval("A", 1.0, 1.0)
         .with_marginal_interval("B", near_one, near_one)
         .with_pairwise_joint_interval("A", "B", near_one, near_one)),
        ("rare_near_zero", s.AssumptionSet.empty(("A", "B"))
         .with_marginal_interval("A", rare, rare).with_marginal_interval("B", 0.5, 0.5)),
        ("rare_near_one", s.AssumptionSet.empty(("A", "B"))
         .with_marginal_interval("A", near_one_rare, near_one_rare)
         .with_marginal_interval("B", 0.5, 0.5)),
    ):
        a_eq, b_eq, _, _ = SHIPPED_MATRICES(assumptions)
        A = [[Fraction(float(v)) for v in row] for row in a_eq]
        b = [Fraction(float(v)) for v in b_eq]
        for qname, q in (("A_and_not_B", np.asarray([0.0, 1.0, 0.0, 0.0])),
                         ("not_A", np.asarray([1.0, 0.0, 1.0, 0.0])),
                         ("A_or_B", np.asarray([0.0, 1.0, 1.0, 1.0]))):
            lo, hi = ev.exact_range(A, b, [Fraction(float(v)) for v in q])
            cases.append(((name, qname), assumptions, q, (float(lo), float(hi))))
    return cases


def main(row: str, band: str, out_path: str) -> None:
    sw.DUAL = False
    install(row, band)
    outcomes: collections.Counter[str] = collections.Counter()
    strategy: collections.Counter[str] = collections.Counter()
    oracle: collections.Counter[str] = collections.Counter()
    bases = []
    for k_events, fam, k, decl, seed in itertools.product(
        (2, 3, 4, 5), sw.FAMILIES, sw.RARITY, sw.DECLS, range(3)
    ):
        rng = np.random.default_rng([k_events, sum(map(ord, fam)), k, sum(map(ord, decl)), seed])
        m = sw.dyadic_law(rng, k_events, fam, k)
        names, assumptions = sw.declarations(rng, k_events, m, decl)
        law = [Fraction(v, sw.TOTAL) for v in m]
        enumerable = (k_events <= 3 and decl in ("exact", "pair")) or (k_events == 4 and decl == "exact")
        exact_rows = None
        if enumerable:
            a_eq, b_eq, _, _ = SHIPPED_MATRICES(assumptions)
            exact_rows = ([[Fraction(float(v)) for v in r] for r in a_eq], [Fraction(float(v)) for v in b_eq])
        for qname, obj in sw.queries(rng, names).items():
            before = len(ENDPOINTS)
            res = sw.run_case(assumptions, obj, law, TOL)
            outcomes[res["outcome"]] += 1
            for f in res.get("flags", ()):
                outcomes[f"flag:{f}"] += 1
            for method, presolve, solver_tol, clipped in ENDPOINTS[before:]:
                attempt = (method, presolve)
                stage = "strict_tol_pass" if solver_tol < TOL else (
                    "first_attempt" if attempt == _numerics.LP_ATTEMPTS[0] else "later_attempt")
                strategy[stage] += 1
                strategy["clipped" if clipped else "unclipped"] += 1
            if exact_rows is None:
                continue
            lo, hi = ev.exact_range(*exact_rows, [Fraction(float(v)) for v in obj])
            if res["outcome"] != "VALID":
                oracle[res["outcome"]] += 2
            else:
                oracle[ev.classify(res["lower"], lo, lower=True)] += 1
                oracle[ev.classify(res["upper"], hi, lower=False)] += 1
            if k_events <= 3 and seed == 0 and decl in ("exact", "pair"):
                bases.append(((k_events, fam, k, decl, qname), assumptions, obj, (float(lo), float(hi))))
    comparisons, disagreements, plain, worst = metamorphic(bases + targeted_bases())
    targeted = {}
    for key, assumptions, q, exact in targeted_bases():
        targeted["/".join(key)] = {"exact": exact, "result": identify(assumptions, q)}
    result = {
        "row_policy": row, "band": band, "sweep_outcomes": dict(outcomes),
        "exact_oracle": dict(oracle), "solver_strategy": dict(strategy),
        "metamorphic": {"comparisons": comparisons, "disagree_face_band": disagreements,
                        "disagree_rhs_band": plain, "worst": worst},
        "targeted": targeted, "stats": dict(STATS),
    }
    Path(out_path).write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({k: v for k, v in result.items() if k != "targeted"}, default=str)[:1500])


if __name__ == "__main__":
    main(*sys.argv[1:4])
