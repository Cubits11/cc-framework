"""Solver diagnostic matrix for the A/B/C/D mixed-scale union case.

P(A) = 0.001, P(B) = 1e-11, P(C) = 1, P(D) = 1e-10; query P(A or B or C or D).
Runs HiGHS directly (not through CC) with and without exact face reduction,
records raw solver evidence, recomputed residuals in CC allowance units, and a
replay of the pre-patch CC validator/cleaner (copied verbatim below so the
replay survives that code's removal).

Usage (from the repository root):

    PYTHONPATH=src python audit/2026-10-30-lp-numerical-semantics/diag_matrix.py OUT.json
"""

from __future__ import annotations

import json
import sys

import numpy as np
from scipy.optimize import linprog

from cc.kernel import sensitivity as s
from cc.kernel._numerics import (
    residual_tolerance,
    scale_objective,
    scale_rows,
    structurally_zero_atoms,
)

LABELS = ("A", "B", "C", "D")
PROBS = {"A": 0.001, "B": 1e-11, "C": 1.0, "D": 1e-10}
ROWS = ("simplex", *LABELS)


# ---- pre-patch replay: verbatim logic of the removed _validate_lp_solution / _clean_solution
def _prepatch_effective_tol(tol):
    return float(tol + 100.0 * np.finfo(np.float64).eps)


def prepatch_validate(solution, a_eq, b_eq, tol):
    eff = _prepatch_effective_tol(tol)
    if not np.all(np.isfinite(solution)):
        return "non-finite"
    if np.any(solution < -eff):
        return "negative atom mass"
    if np.any(solution > 1.0 + eff):
        return "atom mass above 1"
    if abs(float(np.sum(solution)) - 1.0) > eff:
        return "sum"
    res = np.abs(a_eq @ solution - b_eq)
    if np.any(res > residual_tolerance(a_eq, b_eq, solution, tol)):
        return f"violates equality constraints by {float(np.max(res)):.3e}"
    return None


def prepatch_clean(solution, tol):
    eff = _prepatch_effective_tol(tol)
    cleaned = np.asarray(solution, dtype=float).copy()
    cleaned[(cleaned < 0.0) & (cleaned >= -eff)] = 0.0
    cleaned[(cleaned > 1.0) & (cleaned <= 1.0 + eff)] = 1.0
    correction = 1.0 - float(np.sum(cleaned))
    if 0.0 < abs(correction) <= eff:
        pivot = int(np.argmax(cleaned))
        cleaned[pivot] = cleaned[pivot] + correction
    return cleaned


def coefficient_range(matrix):
    nz = np.abs(matrix[matrix != 0.0])
    return [float(nz.min()), float(nz.max())]


def run(a_eq, b_eq, objective, *, maximize, method, presolve, tol, fixed, ipm_opt):
    c = scale_objective(objective)
    c = -c if maximize else c
    se, sr = scale_rows(a_eq, b_eq)
    bounds = [(0.0, 0.0) if z else (0.0, 1.0) for z in fixed]
    options = {"presolve": presolve, "primal_feasibility_tolerance": tol,
               "dual_feasibility_tolerance": tol}
    if ipm_opt is not None:
        options["ipm_optimality_tolerance"] = ipm_opt
    res = linprog(c, A_eq=se, b_eq=sr, bounds=bounds, method=method, options=options)
    rec = {
        "sense": "max" if maximize else "min", "method": method, "presolve": presolve,
        "primal_tol": tol, "dual_tol": tol, "ipm_optimality_tol": ipm_opt,
        "face_reduced": bool(np.any(fixed)), "status": int(res.status),
        "success": bool(res.success), "message": str(res.message),
        "nit": int(res.nit), "crossover_nit": getattr(res, "crossover_nit", None),
        "coefficient_range_unscaled": coefficient_range(a_eq),
        "coefficient_range_scaled": coefficient_range(se),
    }
    if res.x is None:
        return rec
    x = np.asarray(res.x, dtype=float)
    residual = a_eq @ x - b_eq
    allowance = residual_tolerance(a_eq, b_eq, x, tol)
    rec.update({
        "x_hex": [float(v).hex() for v in x],
        "objective": float(objective @ x), "min_x": float(x.min()), "max_x": float(x.max()),
        "sum_minus_1": float(np.sum(x) - 1.0),
        "negative_atoms": {int(j): float(x[j]) for j in np.flatnonzero(x < 0)},
        "residual": dict(zip(ROWS, map(float, residual), strict=True)),
        "allowance": dict(zip(ROWS, map(float, allowance), strict=True)),
        "residual_over_allowance": dict(
            zip(ROWS, map(float, np.abs(residual) / allowance), strict=True)
        ),
        "scaled_residual": dict(zip(ROWS, map(float, se @ x - sr), strict=True)),
        "highs_reported_con": [float(v) for v in res.con],
        "eqlin_marginals": [float(v) for v in res.eqlin.marginals],
        "lower_bound_marginals": [float(v) for v in res.lower.marginals],
        "upper_bound_marginals": [float(v) for v in res.upper.marginals],
        "strict_probability_vector": bool(np.all((x >= 0) & (x <= 1))),
    })
    rec["prepatch_raw"] = prepatch_validate(x, a_eq, b_eq, tol) or "valid"
    if rec["prepatch_raw"] == "valid":
        cleaned = prepatch_clean(x, tol)
        moved = np.flatnonzero(cleaned != x)
        rec["prepatch_clean_moved"] = {int(j): float(cleaned[j] - x[j]) for j in moved}
        after = np.abs(a_eq @ cleaned - b_eq) / residual_tolerance(a_eq, b_eq, cleaned, tol)
        rec["prepatch_clean_ratio"] = dict(zip(ROWS, map(float, after), strict=True))
        rec["prepatch_cleaned"] = prepatch_validate(cleaned, a_eq, b_eq, tol) or "valid"
    return rec


def main(path):
    assumptions = s.AssumptionSet.empty(LABELS)
    for label in LABELS:
        assumptions = assumptions.with_marginal_interval(label, PROBS[label], PROBS[label])
    objective = s.LinearQuery.union(LABELS, LABELS).coefficients
    a_eq, b_eq, a_ub, b_ub = s._constraint_matrices(assumptions)
    face = structurally_zero_atoms(a_eq, b_eq, a_ub, b_ub)
    none = np.zeros_like(face)
    runs = []
    for fixed in (none, face):
        for maximize in (False, True):
            for method in ("highs", "highs-ds", "highs-ipm"):
                for presolve in (True, False):
                    for tol in (1e-10, 1e-9, 1e-8, 1e-7):
                        for ipm in ((None, 1e-10, 1e-12) if method == "highs-ipm" else (None,)):
                            runs.append(run(a_eq, b_eq, objective, maximize=maximize,
                                            method=method, presolve=presolve, tol=tol,
                                            fixed=fixed, ipm_opt=ipm))
    with open(path, "w") as handle:
        json.dump({"structural_zero_atoms": np.flatnonzero(face).tolist(), "runs": runs},
                  handle, indent=1)
    for r in runs:
        if "residual_over_allowance" not in r:
            continue
        worst = max(r["residual_over_allowance"], key=r["residual_over_allowance"].get)
        print(f"face={r['face_reduced']!s:5} {r['sense']} {r['method']:9} pre={r['presolve']!s:5} "
              f"tol={r['primal_tol']:.0e} ipm={r['ipm_optimality_tol']!s:6} min_x={r['min_x']: .3e} "
              f"worst={worst}:{r['residual_over_allowance'][worst]:.4g} "
              f"prepatch={r['prepatch_raw']}/{r.get('prepatch_cleaned', '-')}")


if __name__ == "__main__":
    main(sys.argv[1])
