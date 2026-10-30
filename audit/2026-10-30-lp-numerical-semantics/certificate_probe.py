"""Research probe: exact basis reconstruction, dual certification, and Farkas rays.

This file is not production code. It uses SciPy's bundled HiGHS binding
(``scipy.optimize._highspy``), which is a private API. No dependency is added.

For each LP:

1. Solve the row-scaled LP with HiGHS and read the final basis. Basis status is
   unchanged by positive row scaling.
2. Fix nonbasic columns at their bound and keep the rows whose slack is
   nonbasic. Solve that square system for the basic columns in Fractions over
   the stored binary64 (unscaled) rows. Then verify every row and bound exactly.
3. Solve ``B.T y = c_B`` exactly. Check reduced-cost and multiplier signs. If they
   hold, the primal and dual objectives are equal: an exact optimum. Otherwise
   any ``(y, z <= 0)`` still gives a rigorous bound, and so a certified gap.
4. For a HiGHS-infeasible LP, test the dual ray (either sign) as an exact Farkas
   certificate. For the box ``[0, 1]``: with ``g = A_eq.T y + A_ub.T z`` and
   ``z >= 0``, every feasible ``x`` satisfies ``g @ x <= b @ y + b_ub @ z``. So
   ``sum_j min(0, g_j) > b @ y + b_ub @ z`` proves that no feasible ``x`` exists.

Usage (from the repository root):

    PYTHONPATH=src python audit/2026-10-30-lp-numerical-semantics/certificate_probe.py PRE.json POST.json ORACLE.json OUT.json
"""

from __future__ import annotations

import gzip
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize._highspy import _core

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exact_vertex_oracle as ev
import sweep as sw

from cc.kernel import sensitivity as s
from cc.kernel._numerics import nearest_face_rows, scale_objective, scale_rows

NEAREST_FACE = False  # set by the CLI flag --nearest-face

INF = float("inf")
BASIC = _core.HighsBasisStatus.kBasic
UPPER = _core.HighsBasisStatus.kUpper


def highs_solve(objective, a_eq, b_eq, a_ub, b_ub, *, maximize):
    if NEAREST_FACE:
        a_eq, b_eq = nearest_face_rows(a_eq, b_eq)
        if a_ub is not None:
            a_ub, b_ub = nearest_face_rows(a_ub, b_ub)
    rows = a_eq if a_ub is None else np.vstack([a_eq, a_ub])
    rhs = b_eq if a_ub is None else np.concatenate([b_eq, b_ub])
    scaled, scaled_rhs = scale_rows(rows, rhs)
    n_eq = a_eq.shape[0]
    lower = np.where(np.arange(rows.shape[0]) < n_eq, scaled_rhs, -INF)
    cost = scale_objective(objective) * (-1.0 if maximize else 1.0)
    h = _core._Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("primal_feasibility_tolerance", 1e-9)
    h.setOptionValue("dual_feasibility_tolerance", 1e-9)
    n = objective.size
    h.addCols(n, cost, np.zeros(n), np.ones(n), 0, np.zeros(n, np.int32), np.zeros(0, np.int32), np.zeros(0))
    csr_rows, csr_cols = np.nonzero(scaled)
    starts = np.searchsorted(csr_rows, np.arange(rows.shape[0])).astype(np.int32)
    h.addRows(rows.shape[0], lower, scaled_rhs, csr_rows.size, starts,
              csr_cols.astype(np.int32), scaled[csr_rows, csr_cols])
    h.run()
    return h, rows, rhs, n_eq


def solve_exact(matrix, rhs):
    """Unique solution of a square rational system, or None."""
    m = len(matrix)
    aug = [[*row, b] for row, b in zip(matrix, rhs, strict=True)]
    for col in range(m):
        pivot = next((i for i in range(col, m) if aug[i][col] != 0), None)
        if pivot is None:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        head = aug[col][col]
        aug[col] = [v / head for v in aug[col]]
        for i in range(m):
            if i != col and aug[i][col] != 0:
                f = aug[i][col]
                aug[i] = [u - f * v for u, v in zip(aug[i], aug[col], strict=True)]
    return [aug[i][m] for i in range(m)]


def certify(objective, a_eq, b_eq, a_ub, b_ub, *, maximize):
    h, rows, rhs, n_eq = highs_solve(objective, a_eq, b_eq, a_ub, b_ub, maximize=maximize)
    status = h.modelStatusToString(h.getModelStatus())
    A = [[Fraction(float(v)) for v in r] for r in rows]
    b = [Fraction(float(v)) for v in rhs]
    sign = -1 if maximize else 1
    g = [Fraction(float(v)) * sign for v in objective]
    n, m = objective.size, rows.shape[0]
    if status == "Infeasible":
        _, has_ray, ray = h.getDualRay()
        if not has_ray:
            return {"status": status, "farkas": "no ray"}
        scale = np.where(rhs != 0.0, np.abs(rhs), np.max(np.abs(rows), axis=1))
        for flip in (1.0, -1.0):
            y = [Fraction(float(flip * v / s_)) for v, s_ in zip(ray, scale, strict=True)]
            y = [v if i < n_eq else max(v, Fraction(0)) for i, v in enumerate(y)]
            gvec = [sum((A[i][j] * y[i] for i in range(m)), Fraction(0)) for j in range(n)]
            lhs = sum((min(Fraction(0), v) for v in gvec), Fraction(0))
            if lhs > sum((b[i] * y[i] for i in range(m)), Fraction(0)):
                return {"status": status, "farkas": "EXACT CERTIFICATE"}
        return {"status": status, "farkas": "ray does not certify in exact arithmetic"}
    basis = h.getBasis()
    cols = list(basis.col_status)
    row_status = list(basis.row_status)
    basic = [j for j in range(n) if cols[j] == BASIC]
    fixed = {j: (Fraction(1) if cols[j] == UPPER else Fraction(0)) for j in range(n) if cols[j] != BASIC}
    active = [i for i in range(m) if row_status[i] != BASIC]
    out = {"status": status, "basic_cols": len(basic), "active_rows": len(active)}
    if len(active) != len(basic):
        out["reconstruction"] = "non-square basis"
        return out
    sub = [[A[i][j] for j in basic] for i in active]
    target = [b[i] - sum((A[i][j] * v for j, v in fixed.items()), Fraction(0)) for i in active]
    xb = solve_exact(sub, target)
    if xb is None:
        out["reconstruction"] = "singular basis"
        return out
    x = [fixed.get(j, Fraction(0)) for j in range(n)]
    for j, v in zip(basic, xb, strict=True):
        x[j] = v
    lhs = [sum((A[i][j] * x[j] for j in range(n)), Fraction(0)) for i in range(m)]
    primal_ok = all(0 <= v <= 1 for v in x) and all(
        lhs[i] == b[i] if i < n_eq else lhs[i] <= b[i] for i in range(m)
    )
    value = sum((Fraction(float(c)) * v for c, v in zip(objective, x, strict=True)), Fraction(0))
    out.update({"exact_vertex_feasible": primal_ok, "exact_vertex_value": float(value)})
    y_active = solve_exact([[A[i][j] for i in active] for j in basic], [g[j] for j in basic])
    if y_active is None:
        out["dual"] = "singular"
        return out
    y = [Fraction(0)] * m
    for i, v in zip(active, y_active, strict=True):
        y[i] = v
    reduced = [g[j] - sum((A[i][j] * y[i] for i in range(m)), Fraction(0)) for j in range(n)]
    dual_ok = all(
        reduced[j] >= 0 if cols[j] != UPPER else reduced[j] <= 0 for j in fixed
    ) and all(y[i] <= 0 for i in range(n_eq, m))
    z = [y[i] if i < n_eq else min(y[i], Fraction(0)) for i in range(m)]
    bound = sum((b[i] * z[i] for i in range(m)), Fraction(0))
    for j in range(n):
        r = g[j] - sum((A[i][j] * z[i] for i in range(m)), Fraction(0))
        bound += min(r, Fraction(0))
    bound = sign * bound
    out["dual_feasible_exact"] = dual_ok
    out["rigorous_bound"] = float(bound)
    out["certified_gap"] = float(abs(value - bound)) if primal_ok else None
    out["exact_optimum_certified"] = bool(primal_ok and dual_ok and value == bound)
    return out


def main(pre_path, post_path, oracle_path, out_path):
    del pre_path, post_path
    cases = []
    labels = ("A", "B", "C", "D")
    wound = s.AssumptionSet.empty(labels)
    for g, p in zip(labels, (0.001, 1e-11, 1.0, 1e-10), strict=True):
        wound = wound.with_marginal_interval(g, p, p)
    cases.append(("wound union", wound, s.LinearQuery.union(labels, labels).coefficients))
    near_one = float.fromhex("0x1.fffffffd2dfe6p-1")
    comp = (s.AssumptionSet.empty(("A", "B")).with_marginal_interval("A", 1.0, 1.0)
            .with_marginal_interval("B", near_one, near_one)
            .with_pairwise_joint_interval("A", "B", near_one, near_one))
    cases.append(("near-one complement", comp, np.asarray([0.0, 1.0, 0.0, 0.0])))
    if oracle_path.endswith(".gz"):
        with gzip.open(oracle_path) as handle:
            oracle = json.loads(handle.read())
    else:
        oracle = json.loads(Path(oracle_path).read_text())
    for row in oracle["rows"]:
        post = row.get("post")
        if not isinstance(post, dict) or not any(c.endswith("beyond_band") for c in post["class"]):
            continue
        rng = np.random.default_rng([row["K"], sum(map(ord, row["family"])), row["rarity"],
                                     sum(map(ord, row["decl"])), row["seed"]])
        m = sw.dyadic_law(rng, row["K"], row["family"], row["rarity"])
        names, a = sw.declarations(rng, row["K"], m, row["decl"])
        obj = sw.queries(rng, names)[row["query"]]
        key = f"K{row['K']} {row['family']} 1e-{row['rarity']} {row['decl']} s{row['seed']} {row['query']}"
        cases.append((key, a, obj))
    infeasible = [
        ("conflicting marginals", s.AssumptionSet.empty(("A", "B")).with_marginal_interval("A", .8, .8).with_marginal_interval("A", .2, .2)),
        ("rare conflict", s.AssumptionSet.empty(("A", "B")).with_marginal_interval("A", 1e-11, 1e-11).with_pairwise_joint_interval("A", "B", 2e-11, 2e-11)),
        ("monotone conflict", s.AssumptionSet.empty(("A", "B")).with_monotonicity("A", "B").with_marginal_interval("A", .7, .7).with_marginal_interval("B", .4, .4)),
    ]
    results = []
    for key, a, obj in cases:
        a_eq, b_eq, a_ub, b_ub = s._constraint_matrices(a)
        exact = None
        if a_ub is None and a_eq.shape[1] <= 16:
            lo, hi = ev.exact_range([[Fraction(float(v)) for v in r] for r in a_eq],
                                    [Fraction(float(v)) for v in b_eq],
                                    [Fraction(float(v)) for v in obj])
            exact = (float(lo), float(hi))
        for mx in (False, True):
            r = certify(obj, a_eq, b_eq, a_ub, b_ub, maximize=mx)
            r.update({"case": key, "sense": "max" if mx else "min",
                      "exact_oracle": None if exact is None else exact[mx]})
            results.append(r)
    for key, a in infeasible:
        a_eq, b_eq, a_ub, b_ub = s._constraint_matrices(a)
        r = certify(np.asarray([0.0, 1.0, 0.0, 1.0]), a_eq, b_eq, a_ub, b_ub, maximize=False)
        r["case"] = key
        results.append(r)
    Path(out_path).write_text(json.dumps(results, indent=1, default=str))
    for r in results:
        print({k: r[k] for k in r if k in ("case", "sense", "status", "exact_vertex_value", "exact_oracle",
                                           "exact_vertex_feasible", "dual_feasible_exact",
                                           "exact_optimum_certified", "certified_gap", "farkas",
                                           "reconstruction")})


if __name__ == "__main__":
    NEAREST_FACE = "--nearest-face" in sys.argv
    main(*[a for a in sys.argv[1:] if a != "--nearest-face"][:4])
