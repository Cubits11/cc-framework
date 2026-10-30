# ruff: noqa
# Archived exploratory harness used to rank repair designs; see ../README.md.
"""Exact oracle, face reduction, repair and dual-bound experiments on the wound."""

from __future__ import annotations

from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np

import harness as h
from cc.kernel import sensitivity as s
from cc.kernel.frechet_classes import atom_matrix

G = ("A", "B", "C", "D")
P = {"A": 0.001, "B": 1e-11, "C": 1.0, "D": 1e-10}
a = s.AssumptionSet.empty(G)
for g in G:
    a = a.with_marginal_interval(g, P[g], P[g])
q = s.LinearQuery.union(G, G).coefficients
a_eq, b_eq, a_ub, b_ub = s._constraint_matrices(a)
states = atom_matrix(4)
TOL = 1e-9

print("== B. exact oracle")
for label, conv in (("binary64", lambda v: Fraction(v)),
                    ("decimal intent", lambda v: Fraction(Decimal(repr(v))))):
    pa, pb, pc, pd = (conv(P[g]) for g in G)
    law = [Fraction(0)] * 16
    law[0b0101] = pa          # A,C
    law[0b0110] = pb          # B,C
    law[0b1100] = pd          # C,D
    law[0b0100] = 1 - pa - pb - pd  # C only
    rows_exact = all(
        sum(Fraction(int(a_eq[i, j])) * law[j] for j in range(16))
        == (Fraction(1) if i == 0 else [pa, pb, pc, pd][i - 1])
        for i in range(5))
    union = sum(law[j] for j in range(16) if q[j] == 1.0)
    print(f"  {label:15} nonneg={min(law) >= 0} sum={sum(law) == 1} rows_exact={rows_exact} union={union}")
    print(f"  {'':15} P(A) exact = {pa} ({'==' if pa == Fraction(1, 1000) else '!='} 1/1000)")
# float witness from the exact construction
fw = np.zeros(16)
fw[5], fw[6], fw[12] = P["A"], P["B"], P["D"]
fw[4] = float(Fraction(1) - Fraction(P["A"]) - Fraction(P["B"]) - Fraction(P["D"]))
print("  float-rounded witness passes CC strict witness check:", h.witness_ok(fw, a_eq, b_eq, a_ub, b_ub, TOL))

print("== C. atom 2 and the C=0 face")
print("  atom 2 state (A,B,C,D) =", states[2].tolist())
print("  C=0 atoms:", [j for j in range(16) if states[j, 2] == 0])
zeros = h.structural_zeros(a_eq, b_eq, a_ub, b_ub)
print("  structural zeros (face reduction):", np.flatnonzero(zeros).tolist())

print("== F. face-reduced solver matrix")
for maximize in (False, True):
    for method in ("highs-ds", "highs-ipm"):
        for presolve in (True, False):
            r = h.solve(q, a_eq, b_eq, a_ub, b_ub, maximize=maximize, tol=TOL, method=method,
                        presolve=presolve, fixed_zero=zeros)
            x = np.asarray(r.x)
            ratios = np.abs(a_eq @ x - b_eq) / h.residual_tolerance(a_eq, b_eq, x, TOL)
            print(f"  {'max' if maximize else 'min'} {method:9} pre={presolve!s:5} st={r.status} "
                  f"min_x={x.min(): .3e} worst_ratio={ratios.max():.3g} "
                  f"witness_ok={h.witness_ok(x, a_eq, b_eq, a_ub, b_ub, TOL)} obj={q @ x!r}")

print("== repairs on the IPM upper candidate (unreduced)")
r = h.solve(q, a_eq, b_eq, a_ub, b_ub, maximize=True, tol=TOL, method="highs-ipm", presolve=False)
x = np.asarray(r.x)
print("  candidate_ok:", h.candidate_ok(x, a_eq, b_eq, a_ub, b_ub, TOL),
      " witness_ok(raw):", h.witness_ok(x, a_eq, b_eq, a_ub, b_ub, TOL))
for name, fn in (("B clip", h.repair_clip), ("C clip+argmax", h.repair_clip_argmax),
                 ("D support-lstsq", h.repair_support)):
    y = fn(x, a_eq, b_eq, a_ub, b_ub, TOL)
    ratios = np.abs(a_eq @ y - b_eq) / h.residual_tolerance(a_eq, b_eq, y, TOL)
    print(f"  {name:16} witness_ok={h.witness_ok(y, a_eq, b_eq, a_ub, b_ub, TOL)} "
          f"band_ok={h.objective_band_ok(q, x, y, TOL)} worst_ratio={ratios.max():.3g} "
          f"moved={np.flatnonzero(y != x).tolist()} min_y={y.min():.3e}")
for method in ("highs-ds", "highs-ipm"):
    y, info = h.repair_projection(x, a_eq, b_eq, a_ub, b_ub, TOL, objective=q, maximize=True,
                                  method=method)
    if y is None:
        print(f"  E projection {method}: {info}")
    else:
        print(f"  E projection {method}: {info} witness_ok={h.witness_ok(y, a_eq, b_eq, a_ub, b_ub, TOL)} "
              f"min_y={y.min():.3e}")

print("== dual bounds (rigorous, exact rational) on unreduced attempts")
for maximize in (False, True):
    for method, presolve in (("highs-ds", True), ("highs-ds", False), ("highs-ipm", False)):
        r = h.solve(q, a_eq, b_eq, a_ub, b_ub, maximize=maximize, tol=TOL, method=method,
                    presolve=presolve)
        fb, exact = h.safe_dual_bound(r, q, a_eq, b_eq, a_ub, b_ub, maximize=maximize)
        print(f"  {'max' if maximize else 'min'} {method:9} pre={presolve!s:5} "
              f"{'UB' if maximize else 'LB'}={fb!r} exact_is_1={exact == 1}")
