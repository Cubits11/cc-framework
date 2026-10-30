# ruff: noqa
# Archived exploratory harness used to rank repair designs; see ../README.md.
"""Experimental strategies for the candidate -> witness transition.

Nothing here is imported by the repository.  Each function is a hypothesis to
be falsified on the wound and on constructively feasible generated problems.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from cc.kernel._numerics import residual_tolerance, scale_objective, scale_rows

EPS = np.finfo(np.float64).eps


# --------------------------------------------------------------------------- face
def structural_zeros(a_eq, b_eq, a_ub, b_ub):
    """Exact inference: atoms forced to zero by an extreme RHS on the free support.

    With x >= 0 and sum(x) = 1 (row 0 of a_eq), a.T x is a convex combination of
    the a_j over the support.  b == max forces support onto argmax; b == min onto
    argmin.  For a.T x <= b, b == min forces argmin.  Iterate to a fixpoint.
    Comparisons are exact float comparisons on the stored declarations.
    """
    n = a_eq.shape[1]
    free = np.ones(n, dtype=bool)
    rows = [(a_eq[i], b_eq[i], "eq") for i in range(a_eq.shape[0])]
    if a_ub is not None:
        rows += [(a_ub[i], b_ub[i], "ub") for i in range(a_ub.shape[0])]
    changed = True
    while changed:
        changed = False
        for row, rhs, kind in rows:
            a = row[free]
            hi, lo = a.max(), a.min()
            kill = np.zeros(n, dtype=bool)
            if hi == lo:
                continue
            if kind == "eq" and rhs == hi:
                kill = free & (row < hi)
            elif rhs == lo:  # equality at the minimum, or a.x <= min(a)
                kill = free & (row > lo)
            if kill.any():
                free &= ~kill
                changed = True
    return ~free


# ------------------------------------------------------------------------ solving
def solve(objective, a_eq, b_eq, a_ub, b_ub, *, maximize, tol, method, presolve,
          fixed_zero=None, ipm_opt=None):
    c = scale_objective(objective)
    c = -c if maximize else c
    se, sr = scale_rows(a_eq, b_eq)
    su, sur = scale_rows(a_ub, b_ub) if a_ub is not None else (None, None)
    bounds = [(0.0, 0.0) if (fixed_zero is not None and fixed_zero[j]) else (0.0, 1.0)
              for j in range(objective.size)]
    opts = {"presolve": presolve, "primal_feasibility_tolerance": tol,
            "dual_feasibility_tolerance": tol}
    if ipm_opt is not None:
        opts["ipm_optimality_tolerance"] = ipm_opt
    return linprog(c, A_eq=se, b_eq=sr, A_ub=su, b_ub=sur, bounds=bounds,
                   method=method, options=opts)


# ---------------------------------------------------------------------- validation
def rows_ok(y, a_eq, b_eq, a_ub, b_ub, tol):
    eq = np.abs(a_eq @ y - b_eq) <= residual_tolerance(a_eq, b_eq, y, tol)
    ok = bool(np.all(eq))
    if a_ub is not None:
        ok &= bool(np.all(a_ub @ y - b_ub <= residual_tolerance(a_ub, b_ub, y, tol)))
    return ok


def candidate_ok(x, a_eq, b_eq, a_ub, b_ub, tol):
    box = tol + 100 * EPS
    return (x.ndim == 1 and np.all(np.isfinite(x)) and np.all(x >= -box)
            and np.all(x <= 1 + box) and rows_ok(x, a_eq, b_eq, a_ub, b_ub, tol))


def witness_ok(y, a_eq, b_eq, a_ub, b_ub, tol):
    return (np.all(np.isfinite(y)) and np.all(y >= 0.0) and np.all(y <= 1.0)
            and rows_ok(y, a_eq, b_eq, a_ub, b_ub, tol))


def objective_band_ok(objective, x_raw, y, tol):
    v = float(objective @ x_raw)
    allow = residual_tolerance(objective[None, :], np.array([v]), y, tol)[0]
    return abs(float(objective @ y) - v) <= allow


# ------------------------------------------------------------------------- repairs
def repair_clip(x, *_):
    return np.clip(x, 0.0, 1.0)


def repair_clip_argmax(x, *_):
    y = np.clip(x, 0.0, 1.0)
    corr = 1.0 - float(np.sum(y))
    if corr != 0.0:
        y[int(np.argmax(y))] += corr
    return y


def exact_residual(a, b, y):
    out = []
    for i in range(a.shape[0]):
        s = sum((Fraction(float(a[i, j])) * Fraction(float(y[j])) for j in range(y.size)
                 if a[i, j] != 0.0 and y[j] != 0.0), Fraction(0))
        out.append(float(Fraction(float(b[i])) - s))
    return np.asarray(out)


def repair_support(x, a_eq, b_eq, a_ub, b_ub, tol):
    """Clip, then min-norm correction on the positive support for eq rows."""
    y = np.clip(x, 0.0, 1.0)
    support = y > 0.0
    r = exact_residual(a_eq, b_eq, y)
    se, _ = scale_rows(a_eq, b_eq)
    scale = np.where(b_eq != 0.0, np.abs(b_eq), np.max(np.abs(a_eq), axis=1))
    scale = np.where(scale == 0.0, 1.0, scale)
    d, *_ = np.linalg.lstsq(se[:, support], r / scale, rcond=None)
    y = y.copy()
    y[support] += d
    return y


def repair_projection(x, a_eq, b_eq, a_ub, b_ub, tol, objective=None, maximize=None,
                      method="highs-ds"):
    """L-inf projection onto the declared polytope with an objective band."""
    n = x.size
    # variables: y (n), t (1)
    c = np.zeros(n + 1)
    c[-1] = 1.0
    eye = np.eye(n)
    a_ub_rows = [np.hstack([eye, -np.ones((n, 1))]), np.hstack([-eye, -np.ones((n, 1))])]
    b_ub_rows = [x, -x]
    if a_ub is not None:
        a_ub_rows.append(np.hstack([a_ub, np.zeros((a_ub.shape[0], 1))]))
        b_ub_rows.append(b_ub)
    if objective is not None:
        v = float(objective @ x)
        band = residual_tolerance(objective[None, :], np.array([v]), x, tol)[0]
        if maximize:
            a_ub_rows.append(np.hstack([-objective, [0.0]])[None, :])
            b_ub_rows.append(np.array([-(v - band)]))
        else:
            a_ub_rows.append(np.hstack([objective, [0.0]])[None, :])
            b_ub_rows.append(np.array([v + band]))
    A_ub = np.vstack(a_ub_rows)
    B_ub = np.concatenate(b_ub_rows)
    A_eq = np.hstack([a_eq, np.zeros((a_eq.shape[0], 1))])
    try:
        se, sr = scale_rows(A_eq, b_eq)
        su, sur = scale_rows(A_ub, B_ub)
    except ValueError as exc:
        return None, f"scale refused: {exc}"
    res = linprog(c, A_eq=se, b_eq=sr, A_ub=su, b_ub=sur,
                  bounds=[(0.0, 1.0)] * n + [(0.0, None)], method=method,
                  options={"primal_feasibility_tolerance": tol,
                           "dual_feasibility_tolerance": tol})
    if res.x is None:
        return None, f"status {res.status}"
    return np.asarray(res.x[:n]), f"status {res.status} t={res.x[-1]:.3e}"


# --------------------------------------------------------------------- dual bound
def safe_dual_bound(res, objective, a_eq, b_eq, a_ub, b_ub, *, maximize, fixed_zero=None):
    """Rigorous (exact rational) bound on the original LP from approximate duals.

    Returns a lower bound on min c.x (or an upper bound on max c.x) over the
    exact feasible set of the stored-binary declarations, using the box
    0 <= x <= 1.  Valid for ANY multipliers; quality depends on the solver.
    """
    if res.x is None or getattr(res, "eqlin", None) is None:
        return None
    # Map scaled-problem multipliers to original rows and objective.
    scale_eq = np.where(b_eq != 0.0, np.abs(b_eq), np.max(np.abs(a_eq), axis=1))
    scale_eq = np.where(scale_eq == 0.0, 1.0, scale_eq)
    shifted = objective - np.min(objective)
    span = float(np.max(shifted)) or 1.0
    sign = -1.0 if maximize else 1.0
    # scaled problem: min (sign * shifted/span).x  s.t. (A/s) x = b/s
    # multipliers y_s for scaled rows -> y = y_s / s for original rows,
    # then multiply by sign*span to target sign*shifted, then fold min(c)*simplex.
    # LP objective was sign*(c - min c)/span, so g = sign*c = span*lp + sign*min(c)*1.
    y = span * np.asarray(res.eqlin.marginals, float) / scale_eq
    y[0] += sign * float(np.min(objective))
    z = None
    if a_ub is not None:
        scale_ub = np.where(b_ub != 0.0, np.abs(b_ub), np.max(np.abs(a_ub), axis=1))
        scale_ub = np.where(scale_ub == 0.0, 1.0, scale_ub)
        z = span * np.asarray(res.ineqlin.marginals, float) / scale_ub
    # target objective for a minimization: g = sign * objective
    g = [Fraction(float(sign * v)) for v in objective]
    yF = [Fraction(float(v)) for v in y]
    # simplex row is row 0 with rhs 1; the min(c) offset is absorbed by the
    # bound computation because we use the full objective g directly.
    zF = [min(Fraction(float(v)), Fraction(0)) for v in z] if z is not None else []
    bound = sum(Fraction(float(b_eq[i])) * yF[i] for i in range(len(yF)))
    if z is not None:
        bound += sum(Fraction(float(b_ub[i])) * zF[i] for i in range(len(zF)))
    for j in range(objective.size):
        if fixed_zero is not None and fixed_zero[j]:
            continue  # x_j = 0 on every exact feasible law (face theorem)
        rj = g[j] - sum(Fraction(float(a_eq[i, j])) * yF[i] for i in range(len(yF))
                        if a_eq[i, j] != 0.0)
        if z is not None:
            rj -= sum(Fraction(float(a_ub[i, j])) * zF[i] for i in range(len(zF))
                      if a_ub[i, j] != 0.0)
        if rj < 0:
            bound += rj
    # bound is a lower bound on min g.x ; convert back
    return float(sign * bound), sign * bound
