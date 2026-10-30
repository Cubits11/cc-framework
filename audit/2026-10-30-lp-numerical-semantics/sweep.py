"""Constructively feasible LP sweep against whichever ``cc`` is on PYTHONPATH.

Every generated law is dyadic (integer numerators over 2**52), so each declared
marginal, pairwise joint, and interval endpoint is an exact binary64 image of
the law's moments and the law is an exact feasible witness of the declarations.

Usage (from the repository root):

    PYTHONPATH=src python audit/2026-10-30-lp-numerical-semantics/sweep.py OUT.json

The allowed outcomes for a feasible declaration are a witnessed result or an
unresolved computation. ``INFEASIBLE`` is a false claim by construction.
"""

from __future__ import annotations

import collections
import itertools
import json
import platform
import sys
import time
from fractions import Fraction

import numpy as np
import scipy
from scipy.optimize import linprog

import cc.kernel.sensitivity as s
from cc.kernel._numerics import residual_tolerance, scale_objective, scale_rows

TOTAL = 1 << 52
EPS = float(np.finfo(np.float64).eps)
FAMILIES = ("dirichlet", "rare", "face1", "face0", "sparse")
RARITY = (3, 6, 9, 11, 12)
DECLS = ("exact", "pair", "interval", "mixed")
Unresolved = getattr(s, "ComputationUnresolvedError", None)
DUAL = True  # exact-rational dual oracle; experiments may disable it for speed


def dyadic_law(rng: np.random.Generator, k_events: int, family: str, k: int) -> list[int]:
    n = 1 << k_events
    w = np.zeros(n)
    if family == "dirichlet":
        w = rng.dirichlet(np.ones(n))
    elif family == "rare":
        bulk = rng.choice(n, size=max(1, n // 4), replace=False)
        w[bulk] = rng.dirichlet(np.ones(bulk.size))
        rare = rng.choice(np.setdiff1d(np.arange(n), bulk), size=max(1, n // 3), replace=False)
        w[rare] = 10.0 ** (-k - rng.uniform(0, 1, size=rare.size))
    elif family in ("face1", "face0"):
        e = int(rng.integers(k_events))
        bit = 1 if family == "face1" else 0
        allowed = np.flatnonzero(((np.arange(n) >> e) & 1) == bit)
        bulk = rng.choice(allowed, size=max(1, allowed.size // 2), replace=False)
        w[bulk] = rng.dirichlet(np.ones(bulk.size))
        rest = np.setdiff1d(allowed, bulk)
        if rest.size:
            rare = rng.choice(rest, size=max(1, rest.size // 2), replace=False)
            w[rare] = 10.0 ** (-k - rng.uniform(0, 1, size=rare.size))
    elif family == "sparse":
        sup = rng.choice(n, size=int(rng.integers(2, min(n, k_events + 2) + 1)), replace=False)
        w[sup] = rng.dirichlet(np.ones(sup.size))
        w[sup[-1]] = 10.0 ** (-k)
    m = [int(v * TOTAL) if v * TOTAL >= 1 else int(v > 0) for v in w]
    m[int(np.argmax(w))] += TOTAL - sum(m)
    assert min(m) >= 0 and sum(m) == TOTAL
    return m


def exact_float(numerator: int) -> float:
    value = float(Fraction(numerator, TOTAL))
    assert Fraction(value) == Fraction(numerator, TOTAL)
    return value


def declarations(rng, k_events, m, decl):
    names = tuple("ABCDEFG"[:k_events])
    atoms = range(1 << k_events)
    a = s.AssumptionSet.empty(names)
    for i, g in enumerate(names):
        p = exact_float(sum(m[j] for j in atoms if (j >> i) & 1))
        if decl in ("exact", "pair") or (decl == "mixed" and i % 2 == 0):
            a = a.with_marginal_interval(g, p, p)
        else:
            lo = p * (1.0 - float(rng.uniform(0.0, 0.5)))
            hi = min(1.0, p * (1.0 + float(rng.uniform(0.0, 0.5))) + (1e-12 if p == 0 else 0.0))
            assert lo <= p <= hi
            a = a.with_marginal_interval(g, lo, hi)
    if decl in ("pair", "mixed"):
        pairs = list(itertools.combinations(range(k_events), 2))
        for t in rng.choice(len(pairs), size=min(len(pairs), k_events), replace=False):
            i, j = pairs[t]
            pij = exact_float(sum(m[u] for u in atoms if (u >> i) & 1 and (u >> j) & 1))
            a = a.with_pairwise_joint_interval(names[i], names[j], pij, pij)
    return names, a


def queries(rng, names):
    n = 1 << len(names)
    pred = np.zeros(n)
    pred[rng.choice(n, size=max(1, n // 3), replace=False)] = 1.0
    return {
        "union": s.LinearQuery.union(names, names).coefficients,
        "inter": s.LinearQuery.intersection(names, names).coefficients,
        "marg0": s.LinearQuery.marginal(names, names[0]).coefficients,
        "pred": pred,
    }


def rigorous_bound(objective, a_eq, b_eq, a_ub, b_ub, *, maximize):
    """Exact-rational bound on the optimum from any HiGHS multipliers (see contract)."""
    sign = -1.0 if maximize else 1.0
    span = float(np.max(objective - np.min(objective))) or 1.0
    eq_scale = np.where(b_eq != 0.0, np.abs(b_eq), np.max(np.abs(a_eq), axis=1))
    eq_scale = np.where(eq_scale == 0.0, 1.0, eq_scale)
    se, sr = scale_rows(a_eq, b_eq)
    su, sur = (None, None) if a_ub is None else scale_rows(a_ub, b_ub)
    ub_scale = None
    if a_ub is not None:
        ub_scale = np.where(b_ub != 0.0, np.abs(b_ub), np.max(np.abs(a_ub), axis=1))
        ub_scale = np.where(ub_scale == 0.0, 1.0, ub_scale)
    goal = [Fraction(float(sign * v)) for v in objective]
    best = None
    for method, presolve in itertools.product(("highs-ds", "highs-ipm"), (True, False)):
        res = linprog(sign * scale_objective(objective), A_eq=se, b_eq=sr, A_ub=su, b_ub=sur,
                      bounds=[(0.0, 1.0)] * objective.size, method=method,
                      options={"presolve": presolve, "primal_feasibility_tolerance": 1e-10,
                               "dual_feasibility_tolerance": 1e-10})
        if res.status != 0:
            continue
        y = span * np.asarray(res.eqlin.marginals, float) / eq_scale
        y[0] += sign * float(np.min(objective))
        yq = [Fraction(float(v)) for v in y]
        bound = sum((Fraction(float(b_eq[i])) * yq[i] for i in range(len(yq))), Fraction(0))
        zq = []
        if a_ub is not None:
            z = span * np.asarray(res.ineqlin.marginals, float) / ub_scale
            zq = [min(Fraction(float(v)), Fraction(0)) for v in z]
            bound += sum((Fraction(float(b_ub[i])) * zq[i] for i in range(len(zq))), Fraction(0))
        for j in range(objective.size):
            r = goal[j] - sum((Fraction(float(a_eq[i, j])) * yq[i] for i in range(len(yq))), Fraction(0))
            if a_ub is not None:
                r -= sum((Fraction(float(a_ub[i, j])) * zq[i] for i in range(len(zq))), Fraction(0))
            bound += min(r, Fraction(0))
        best = bound if best is None else max(best, bound)
    return None if best is None else sign * best


def band(v, tol):
    return tol * abs(v) + 100.0 * EPS * (1.0 + abs(v))


def run_case(a, obj, law, tol):
    try:
        r = s.identified_region(s.LinearQuery("q", obj), a, feasibility_tol=tol)
    except s.IdentificationInfeasibleError as exc:
        return {"outcome": "INFEASIBLE", "message": str(exc)[:160]}
    except ValueError as exc:
        return {"outcome": "REFUSED", "message": str(exc)[:160]}
    except Exception as exc:
        if Unresolved is not None and isinstance(exc, Unresolved):
            return {"outcome": "UNRESOLVED", "message": str(exc)[:400]}
        raise
    a_eq, b_eq, a_ub, b_ub = s._constraint_matrices(a)
    out = {"outcome": "VALID", "lower": r.lower_bound, "upper": r.upper_bound}
    flags = []
    for bound, w in ((r.lower_bound, r.lower_solution), (r.upper_bound, r.upper_solution)):
        if np.any(w < 0) or np.any(w > 1):
            flags.append("NON_PROBABILITY_WITNESS")
        if np.any(np.abs(a_eq @ w - b_eq) > residual_tolerance(a_eq, b_eq, w, tol)):
            flags.append("ROW_VIOLATION")
        if abs(float(obj @ w) - bound) > band(bound, tol):
            flags.append("VALUE_NOT_FROM_WITNESS")
    lv = float(sum((Fraction(float(c)) * x for c, x in zip(obj, law, strict=True)), Fraction(0)))
    if not (r.lower_bound - band(r.lower_bound, tol) <= lv <= r.upper_bound + band(r.upper_bound, tol)):
        flags.append("EXCLUDES_GENERATING_LAW")
    if not DUAL:
        out["flags"] = sorted(set(flags))
        return out
    lo = rigorous_bound(obj, a_eq, b_eq, a_ub, b_ub, maximize=False)
    hi = rigorous_bound(obj, a_eq, b_eq, a_ub, b_ub, maximize=True)
    gaps = [None if lo is None else float(Fraction(r.lower_bound) - lo),
            None if hi is None else float(hi - Fraction(r.upper_bound))]
    out["dual_gaps"] = gaps
    for g, v in zip(gaps, (r.lower_bound, r.upper_bound), strict=True):
        if g is None or g > band(v, tol):
            flags.append("ENDPOINT_NOT_DUAL_CERTIFIED")
    out["flags"] = sorted(set(flags))
    return out


def main(path, seeds=3, tol=1e-9):
    rows = []
    t0 = time.time()
    for k_events, fam, k, decl, seed in itertools.product((2, 3, 4, 5), FAMILIES, RARITY, DECLS, range(seeds)):
        rng = np.random.default_rng([k_events, sum(map(ord, fam)), k, sum(map(ord, decl)), seed])
        m = dyadic_law(rng, k_events, fam, k)
        names, a = declarations(rng, k_events, m, decl)
        law = [Fraction(v, TOTAL) for v in m]
        for qname, obj in queries(rng, names).items():
            res = run_case(a, obj, law, tol)
            rows.append({"K": k_events, "family": fam, "rarity": k, "decl": decl, "seed": seed,
                         "query": qname, **res})
    summary = collections.Counter(r["outcome"] for r in rows)
    flags = collections.Counter(f for r in rows for f in r.get("flags", ()))
    meta = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "tol": tol, "seeds": seeds,
            "seconds": round(time.time() - t0, 1), "outcomes": dict(summary), "flags": dict(flags)}
    with open(path, "w") as handle:
        json.dump({"meta": meta, "rows": rows}, handle)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], seeds=int(sys.argv[2]) if len(sys.argv) > 2 else 3)
