# ruff: noqa
# Archived exploratory harness used to rank repair designs; see ../README.md.
"""Constructively feasible generator + pipeline comparison (numerical phase diagram).

Laws are dyadic: x_j = m_j / 2**52 with integer m_j summing to 2**52, so every
derived marginal / pairwise joint is EXACTLY representable in binary64 and the
generated law is an exact feasible witness of the stored declarations.
"""

from __future__ import annotations

import collections
import itertools
import json
import sys
import time
from fractions import Fraction

import numpy as np

import harness as h
from cc.kernel import sensitivity as s

E = 52
TOTAL = 1 << E
ATTEMPTS = (("highs-ds", True), ("highs-ds", False), ("highs-ipm", False))


class Infeasible(Exception):
    pass


class Unresolved(Exception):
    pass


def dyadic_law(rng, K, family, k):
    n = 1 << K
    w = np.zeros(n)
    if family == "dirichlet":
        w = rng.dirichlet(np.ones(n))
    elif family == "rare":
        bulk = rng.choice(n, size=max(1, n // 4), replace=False)
        w[bulk] = rng.dirichlet(np.ones(bulk.size))
        rare = rng.choice(np.setdiff1d(np.arange(n), bulk), size=max(1, n // 3), replace=False)
        w[rare] = 10.0 ** (-k - rng.uniform(0, 1, size=rare.size))
    elif family in ("face1", "face0"):
        e = int(rng.integers(K))
        bit = 1 if family == "face1" else 0
        allowed = np.flatnonzero(((np.arange(n) >> e) & 1) == bit)
        bulk = rng.choice(allowed, size=max(1, allowed.size // 2), replace=False)
        w[bulk] = rng.dirichlet(np.ones(bulk.size))
        rest = np.setdiff1d(allowed, bulk)
        if rest.size:
            rare = rng.choice(rest, size=max(1, rest.size // 2), replace=False)
            w[rare] = 10.0 ** (-k - rng.uniform(0, 1, size=rare.size))
    elif family == "sparse":
        sup = rng.choice(n, size=int(rng.integers(2, min(n, K + 2) + 1)), replace=False)
        w[sup] = rng.dirichlet(np.ones(sup.size))
        w[sup[-1]] = 10.0 ** (-k)
    m = np.zeros(n, dtype=object)
    for j in range(n):
        m[j] = int(w[j] * TOTAL) if w[j] >= 1.0 / TOTAL else (1 if w[j] > 0 else 0)
    m[int(np.argmax(w))] += TOTAL - int(sum(m))
    assert all(v >= 0 for v in m) and sum(m) == TOTAL
    return [int(v) for v in m]


def dyadic_float(numer):
    value = float(Fraction(numer, TOTAL))
    assert Fraction(value) == Fraction(numer, TOTAL)
    return value


def declarations(rng, K, m, decl):
    names = tuple("ABCDEFG"[:K])
    atoms = np.arange(1 << K)
    marg = [sum(m[j] for j in atoms if (j >> i) & 1) for i in range(K)]
    a = s.AssumptionSet.empty(names)
    for i, g in enumerate(names):
        p = dyadic_float(marg[i])
        if decl in ("exact", "pair") or (decl == "mixed" and i % 2 == 0):
            a = a.with_marginal_interval(g, p, p)
        else:
            lo = p * (1.0 - float(rng.uniform(0.0, 0.5)))
            hi = min(1.0, p * (1.0 + float(rng.uniform(0.0, 0.5))) + (1e-12 if p == 0 else 0.0))
            assert lo <= p <= hi
            a = a.with_marginal_interval(g, lo, hi)
    if decl in ("pair", "mixed") and K >= 2:
        pairs = list(itertools.combinations(range(K), 2))
        for i, j in [pairs[t] for t in rng.choice(len(pairs), size=min(len(pairs), K), replace=False)]:
            pij = dyadic_float(sum(m[t] for t in atoms if (t >> i) & 1 and (t >> j) & 1))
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


def endpoint(obj, a_eq, b_eq, a_ub, b_ub, *, maximize, tol, face, support, argmax=False, tight=False):
    fixed = h.structural_zeros(a_eq, b_eq, a_ub, b_ub) if face else None
    outcomes = []
    attempts = [(m_, p_, tol) for m_, p_ in ATTEMPTS]
    if tight and tol > 1e-10:
        attempts += [(m_, p_, max(1e-10, tol / 10)) for m_, p_ in ATTEMPTS]
    for method, presolve, stol in attempts:
        res = h.solve(obj, a_eq, b_eq, a_ub, b_ub, maximize=maximize, tol=stol,
                      method=method, presolve=presolve, fixed_zero=fixed)
        res.fixed = fixed
        if res.status == 2:
            outcomes.append("infeasible")
            continue
        if res.status != 0 or res.x is None:
            outcomes.append(f"status{res.status}")
            continue
        x = np.asarray(res.x, float)
        if not h.candidate_ok(x, a_eq, b_eq, a_ub, b_ub, tol):
            outcomes.append("bad_candidate")
            continue
        if h.witness_ok(x, a_eq, b_eq, a_ub, b_ub, tol):
            return x, res, "strict"
        repairs = [h.repair_clip] + ([h.repair_clip_argmax] if argmax else []) + ([h.repair_support] if support else [])
        for rep in repairs:
            y = rep(x, a_eq, b_eq, a_ub, b_ub, tol)
            if h.witness_ok(y, a_eq, b_eq, a_ub, b_ub, tol) and h.objective_band_ok(obj, x, y, tol):
                return y, res, rep.__name__
        outcomes.append("repair_failed")
    if all(o == "infeasible" for o in outcomes):
        raise Infeasible(outcomes)
    raise Unresolved(outcomes)


PIPES = {
    "P1_clip": dict(face=False, support=False),
    "P2_clip+support": dict(face=False, support=True),
    "P3_face+clip": dict(face=True, support=False),
    "P4_face+clip+support": dict(face=True, support=True),
    "P5_face+all_repairs": dict(face=True, support=True, argmax=True),
    "P6_P5+tight_attempts": dict(face=True, support=True, argmax=True, tight=True),
}


def run_case(names, a, obj, law_value, tol):
    a_eq, b_eq, a_ub, b_ub = s._constraint_matrices(a)
    out = {}
    # P0: repository as it stands
    try:
        r = s.identified_region(s.LinearQuery("q", obj), a, feasibility_tol=tol)
        neg = min(r.lower_solution.min(), r.upper_solution.min()) < 0
        inside = r.lower_bound - 1e-9 <= law_value <= r.upper_bound + 1e-9
        out["P0_repo"] = ("VALID" + ("_NEG" if neg else "") + ("" if inside else "_EXCLUDES_LAW"),)
    except s.IdentificationInfeasibleError as exc:
        out["P0_repo"] = ("FALSE_INFEASIBLE", str(exc)[:80])
    except ValueError as exc:
        out["P0_repo"] = ("REFUSED", str(exc)[:80])
    for name, flags in PIPES.items():
        try:
            lo = endpoint(obj, a_eq, b_eq, a_ub, b_ub, maximize=False, tol=tol, **flags)
            hi = endpoint(obj, a_eq, b_eq, a_ub, b_ub, maximize=True, tol=tol, **flags)
            lv, hv = float(obj @ lo[0]), float(obj @ hi[0])
            band = lambda v: tol * abs(v) + 1e-13 * 0 + 100 * 2.220446049250313e-16 * (1 + abs(v))
            inside = min(lv, hv) - band(lv) <= law_value <= max(lv, hv) + band(hv)
            gaps = []
            for (w, res, _), mx in ((lo, False), (hi, True)):
                bound = h.safe_dual_bound(res, obj, a_eq, b_eq, a_ub, b_ub, maximize=mx, fixed_zero=res.fixed)
                val = Fraction(float(obj @ w))
                gaps.append(None if bound is None else float((bound[1] - val) if mx else (val - bound[1])))
            out[name] = ("VALID" + ("" if inside else "_EXCLUDES_LAW"), lo[2], hi[2], gaps,
                         lv, hv)
        except Infeasible as exc:
            out[name] = ("FALSE_INFEASIBLE", exc.args[0])
        except Unresolved as exc:
            out[name] = ("UNRESOLVED", exc.args[0])
        except ValueError as exc:
            out[name] = ("REFUSED", str(exc)[:80])
    return out


def main(seeds=2, Ks=(2, 3, 4, 5), tol=1e-9):
    rows = []
    t0 = time.time()
    for K, fam, k, decl, seed in itertools.product(
        Ks, ("dirichlet", "rare", "face1", "face0", "sparse"), (3, 6, 9, 11, 12),
        ("exact", "pair", "interval", "mixed"), range(seeds)):
        rng = np.random.default_rng([K, sum(map(ord, fam)), k, sum(map(ord, decl)), seed])
        m = dyadic_law(rng, K, fam, k)
        names, a = declarations(rng, K, m, decl)
        law = np.array([dyadic_float(v) for v in m])
        for qname, obj in queries(rng, names).items():
            res = run_case(names, a, obj, float(obj @ law), tol)
            rows.append({"K": K, "family": fam, "k": k, "decl": decl, "seed": seed,
                         "query": qname, "min_mass": float(min(v for v in law if v > 0)),
                         "results": res})
    print(f"{len(rows)} cases in {time.time() - t0:.1f}s")
    json.dump(rows, open("sweep.json", "w"), default=str)
    summary = collections.defaultdict(collections.Counter)
    for r in rows:
        for pipe, res in r["results"].items():
            summary[pipe][res[0]] += 1
    for pipe, c in summary.items():
        print(f"{pipe:22}", dict(c))


if __name__ == "__main__":
    main(seeds=int(sys.argv[1]) if len(sys.argv) > 1 else 2)
