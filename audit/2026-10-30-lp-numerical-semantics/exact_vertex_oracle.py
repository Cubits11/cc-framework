"""Exact LP optima by rational vertex enumeration, compared with sweep endpoints.

Every equality-only sweep case small enough to enumerate (K <= 3, and K = 4
with exact marginals) is solved exactly over the stored binary64 declarations:
each basis is solved in ``fractions.Fraction`` and the extreme objective values
over feasible bases are the exact identified endpoints. Kernel endpoints from
the sweep JSON files are then classified as exact, outward (interval wider than
the truth) or inward (narrower than the truth, a stronger claim than earned).

Usage (from the repository root):

    PYTHONPATH=src python audit/2026-10-30-lp-numerical-semantics/exact_vertex_oracle.py \
        PRE.json POST.json OUT.json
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
import sweep as sw

from cc.kernel import sensitivity as s


def exact_range(a: list[list[Fraction]], b: list[Fraction], c: list[Fraction]):
    """Min and max of c @ x over {x : A x = b, 0 <= x <= 1} by basis enumeration.

    Every row here contains the simplex row and nonnegative coefficients, so
    x <= 1 is implied and vertices are basic solutions of A x = b, x >= 0.
    """
    m, n = len(a), len(a[0])
    lo = hi = None
    for basis in itertools.combinations(range(n), m):
        rows = [[a[i][j] for j in basis] + [b[i]] for i in range(m)]
        singular = False
        for col in range(m):
            pivot = next((i for i in range(col, m) if rows[i][col] != 0), None)
            if pivot is None:
                singular = True
                break
            rows[col], rows[pivot] = rows[pivot], rows[col]
            head = rows[col][col]
            rows[col] = [v / head for v in rows[col]]
            for i in range(m):
                if i != col and rows[i][col] != 0:
                    factor = rows[i][col]
                    rows[i] = [u - factor * v for u, v in zip(rows[i], rows[col], strict=True)]
        if singular:
            continue
        values = [rows[i][m] for i in range(m)]
        if any(v < 0 for v in values):
            continue
        value = sum((c[j] * v for j, v in zip(basis, values, strict=True)), Fraction(0))
        lo = value if lo is None else min(lo, value)
        hi = value if hi is None else max(hi, value)
    return lo, hi


def classify(reported: float, exact: Fraction, *, lower: bool, tol: float = 1e-9) -> str:
    error = Fraction(reported) - exact
    if error == 0:
        return "exact"
    band = Fraction(tol) * abs(exact) + Fraction(100) * Fraction(2.220446049250313e-16) * (1 + abs(exact))
    inward = error > 0 if lower else error < 0
    size = "within_band" if abs(error) <= band else "beyond_band"
    return f"{'inward' if inward else 'outward'}_{size}"


def main(pre_path: str, post_path: str, out_path: str) -> None:
    runs = {tag: json.loads(Path(p).read_text())["rows"] for tag, p in (("pre", pre_path), ("post", post_path))}
    keyed = {tag: {(r["K"], r["family"], r["rarity"], r["decl"], r["seed"], r["query"]): r for r in rows}
             for tag, rows in runs.items()}
    out = []
    counts = {tag: collections.Counter() for tag in keyed}
    worst = {tag: [] for tag in keyed}
    for k_events, fam, k, decl, seed in itertools.product(
        (2, 3, 4), sw.FAMILIES, sw.RARITY, ("exact", "pair"), range(3)
    ):
        if k_events == 4 and decl != "exact":
            continue
        rng = np.random.default_rng([k_events, sum(map(ord, fam)), k, sum(map(ord, decl)), seed])
        m = sw.dyadic_law(rng, k_events, fam, k)
        names, assumptions = sw.declarations(rng, k_events, m, decl)
        a_eq, b_eq, a_ub, _ = s._constraint_matrices(assumptions)
        assert a_ub is None
        a = [[Fraction(float(v)) for v in row] for row in a_eq]
        b = [Fraction(float(v)) for v in b_eq]
        for qname, obj in sw.queries(rng, names).items():
            lo, hi = exact_range(a, b, [Fraction(float(v)) for v in obj])
            row = {"K": k_events, "family": fam, "rarity": k, "decl": decl, "seed": seed,
                   "query": qname, "exact": [float(lo), float(hi)]}
            for tag in keyed:
                r = keyed[tag][(k_events, fam, k, decl, seed, qname)]
                if r["outcome"] != "VALID":
                    row[tag] = r["outcome"]
                    counts[tag][r["outcome"]] += 1
                    continue
                labels = (classify(r["lower"], lo, lower=True), classify(r["upper"], hi, lower=False))
                row[tag] = {"reported": [r["lower"], r["upper"]], "class": labels}
                for label, rep, ex in zip(labels, (r["lower"], r["upper"]), (lo, hi), strict=True):
                    counts[tag][label] += 1
                    if label.endswith("beyond_band"):
                        rel = float((Fraction(rep) - ex) / ex) if ex != 0 else float("inf")
                        worst[tag].append((abs(rel), label, float(ex), rep, row["K"], fam, k, decl, seed, qname))
            out.append(row)
    Path(out_path).write_text(json.dumps({"rows": out, "counts": {t: dict(c) for t, c in counts.items()}}))
    for tag in keyed:
        print(tag, dict(sorted(counts[tag].items())))
        for rel, label, exact, rep, k_events, fam, k, decl, seed, qname in sorted(
            worst[tag], reverse=True
        )[:6]:
            print(
                f"   rel={rel:.3g} {label} exact={exact:.6e} reported={rep:.6e} "
                f"K={k_events} {fam} 1e-{k} {decl} s{seed} {qname}"
            )


if __name__ == "__main__":
    main(*sys.argv[1:4])
