"""Solver output -> candidate -> probability witness -> endpoint semantics.

An LP endpoint is reported only with a genuine probability law that satisfies
every declared row; a numerical failure is ``ComputationUnresolvedError`` and
never a claim that the declarations are infeasible.
"""

from __future__ import annotations

import itertools
import json
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.optimize import linprog  # type: ignore[import-untyped]

from cc.kernel import _numerics
from cc.kernel import sensitivity as sens
from cc.kernel._numerics import (
    nearest_face_rows,
    residual_tolerance,
    scale_objective,
    scale_rows,
    solve_atom_lp,
    structurally_zero_atoms,
)
from cc.kernel.strict import (
    AssumptionSet,
    ComputationUnresolvedError,
    FrechetClassInfeasibleError,
    IdentificationInfeasibleError,
    LinearConstraint,
    LinearQuery,
    atom_matrix,
    frechet_bounds,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "kernel"
EPS = float(np.finfo(np.float64).eps)
WOUND = {"A": 1.0e-3, "B": 1.0e-11, "C": 1.0, "D": 1.0e-10}
TOTAL = 1 << 52


def _exact_marginals(labels: tuple[str, ...], probs: dict[str, float]) -> AssumptionSet:
    assumptions = AssumptionSet.empty(labels)
    for label in labels:
        assumptions = assumptions.with_marginal_interval(label, probs[label], probs[label])
    return assumptions


def _band(value: float, tol: float) -> float:
    return tol * abs(value) + 100.0 * EPS * (1.0 + abs(value))


def _assert_witnessed(
    result: sens.IdentificationResult,
    assumptions: AssumptionSet,
    coefficients: np.ndarray,
    tol: float = sens.DEFAULT_TOL,
) -> None:
    a_eq, b_eq, a_ub, b_ub = sens._constraint_matrices(assumptions)
    for bound, witness in (
        (result.lower_bound, result.lower_solution),
        (result.upper_bound, result.upper_solution),
    ):
        assert np.all(witness >= 0.0) and np.all(witness <= 1.0)
        assert np.all(np.abs(a_eq @ witness - b_eq) <= residual_tolerance(a_eq, b_eq, witness, tol))
        if a_ub is not None and b_ub is not None:
            assert np.all(a_ub @ witness - b_ub <= residual_tolerance(a_ub, b_ub, witness, tol))
        assert abs(float(coefficients @ witness) - bound) <= _band(bound, tol)


def _rigorous_bound(
    objective: np.ndarray,
    a_eq: np.ndarray,
    b_eq: np.ndarray,
    a_ub: np.ndarray | None,
    b_ub: np.ndarray | None,
    *,
    maximize: bool,
) -> Fraction:
    """Exact bound on the LP optimum over the stored binary64 declarations.

    For any multipliers y and z <= 0, every exactly feasible x in [0, 1]^n has
    g @ x >= b @ y + b_ub @ z + sum_j min(0, (g - A.T y - A_ub.T z)_j), with
    g = objective (min) or -objective (max). The multipliers come from HiGHS,
    but the inequality is evaluated in rational arithmetic, so a poor dual can
    only loosen the bound; it cannot make the oracle accept a wrong endpoint.
    """
    sign = -1.0 if maximize else 1.0
    span = float(np.max(objective - np.min(objective))) or 1.0
    eq_scale = np.where(b_eq != 0.0, np.abs(b_eq), np.max(np.abs(a_eq), axis=1))
    eq_scale = np.where(eq_scale == 0.0, 1.0, eq_scale)
    scaled_eq, scaled_eq_rhs = scale_rows(a_eq, b_eq)
    scaled_ub, scaled_ub_rhs = (None, None) if a_ub is None else scale_rows(a_ub, b_ub)
    ub_scale = (
        None
        if a_ub is None
        else np.where(b_ub != 0.0, np.abs(b_ub), np.maximum(np.max(np.abs(a_ub), axis=1), 1e-300))
    )
    goal = [Fraction(float(sign * value)) for value in objective]
    best: Fraction | None = None
    for method, presolve in itertools.product(("highs-ds", "highs-ipm"), (True, False)):
        res = linprog(
            sign * scale_objective(objective),
            A_eq=scaled_eq,
            b_eq=scaled_eq_rhs,
            A_ub=scaled_ub,
            b_ub=scaled_ub_rhs,
            bounds=[(0.0, 1.0)] * objective.size,
            method=method,
            options={
                "presolve": presolve,
                "primal_feasibility_tolerance": _numerics.MIN_HIGHS_TOL,
                "dual_feasibility_tolerance": _numerics.MIN_HIGHS_TOL,
            },
        )
        if res.status != 0:
            continue
        y = span * np.asarray(res.eqlin.marginals, dtype=float) / eq_scale
        y[0] += sign * float(np.min(objective))
        y_q = [Fraction(float(v)) for v in y]
        bound = sum((Fraction(float(b_eq[i])) * y_q[i] for i in range(len(y_q))), Fraction(0))
        z_q: list[Fraction] = []
        if a_ub is not None and b_ub is not None and ub_scale is not None:
            z = span * np.asarray(res.ineqlin.marginals, dtype=float) / ub_scale
            z_q = [min(Fraction(float(v)), Fraction(0)) for v in z]
            bound += sum((Fraction(float(b_ub[i])) * z_q[i] for i in range(len(z_q))), Fraction(0))
        for j in range(objective.size):
            reduced = goal[j] - sum(
                (Fraction(float(a_eq[i, j])) * y_q[i] for i in range(len(y_q))), Fraction(0)
            )
            if a_ub is not None:
                reduced -= sum(
                    (Fraction(float(a_ub[i, j])) * z_q[i] for i in range(len(z_q))), Fraction(0)
                )
            bound += min(reduced, Fraction(0))
        best = bound if best is None else max(best, bound)
    assert best is not None, "oracle LP failed"
    return sign * best


# --------------------------------------------------------------------------- wound


def test_mixed_scale_union_with_certain_event_is_exactly_one() -> None:
    labels = tuple(WOUND)
    assumptions = _exact_marginals(labels, WOUND)
    query = LinearQuery.union(labels, labels)
    result = assumptions.identify(query)
    assert (result.lower_bound, result.upper_bound) == (1.0, 1.0)
    _assert_witnessed(result, assumptions, query.coefficients)


def test_wound_ground_truth_is_constructive_for_binary_and_decimal_declarations() -> None:
    states = atom_matrix(4)
    union = np.any(states == 1, axis=1)
    for exact in (Fraction, lambda value: Fraction(repr(value))):
        p = {label: exact(value) for label, value in WOUND.items()}
        law = [Fraction(0)] * 16
        law[0b0101], law[0b0110], law[0b1100] = p["A"], p["B"], p["D"]
        law[0b0100] = 1 - p["A"] - p["B"] - p["D"]
        assert min(law) >= 0 and sum(law) == 1
        for index, label in enumerate(WOUND):
            assert sum(law[j] for j in range(16) if states[j, index]) == p[label]
        # P(C) = 1 makes every feasible law give the union probability one.
        assert sum(law[j] for j in range(16) if union[j]) == 1
    assert Fraction(WOUND["A"]) != Fraction(1, 1000)


def test_atom_two_lies_on_the_face_that_certainty_of_c_removes() -> None:
    assert atom_matrix(4)[2].tolist() == [0, 1, 0, 0]
    a_eq, b_eq, a_ub, b_ub = sens._constraint_matrices(_exact_marginals(tuple(WOUND), WOUND))
    zero = structurally_zero_atoms(a_eq, b_eq, a_ub, b_ub)
    assert np.flatnonzero(zero).tolist() == [j for j in range(16) if atom_matrix(4)[j, 2] == 0]


@pytest.mark.parametrize("event,expected", [("or", (1.0, 1.0)), ("and", (0.0, 1.0e-11))])
def test_frechet_path_shares_the_repaired_semantics(
    event: str, expected: tuple[float, float]
) -> None:
    result = frechet_bounds(list(WOUND.values()), event=event, return_distributions=True)
    assert (result.lower, result.upper) == expected
    for law in (result.lower_distribution, result.upper_distribution):
        assert law is not None and np.all(law >= 0.0)


# ------------------------------------------------------------------ face reduction


def _system(assumptions: AssumptionSet) -> tuple[Any, ...]:
    return sens._constraint_matrices(assumptions)


@pytest.mark.parametrize(
    "build,expected",
    [
        (lambda a: a.with_marginal_interval("A", 1.0, 1.0), [0, 2]),
        (lambda a: a.with_marginal_interval("A", 0.0, 0.0), [1, 3]),
        (lambda a: a.with_linear_constraint("A>=1", [0, 1, 0, 1], ">=", 1.0), [0, 2]),
        (lambda a: a.with_linear_constraint("A<=0", [0, 1, 0, 1], "<=", 0.0), [1, 3]),
        (lambda a: a.with_linear_constraint("max", [0.0, 2.0, 5.0, 5.0], "==", 5.0), [0, 1]),
        (lambda a: a.with_marginal_interval("A", 0.3, 0.3), []),
        (lambda a: a.with_marginal_interval("A", 0.0, 1.0), []),
    ],
)
def test_structural_zeros_follow_extreme_right_hand_sides(build: Any, expected: list[int]) -> None:
    zero = structurally_zero_atoms(*_system(build(AssumptionSet.empty(("A", "B")))))
    assert np.flatnonzero(zero).tolist() == expected


def test_structural_zeros_iterate_to_a_fixpoint() -> None:
    # [2, 1, 0, 0] @ x = 1 is interior on the full simplex but maximal once
    # P(A) = 1 has removed atoms 0 and 2; only then does atom 3 vanish.
    assumptions = (
        AssumptionSet.empty(("A", "B"))
        .with_linear_constraint("late", [2.0, 1.0, 0.0, 0.0], "==", 1.0)
        .with_marginal_interval("A", 1.0, 1.0)
    )
    zero = structurally_zero_atoms(*_system(assumptions))
    assert np.flatnonzero(zero).tolist() == [0, 2, 3]
    result = assumptions.identify(LinearQuery.marginal(("A", "B"), "B"))
    assert (result.lower_bound, result.upper_bound) == (0.0, 0.0)


def test_structural_zeros_require_the_simplex_row() -> None:
    a_eq = np.asarray([[0.0, 1.0, 0.0, 1.0]])
    assert not structurally_zero_atoms(a_eq, np.asarray([1.0]), None, None).any()


# ------------------------------------------------------- candidate -> witness states


def _scripted_linprog(script: list[tuple[int, Any]]) -> Any:
    calls = iter(script)

    def fake(*args: object, **kwargs: object) -> SimpleNamespace:
        del args, kwargs
        status, x = next(calls)
        x_arr = None if x is None else np.asarray(x, dtype=float)
        return SimpleNamespace(status=status, success=status == 0, x=x_arr, message=f"s{status}")

    return fake


HALF = (
    AssumptionSet.empty(("A", "B"))
    .with_marginal_interval("A", 0.5, 0.5)
    .with_marginal_interval("B", 0.5, 0.5)
)
RARE = (
    AssumptionSet.empty(("A", "B"))
    .with_marginal_interval("A", 1e-11, 1e-11)
    .with_marginal_interval("B", 0.5, 0.5)
)
INTERVAL = AssumptionSet.empty(("A", "B")).with_marginal_interval("A", 0.2, 0.4)


def _solve(
    monkeypatch: pytest.MonkeyPatch,
    assumptions: AssumptionSet,
    coefficients: list[float],
    script: list[tuple[int, Any]],
    *,
    maximize: bool = False,
    tol: float = 1e-10,
) -> _numerics.AtomLPSolution:
    monkeypatch.setattr(_numerics, "linprog", _scripted_linprog(script))
    a_eq, b_eq, a_ub, b_ub = sens._constraint_matrices(assumptions)
    return solve_atom_lp(
        np.asarray(coefficients, dtype=float),
        a_eq,
        b_eq,
        a_ub,
        b_ub,
        maximize=maximize,
        tol=tol,
        infeasible_error=IdentificationInfeasibleError,
    )


def test_strict_candidate_is_returned_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    candidate = [0.25, 0.25, 0.25, 0.25]
    solved = _solve(monkeypatch, HALF, [0, 0, 0, 1], [(0, candidate)])
    assert solved.solution.tolist() == candidate and not solved.clipped
    assert not solved.solution.flags.writeable


def test_tiny_negative_candidate_is_clipped_when_every_row_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    d = 1e-12
    candidate = [0.5 + d, -d, -d, 0.5 + d]
    solved = _solve(monkeypatch, HALF, [0, 0, 0, 1], [(0, candidate)])
    assert solved.clipped and solved.solution.tolist() == [0.5 + d, 0.0, 0.0, 0.5 + d]


def test_clipping_that_destroys_a_rare_row_is_unresolved(monkeypatch: pytest.MonkeyPatch) -> None:
    # Signed cancellation: -1e-12 at atom 1 lets atom 3 overshoot P(A) = 1e-11.
    x1, x3 = -1e-12, 1.1e-11
    x2 = 0.5 - x3
    candidate = [1.0 - (x1 + x2 + x3), x1, x2, x3]
    with pytest.raises(ComputationUnresolvedError, match="clipping to \\[0, 1\\] breaks"):
        _solve(monkeypatch, RARE, [0, 0, 1, 1], [(0, candidate)] * 3)


def test_clipping_that_worsens_the_endpoint_is_unresolved(monkeypatch: pytest.MonkeyPatch) -> None:
    d = 1e-12
    candidate = [0.5 + d, -d, -d, 0.5 + d]  # minimizing P(A and not B) = atom 1
    with pytest.raises(ComputationUnresolvedError, match="moves the canonical objective"):
        _solve(monkeypatch, HALF, [0, 1, 0, 0], [(0, candidate)] * 3)
    # The band is two-sided: the same clip is refused when it would widen a
    # maximum, because the reported value would no longer be the solver's.
    with pytest.raises(ComputationUnresolvedError, match="moves the canonical objective"):
        _solve(monkeypatch, HALF, [0, 1, 0, 0], [(0, candidate)] * 3, maximize=True)


@pytest.mark.parametrize(
    "assumptions,candidate,reason",
    [
        (HALF, [np.nan, 0.5, 0.5, 0.0], "non-finite"),
        (HALF, [np.inf, 0.0, 0.0, 0.0], "non-finite"),
        (HALF, [0.7, -0.2, -0.2, 0.7], "negative atom mass"),
        (HALF, [0.0, 0.5, 0.5, 1.2], "above 1"),
        (HALF, [0.2, 0.25, 0.25, 0.2], "not 1"),
        (HALF, [0.5, 0.25, 0.0, 0.25], "violates equality"),
        (INTERVAL, [0.5, 0.0, 0.0, 0.5], "violates inequality"),
    ],
)
def test_malformed_candidates_are_unresolved_never_infeasible(
    monkeypatch: pytest.MonkeyPatch,
    assumptions: AssumptionSet,
    candidate: list[float],
    reason: str,
) -> None:
    with pytest.raises(ComputationUnresolvedError, match=reason) as excinfo:
        _solve(monkeypatch, assumptions, [0, 0, 0, 1], [(0, candidate)] * 3)
    assert not isinstance(excinfo.value, (ValueError, FrechetClassInfeasibleError))


def test_unresolved_is_not_an_infeasibility_exception() -> None:
    assert issubclass(ComputationUnresolvedError, RuntimeError)
    assert not issubclass(ComputationUnresolvedError, ValueError)
    assert not issubclass(ComputationUnresolvedError, FrechetClassInfeasibleError)


_OUTCOMES: dict[str, tuple[int, Any]] = {
    "infeasible": (2, None),
    "numerical": (4, None),
    "invalid": (0, [0.5, 0.25, 0.0, 0.25]),
}


@pytest.mark.parametrize(
    "sequence", list(itertools.product(["infeasible", "numerical", "invalid", "valid"], repeat=3))
)
def test_retry_truth_table(monkeypatch: pytest.MonkeyPatch, sequence: tuple[str, ...]) -> None:
    script = [
        (
            (0, [0.5 - k * 0.1, k * 0.1, k * 0.1, 0.5 - k * 0.1])
            if kind == "valid"
            else _OUTCOMES[kind]
        )
        for k, kind in enumerate(sequence)
    ]
    if "valid" in sequence:
        first = sequence.index("valid")
        solved = _solve(monkeypatch, HALF, [0, 1, 0, 0], script)
        assert solved.value == pytest.approx(first * 0.1, abs=1e-15)
        assert (solved.method, solved.presolve) == _numerics.LP_ATTEMPTS[first]
    elif set(sequence) == {"infeasible"}:
        with pytest.raises(IdentificationInfeasibleError, match="solver-reported"):
            _solve(monkeypatch, HALF, [0, 1, 0, 0], script)
    else:
        with pytest.raises(ComputationUnresolvedError):
            _solve(monkeypatch, HALF, [0, 1, 0, 0], script)


def test_stricter_backend_pass_joins_the_consensus(monkeypatch: pytest.MonkeyPatch) -> None:
    infeasible = [(2, None)] * 3
    valid = [(0, [0.25, 0.25, 0.25, 0.25])]
    solved = _solve(monkeypatch, HALF, [0, 0, 0, 1], infeasible + valid, tol=1e-9)
    assert solved.solver_tol == _numerics.MIN_HIGHS_TOL
    with pytest.raises(IdentificationInfeasibleError):
        _solve(monkeypatch, HALF, [0, 0, 0, 1], infeasible * 2, tol=1e-9)
    with pytest.raises(ComputationUnresolvedError):
        _solve(
            monkeypatch, HALF, [0, 0, 0, 1], infeasible + [(2, None)] * 2 + [(4, None)], tol=1e-9
        )


def test_reversed_validated_endpoints_are_unresolved(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(*args: object, maximize: bool, **kwargs: object) -> Any:
        del args, kwargs
        return sens._SolvedObjective(0.2 if maximize else 0.8, np.full(4, 0.25), "optimal", "fake")

    monkeypatch.setattr(sens, "_solve_query_lp", fake)
    with pytest.raises(ComputationUnresolvedError, match="reversed endpoints"):
        HALF.identify(LinearQuery.joint(("A", "B"), "A", "B"))


# ------------------------------------------- constructive feasibility never fails


def _fixture_cases() -> list[dict[str, Any]]:
    data = json.loads((FIXTURES / "lp_false_infeasible_regressions.json").read_text())
    return list(data["cases"])


def _fixture_problem(case: dict[str, Any]) -> tuple[AssumptionSet, np.ndarray, list[Fraction]]:
    labels = tuple(case["guardrails"])
    assumptions = AssumptionSet.empty(labels)
    for c in case["constraints"]:
        assumptions = assumptions.with_linear_constraint(
            c["name"], c["coefficients"], c["sense"], float.fromhex(c["rhs"])
        )
    law = [Fraction(m, TOTAL) for m in case["law_numerators_over_2_52"]]
    return assumptions, np.asarray(case["query"], dtype=float), law


def _assert_law_feasible(assumptions: AssumptionSet, law: list[Fraction]) -> None:
    assert min(law) >= 0 and sum(law) == 1
    for c in assumptions.constraints:
        lhs = sum((Fraction(float(v)) * law[j] for j, v in enumerate(c.coefficients)), Fraction(0))
        rhs = Fraction(c.rhs)
        assert lhs == rhs if c.sense == "==" else (lhs <= rhs if c.sense == "<=" else lhs >= rhs)


def _check_constructive(
    assumptions: AssumptionSet, coefficients: np.ndarray, law: list[Fraction], tol: float
) -> str:
    try:
        result = sens.identified_region(
            LinearQuery("q", coefficients), assumptions, feasibility_tol=tol
        )
    except ComputationUnresolvedError:
        return "unresolved"
    _assert_witnessed(result, assumptions, coefficients, tol)
    law_value = float(
        sum((Fraction(float(c)) * x for c, x in zip(coefficients, law, strict=True)), Fraction(0))
    )
    assert result.lower_bound - _band(result.lower_bound, tol) <= law_value
    assert law_value <= result.upper_bound + _band(result.upper_bound, tol)
    a_eq, b_eq, a_ub, b_ub = sens._constraint_matrices(assumptions)
    low = _rigorous_bound(coefficients, a_eq, b_eq, a_ub, b_ub, maximize=False)
    high = _rigorous_bound(coefficients, a_eq, b_eq, a_ub, b_ub, maximize=True)
    # No exactly feasible law beats the rigorous bounds, so an endpoint far
    # inside them would be a falsely narrow interval.
    assert float(Fraction(result.lower_bound) - low) <= _band(result.lower_bound, tol)
    assert float(high - Fraction(result.upper_bound)) <= _band(result.upper_bound, tol)
    return "valid"


def test_pre_patch_false_infeasible_cases_are_never_infeasible() -> None:
    outcomes = []
    for case in _fixture_cases():
        assumptions, coefficients, law = _fixture_problem(case)
        _assert_law_feasible(assumptions, law)
        outcomes.append(_check_constructive(assumptions, coefficients, law, 1e-9))
    # HiGHS 1.12.0 resolves seven of the nine; the other two are unresolved.
    assert outcomes.count("valid") >= 7, outcomes


def test_non_deterministic_rare_case_resolves_without_face_reduction() -> None:
    case = next(c for c in _fixture_cases() if c["id"] == "K3-sparse-1e-9-pair-s0-union")
    assumptions, coefficients, law = _fixture_problem(case)
    assert not structurally_zero_atoms(*sens._constraint_matrices(assumptions)).any()
    assert _check_constructive(assumptions, coefficients, law, 1e-9) == "valid"


def _dyadic_law(rng: np.random.Generator, n_events: int, family: str, rare: float) -> list[int]:
    n = 1 << n_events
    weights = np.zeros(n)
    allowed = np.arange(n)
    if family in ("certain", "impossible"):
        event = int(rng.integers(n_events))
        bit = 1 if family == "certain" else 0
        allowed = allowed[((allowed >> event) & 1) == bit]
    bulk = rng.choice(allowed, size=max(1, allowed.size // 2), replace=False)
    weights[bulk] = rng.dirichlet(np.ones(bulk.size))
    tail = np.setdiff1d(allowed, bulk)
    if tail.size:
        weights[tail[: max(1, tail.size // 2)]] = rare * rng.uniform(
            1.0, 10.0, size=max(1, tail.size // 2)
        )
    numerators = [int(w * TOTAL) if w * TOTAL >= 1 else int(w > 0) for w in weights]
    numerators[int(np.argmax(weights))] += TOTAL - sum(numerators)
    return numerators


def _declare(
    rng: np.random.Generator, labels: tuple[str, ...], law: list[int], kind: str
) -> AssumptionSet:
    def moment(mask: np.ndarray) -> float:
        value = float(Fraction(sum(law[j] for j in np.flatnonzero(mask)), TOTAL))
        assert Fraction(value) == Fraction(sum(law[j] for j in np.flatnonzero(mask)), TOTAL)
        return value

    states = atom_matrix(len(labels))
    assumptions = AssumptionSet.empty(labels)
    for i, label in enumerate(labels):
        p = moment(states[:, i] == 1)
        if kind == "interval":
            lo, hi = p * (1.0 - rng.uniform(0.0, 0.5)), min(1.0, p * (1.0 + rng.uniform(0.0, 0.5)))
            assumptions = assumptions.with_marginal_interval(label, lo, hi)
        else:
            assumptions = assumptions.with_marginal_interval(label, p, p)
    if kind == "pair":
        for i, j in itertools.combinations(range(len(labels)), 2):
            pij = moment((states[:, i] == 1) & (states[:, j] == 1))
            assumptions = assumptions.with_pairwise_joint_interval(labels[i], labels[j], pij, pij)
    return assumptions


@pytest.mark.parametrize("n_events", [2, 3, 4])
@pytest.mark.parametrize("family", ["ordinary", "certain", "impossible"])
@pytest.mark.parametrize("rare", [1e-3, 1e-9, 1e-12])
@pytest.mark.parametrize("kind", ["exact", "pair", "interval"])
def test_constructive_laws_never_become_infeasible(
    n_events: int, family: str, rare: float, kind: str
) -> None:
    rng = np.random.default_rng([n_events, len(family), int(-np.log10(rare)), len(kind)])
    labels = tuple("ABCD"[:n_events])
    law_numerators = _dyadic_law(rng, n_events, family, rare)
    assumptions = _declare(rng, labels, law_numerators, kind)
    law = [Fraction(m, TOTAL) for m in law_numerators]
    _assert_law_feasible(assumptions, law)
    for coefficients in (
        LinearQuery.union(labels, labels).coefficients,
        LinearQuery.intersection(labels, labels).coefficients,
    ):
        assert _check_constructive(assumptions, coefficients, law, 1e-9) == "valid"


# ------------------------------------------------------------------- metamorphic


def _endpoints(assumptions: AssumptionSet, query: LinearQuery) -> tuple[float, float]:
    result = assumptions.identify(query)
    _assert_witnessed(result, assumptions, query.coefficients)
    return result.lower_bound, result.upper_bound


@pytest.mark.parametrize("order", list(itertools.permutations(WOUND)))
def test_wound_is_invariant_under_event_and_constraint_order(order: tuple[str, ...]) -> None:
    assert _endpoints(_exact_marginals(order, WOUND), LinearQuery.union(order, order)) == (1.0, 1.0)
    reordered = AssumptionSet.empty(tuple(WOUND))
    for label in order:
        reordered = reordered.with_marginal_interval(label, WOUND[label], WOUND[label])
    labels = tuple(WOUND)
    assert _endpoints(reordered, LinearQuery.union(labels, labels)) == (1.0, 1.0)


def test_wound_is_invariant_under_equivalent_encodings() -> None:
    labels = tuple(WOUND)
    query = LinearQuery.union(labels, labels)
    masks = {label: LinearQuery.marginal(labels, label).coefficients for label in labels}
    equality = AssumptionSet.empty(labels)
    scaled = AssumptionSet.empty(labels)
    redundant = _exact_marginals(labels, WOUND)
    for label, value in WOUND.items():
        equality = equality.with_linear_constraint(f"eq:{label}", masks[label], "==", value)
        scaled = scaled.with_linear_constraint(f"x3:{label}", 3.0 * masks[label], "==", 3.0 * value)
        redundant = redundant.with_marginal_interval(label, value, value)
    face = _exact_marginals(labels, WOUND).with_linear_constraint(
        "C=0 face", 1.0 - masks["C"], "==", 0.0
    )
    for assumptions in (equality, scaled, redundant, face):
        assert _endpoints(assumptions, query) == (1.0, 1.0)


def test_objective_affine_maps_commute_with_endpoints() -> None:
    labels = ("A", "B", "C")
    assumptions = _exact_marginals(labels, {"A": 1e-3, "B": 1e-11, "C": 0.4})
    base = LinearQuery.union(labels, labels).coefficients
    low, high = _endpoints(assumptions, LinearQuery("base", base))
    assert (low, high) == (0.4, pytest.approx(0.4 + 1e-3 + 1e-11, rel=1e-12, abs=0.0))
    # A power-of-two scale leaves the normalized LP and its witnesses unchanged.
    assert _endpoints(assumptions, LinearQuery("x4", 4.0 * base)) == (4.0 * low, 4.0 * high)
    # A constant shift is exact only up to the witness's simplex residual.
    shifted = assumptions.identify(LinearQuery("shift", base + 2.0))
    for value, origin, witness in (
        (shifted.lower_bound, low, shifted.lower_solution),
        (shifted.upper_bound, high, shifted.upper_solution),
    ):
        assert abs(value - origin - 2.0 * float(np.sum(witness))) <= 8.0 * EPS


# ------------------------------------------------------------ basis provenance


def test_query_from_another_label_order_is_refused_not_reinterpreted() -> None:
    labels = ("A", "B")
    assumptions = _exact_marginals(labels, {"A": 0.17, "B": 0.83})
    query = LinearQuery.marginal(("B", "A"), "A")
    with pytest.raises(ValueError, match="indexed by guardrails"):
        assumptions.identify(query)
    result = assumptions.identify(query.in_basis(labels))
    assert result.lower_bound == pytest.approx(0.17, rel=1e-12, abs=0.0)
    assert result.upper_bound == pytest.approx(0.17, rel=1e-12, abs=0.0)


def test_constraint_from_another_label_order_is_refused_not_reinterpreted() -> None:
    labels, other = ("A", "B"), ("B", "A")
    constraint = LinearConstraint.equality(
        other, "P(A)=0.3", LinearQuery.marginal(other, "A").coefficients, 0.3
    )
    with pytest.raises(ValueError, match="indexed by guardrails"):
        AssumptionSet.empty(labels).with_constraint(constraint)
    with pytest.raises(ValueError, match="indexed by guardrails"):
        AssumptionSet(guardrails=labels, constraints=(constraint,))
    rebased = AssumptionSet.empty(labels).with_constraint(constraint.in_basis(labels))
    assert rebased.identify(LinearQuery.marginal(labels, "A")).lower_bound == 0.3


@pytest.mark.parametrize("order", list(itertools.permutations(("A", "B", "C"))))
def test_in_basis_is_the_exact_relabelling_of_atoms(order: tuple[str, ...]) -> None:
    target = ("A", "B", "C")
    for build in (
        lambda labels: LinearQuery.marginal(labels, "B"),
        lambda labels: LinearQuery.joint(labels, "A", "C"),
        lambda labels: LinearQuery.union(labels, ("A", "C")),
        lambda labels: LinearQuery.from_predicate(
            labels, "A xor C", lambda atom: atom["A"] != atom["C"]
        ),
    ):
        moved = build(order).in_basis(target)
        assert moved.guardrails == target
        assert moved.coefficients.tolist() == build(target).coefficients.tolist()


def test_raw_coefficients_carry_no_basis_and_are_caller_asserted() -> None:
    query = LinearQuery("raw", [0.0, 1.0, 0.0, 1.0])
    assert query.guardrails is None
    result = _exact_marginals(("A", "B"), {"A": 0.17, "B": 0.83}).identify(query)
    assert result.lower_bound == pytest.approx(0.17, rel=1e-12, abs=0.0)
    with pytest.raises(ValueError, match="no recorded guardrail basis"):
        query.in_basis(("B", "A"))


# ---------------------------------------------------- endpoint bound to witness


@pytest.mark.parametrize("rare", [1e-3, 1e-9, 1e-12])
def test_reported_endpoints_are_exactly_their_witness_values(rare: float) -> None:
    rng = np.random.default_rng(int(-np.log10(rare)))
    labels = ("A", "B", "C")
    law = _dyadic_law(rng, 3, "certain", rare)
    assumptions = _declare(rng, labels, law, "pair")
    for query in (LinearQuery.union(labels, labels), LinearQuery.intersection(labels, labels)):
        result = assumptions.identify(query)
        assert result.lower_bound == float(query.coefficients @ result.lower_solution)
        assert result.upper_bound == float(query.coefficients @ result.upper_solution)
    fh = frechet_bounds([0.4, rare, 1.0], event="or", return_distributions=True)
    union = np.any(atom_matrix(3) == 1, axis=1).astype(float)
    assert fh.lower_distribution is not None and fh.upper_distribution is not None
    assert fh.lower == float(union @ fh.lower_distribution)
    assert fh.upper == float(union @ fh.upper_distribution)


# ------------------------------------------------------------ objective gauge


@pytest.mark.parametrize("d", [1e-12, 1e-14])
@pytest.mark.parametrize(
    "base",
    [
        np.asarray([0.0, 1.0, 0.0, 0.0]),  # clip moves mass inside the objective
        np.asarray([1.0, 0.0, 0.0, 1.0]),  # clip moves mass only outside it
    ],
)
def test_repair_acceptance_is_invariant_under_objective_gauge(
    monkeypatch: pytest.MonkeyPatch, d: float, base: np.ndarray
) -> None:
    candidate = [0.5 + d, -d, -d, 0.5 + d]

    def decision(objective: np.ndarray, maximize: bool) -> bool:
        try:
            _solve(monkeypatch, HALF, list(objective), [(0, candidate)] * 3, maximize=maximize)
        except ComputationUnresolvedError:
            return False
        return True

    reference = (decision(base, False), decision(base, True))
    for alpha, beta in ((4.0, 0.0), (1.0, 2.0), (4.0, 1000.0)):
        assert (
            decision(alpha * base + beta, False),
            decision(alpha * base + beta, True),
        ) == reference
    # A negative scale exchanges the minimization and maximization problems.
    for alpha, beta in ((-1.0, 0.0), (-4.0, 7.0)):
        assert (
            decision(alpha * base + beta, True),
            decision(alpha * base + beta, False),
        ) == reference


# ------------------------------------------------------------- row gauge (C)


def test_nearest_face_rows_rewrite_only_exactly_equivalent_rows() -> None:
    near_one = float.fromhex("0x1.fffffffd2dfe6p-1")
    matrix = np.asarray(
        [
            [1.0, 1.0, 1.0, 1.0],  # simplex: constant row, untouched
            [0.0, 1.0, 0.0, 1.0],  # near-one RHS: becomes the complement
            [0.0, 1.0, 0.0, 1.0],  # rare RHS: already nearest its face
            [0.1, 0.3, 0.7, 1.0],  # 0.1 - 1.0 is not exact in binary64: kept
        ]
    )
    rhs = np.asarray([1.0, near_one, 1e-11, 0.9])
    rows, values = nearest_face_rows(matrix, rhs)
    assert rows[1].tolist() == [-1.0, 0.0, -1.0, 0.0] and values[1] == near_one - 1.0
    for i in (0, 2, 3):
        assert rows[i].tolist() == matrix[i].tolist() and values[i] == rhs[i]
    # The rewritten row defines the same set on the simplex, in exact arithmetic.
    for law in ([Fraction(1, 4)] * 4, [Fraction(0), Fraction(1, 3), Fraction(0), Fraction(2, 3)]):
        declared = sum(Fraction(float(a)) * x for a, x in zip(matrix[1], law, strict=True))
        rewritten = sum(Fraction(float(a)) * x for a, x in zip(rows[1], law, strict=True))
        assert declared - Fraction(near_one) == rewritten - Fraction(float(values[1]))


def test_near_one_and_complement_encodings_agree() -> None:
    near_one = float.fromhex("0x1.fffffffd2dfe6p-1")
    labels = ("A", "B")
    query = LinearQuery.from_coefficients(labels, "P(A and not B)", [0, 1, 0, 0])
    direct = (
        AssumptionSet.empty(labels)
        .with_marginal_interval("A", 1.0, 1.0)
        .with_marginal_interval("B", near_one, near_one)
        .with_pairwise_joint_interval("A", "B", near_one, near_one)
    )
    rare = 1.0 - near_one
    complement = (
        AssumptionSet.empty(labels)
        .with_marginal_interval("A", 1.0, 1.0)
        .with_linear_constraint("P(not B)", [1.0, 1.0, 0.0, 0.0], "==", rare)
        .with_linear_constraint("P(not(A and B))", [1.0, 1.0, 1.0, 0.0], "==", rare)
    )
    for assumptions in (direct, complement):
        result = assumptions.identify(query)
        assert (result.lower_bound, result.upper_bound) == (rare, rare)
