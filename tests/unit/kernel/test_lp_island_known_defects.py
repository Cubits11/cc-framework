"""Known rare-probability defects that the LP numerical contract does not yet cover.

``frechet_sensitivity`` and ``stress`` do not use ``_numerics.solve_atom_lp``.
Active-constraint labels still use an absolute tolerance. One generated case
resolves for ``c`` but not for the equivalent ``-c``, and its lower endpoint is
outward. These strict xfails record reproduced results; a fix must flip its
test to a pass. See
docs/theory/numerical_contract.md and
audit/2026-10-30-lp-numerical-semantics/README.md.
"""

from __future__ import annotations

import numpy as np
import pytest

from cc.kernel import frechet_sensitivity as fs
from cc.kernel import stress
from cc.kernel.frechet_classes import atom_matrix, distribution_moments
from cc.kernel.strict import AssumptionSet, ComputationUnresolvedError, LinearQuery


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="unscaled LP with an absolute 1e-9 check erases 1e-11 marginals; returns [0, 0]",
)
@pytest.mark.parametrize(
    "query,expected",
    [(fs.any_event_query(2), (1e-11, 2e-11)), (fs.all_events_query(2), (0.0, 1e-11))],
)
def test_sharp_frechet_bounds_keep_rare_marginals(
    query: fs.LinearAtomQuery, expected: tuple[float, float]
) -> None:
    result = fs.sharp_frechet_bounds([1e-11, 1e-11], query)
    assert result.lower_bound == pytest.approx(expected[0], rel=1e-9, abs=0.0)
    assert result.upper_bound == pytest.approx(expected[1], rel=1e-9, abs=0.0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Wasserstein stress LP is unscaled at HiGHS default tolerances; rare marginal moves ~99%",
)
def test_stress_keeps_rare_failure_marginals_fixed() -> None:
    marginals = np.asarray([1e-11, 1e-9, 0.5])
    states = atom_matrix(marginals.size)
    baseline = np.prod(np.where(states == 1, marginals, 1.0 - marginals), axis=1)
    result = stress.stress_test(baseline, {"amount": 0.01, "metric": "wasserstein", "event": "and"})
    stressed = distribution_moments(result.stressed_distribution)[0]
    np.testing.assert_allclose(stressed, marginals, rtol=1e-9, atol=0.0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="active-constraint labels use an absolute tol, so a 1e-11 bound with full slack is 'active'",
)
def test_rare_bound_with_slack_is_not_reported_active() -> None:
    assumptions = AssumptionSet.empty(("A", "B")).with_marginal_interval("A", 0.0, 1e-11)
    result = assumptions.identify(LinearQuery.marginal(("A", "B"), "A"))
    assert "marginal:A:upper" not in result.active_constraints_lower
    assert "marginal:A:lower" not in result.active_constraints_upper


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="a positive conditioning probability at or below stress._TOL = 1e-10 is refused as zero",
)
def test_stress_conditions_on_a_rare_positive_failure_probability() -> None:
    # Little-endian atoms (A, B): P(A) = 5e-11 > 0, P(A and B | A) = 0.5 exactly.
    pmf = np.asarray([0.5, 2.5e-11, 0.5 - 5e-11, 2.5e-11])
    result = stress.composed_risk_given_guardrail_X_failure(pmf, 0)
    assert result.conditional_risk == pytest.approx(0.5, rel=1e-9, abs=0.0)


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason="a supplied pmf with a negative atom inside the -1e-10 envelope is clipped and renormalized",
)
def test_stress_refuses_a_baseline_with_negative_mass() -> None:
    pmf = np.asarray([0.5 + 5e-11, -5e-11, 0.25, 0.25])
    with pytest.raises(ValueError):
        stress.stress_test(pmf, {"amount": 0.01, "metric": "wasserstein", "event": "and"})


# Specimen from the audit's metamorphic battery (K3 sparse 1e-11 exact s0 pred).
# Exact identified interval, by rational vertex enumeration over these stored
# declarations: [0x1.5fd6p-37, 0x1.e345d18c1e150p-4].
SPECIMEN_MARGINALS = {
    "A": float.fromhex("0x1.c39745ce7c3d6p-1"),
    "B": float.fromhex("0x1.6cf8bae418680p-7"),
    "C": float.fromhex("0x1.c39745ce923acp-1"),
}
SPECIMEN_QUERY = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]
SPECIMEN_EXACT = (float.fromhex("0x1.5fd6p-37"), float.fromhex("0x1.e345d18c1e150p-4"))


def _specimen(sign: float) -> tuple[float, float] | None:
    labels = tuple(SPECIMEN_MARGINALS)
    assumptions = AssumptionSet.empty(labels)
    for label, value in SPECIMEN_MARGINALS.items():
        assumptions = assumptions.with_marginal_interval(label, value, value)
    query = LinearQuery.from_coefficients(labels, "q", [sign * v for v in SPECIMEN_QUERY])
    try:
        result = assumptions.identify(query)
    except ComputationUnresolvedError:
        return None
    if sign > 0:
        return result.lower_bound, result.upper_bound
    return -result.upper_bound, -result.lower_bound


def test_equivalent_objectives_never_give_contradictory_values() -> None:
    # Availability may differ between c and -c; a returned value may not
    # contradict the other representation or lie inside the exact interval
    # beyond the band.
    band = 1e-9 * SPECIMEN_EXACT[1] + 1e-13
    results = [r for r in (_specimen(1.0), _specimen(-1.0)) if r is not None]
    assert results, "at least one representation must resolve this feasible case"
    for low, high in results:
        assert low <= SPECIMEN_EXACT[0] + 1e-20 and high >= SPECIMEN_EXACT[1] - band
    if len(results) == 2:
        assert abs(results[0][0] - results[1][0]) <= band
        assert abs(results[0][1] - results[1][1]) <= band


@pytest.mark.xfail(
    strict=True,
    raises=ComputationUnresolvedError,
    reason="availability depends on the objective sign: c resolves, -c is unresolved",
)
def test_negated_objective_resolves_like_the_original() -> None:
    labels = tuple(SPECIMEN_MARGINALS)
    assumptions = AssumptionSet.empty(labels)
    for label, value in SPECIMEN_MARGINALS.items():
        assumptions = assumptions.with_marginal_interval(label, value, value)
    negated = LinearQuery.from_coefficients(labels, "-q", [-v for v in SPECIMEN_QUERY])
    assumptions.identify(negated)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="relaxation leaves this rare lower endpoint at 0 for an exact 1e-11 (outward)",
)
def test_specimen_lower_endpoint_is_sharp() -> None:
    result = _specimen(1.0)
    assert result is not None
    assert result[0] == pytest.approx(SPECIMEN_EXACT[0], rel=1e-9, abs=0.0)
