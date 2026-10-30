"""Relative checks that cannot hide a rare probability's entire value."""

from __future__ import annotations

import numpy as np
import pytest

from cc.kernel.strict import (
    AssumptionSet,
    LinearQuery,
    PairwiseDependence,
    frechet_bounds,
)

RARE = (1.0e-12, 1.0e-10, 5.0e-10, 1.0e-9, 1.000000001e-9, 1.0e-8)


@pytest.mark.parametrize("value", (0.0, *RARE))
def test_exact_rare_marginal_and_witnesses(value: float) -> None:
    assumptions = AssumptionSet.empty(("A",)).with_marginal_interval("A", value, value)
    query = LinearQuery.marginal(("A",), "A")
    result = assumptions.identify(query)
    for bound, witness in (
        (result.lower_bound, result.lower_solution),
        (result.upper_bound, result.upper_solution),
    ):
        assert bound == pytest.approx(value, rel=1e-10, abs=0.0)
        assert float(query.coefficients @ witness) == bound
        assert witness[1] == pytest.approx(value, rel=1e-10, abs=0.0)
        assert sum(witness) == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize("lo,hi", [(0.0, 1e-12), (0.0, 1e-9), (1e-12, 2e-12), (0.2, 0.2 + 5e-10)])
def test_narrow_declared_interval_is_preserved(lo: float, hi: float) -> None:
    assumptions = AssumptionSet.empty(("A",)).with_marginal_interval("A", lo, hi)
    assert [c.rhs for c in assumptions.constraints] == [lo, hi]
    result = assumptions.identify(LinearQuery.marginal(("A",), "A"))
    assert result.lower_bound == pytest.approx(lo, rel=1e-10, abs=0.0)
    assert result.upper_bound == pytest.approx(hi, rel=1e-10, abs=0.0)
    assert result.width == pytest.approx(hi - lo, rel=1e-6, abs=0.0)


@pytest.mark.parametrize("value", RARE)
@pytest.mark.parametrize("event", ["and", "or"])
def test_rare_frechet_lp_matches_closed_form_with_attaining_witnesses(
    value: float, event: str
) -> None:
    labels = ("A", "B")
    assumptions = AssumptionSet.empty(labels)
    for label in labels:
        assumptions = assumptions.with_marginal_interval(label, value, value)
    query = (LinearQuery.intersection if event == "and" else LinearQuery.union)(labels, labels)
    result = assumptions.identify(query)
    closed = frechet_bounds([value, value], event=event)
    lp = frechet_bounds([value, value], event=event, return_distributions=True)
    for lower, upper, low_witness, high_witness in (
        (result.lower_bound, result.upper_bound, result.lower_solution, result.upper_solution),
        (lp.lower, lp.upper, lp.lower_distribution, lp.upper_distribution),
    ):
        assert lower == pytest.approx(closed.lower, rel=1e-10, abs=0.0)
        assert upper == pytest.approx(closed.upper, rel=1e-10, abs=0.0)
        for endpoint, witness in ((lower, low_witness), (upper, high_witness)):
            assert witness is not None
            assert float(query.coefficients @ witness) == endpoint
            for label in labels:
                marginal = LinearQuery.marginal(labels, label).coefficients @ witness
                assert marginal == pytest.approx(value, rel=1e-10, abs=0.0)


def test_rare_pairwise_atom_is_preserved_by_both_lp_paths() -> None:
    labels = ("A", "B")
    assumptions = (
        AssumptionSet.empty(labels)
        .with_marginal_interval("A", 0.1, 0.1)
        .with_marginal_interval("B", 0.2, 0.2)
        .with_pairwise_joint_interval("A", "B", 1e-12, 1e-12)
    )
    result = assumptions.identify(LinearQuery.joint(labels, "A", "B"))
    lp = frechet_bounds(
        [0.1, 0.2],
        pairwise=[PairwiseDependence(i=0, j=1, kind="joint", value=1e-12)],
        return_distributions=True,
    )
    for bound in (result.lower_bound, result.upper_bound, lp.lower, lp.upper):
        assert bound == pytest.approx(1e-12, rel=1e-10, abs=0.0)


def test_small_linear_query_is_not_lost_to_dual_tolerance() -> None:
    assumptions = AssumptionSet.empty(("A",))
    result = assumptions.identify(LinearQuery.from_coefficients(("A",), "small", [0, 1e-12]))
    assert result.lower_bound == 0.0
    assert result.upper_bound == 1e-12


def test_exact_and_interval_rows_with_mixed_scales_remain_feasible() -> None:
    # Found by the broad property test: paired exact inequalities introduced
    # badly scaled redundant slacks despite the problem being feasible.
    rare = 2.6411741562668203e-8
    labels = ("A", "B")
    assumptions = (
        AssumptionSet.empty(labels)
        .with_marginal_interval("A", 0.25, 0.25)
        .with_marginal_interval("B", rare, rare)
        .with_pairwise_joint_interval("A", "B", 0, rare)
    )
    result = assumptions.identify(LinearQuery.joint(labels, "A", "B"))
    assert result.lower_bound == 0.0
    assert result.upper_bound == pytest.approx(rare, rel=1e-10, abs=0.0)


@pytest.mark.parametrize("rare", [1e-12, 1e-8])
def test_mixed_scale_third_guardrail_preserves_rare_atom(rare: float) -> None:
    labels = ("A", "B", "C")
    marginals = [0.625, 0.25, rare]
    assumptions = AssumptionSet.empty(labels)
    for label, marginal in zip(labels, marginals, strict=True):
        assumptions = assumptions.with_marginal_interval(label, marginal, marginal)
    query = LinearQuery.intersection(labels, labels)
    result = assumptions.identify(query)
    frechet = frechet_bounds(marginals, return_distributions=True)
    for lower, upper, witness in (
        (result.lower_bound, result.upper_bound, result.upper_solution),
        (frechet.lower, frechet.upper, frechet.upper_distribution),
    ):
        assert lower == 0.0
        assert upper == pytest.approx(rare, rel=1e-10, abs=0.0)
        assert witness is not None
        assert float(query.coefficients @ witness) == upper
        assert float(LinearQuery.marginal(labels, "C").coefficients @ witness) == pytest.approx(
            rare, rel=1e-10, abs=0.0
        )


@pytest.mark.parametrize("lo,hi", [(-1e-12, 0.5), (0.5, 1 + 1e-12), (1e-12, 0.0)])
def test_invalid_input_is_not_repaired_with_tolerance(lo: float, hi: float) -> None:
    with pytest.raises(ValueError):
        AssumptionSet.empty(("A",)).with_marginal_interval("A", lo, hi)


@pytest.mark.parametrize("tol", [0.0, 1e-12, float("nan"), float("inf")])
def test_unsupported_solver_tolerance_is_refused(tol: float) -> None:
    with pytest.raises(ValueError, match="feasibility_tol"):
        AssumptionSet.empty(("A",)).identify(LinearQuery.marginal(("A",), "A"), feasibility_tol=tol)
    with pytest.raises(ValueError, match="feasibility_tol"):
        frechet_bounds([0.1, 0.2], feasibility_tol=tol)


def test_unresolvable_model_is_refused_instead_of_erasing_a_declaration() -> None:
    assumptions = AssumptionSet.empty(("A",)).with_marginal_interval("A", 1e-20, 1e-20)
    with pytest.raises(ValueError, match="numerical resolution"):
        assumptions.identify(LinearQuery.marginal(("A",), "A"))


@pytest.mark.parametrize("field", ["rhs", "coefficient", "metadata"])
def test_hash_distinguishes_every_declared_float_including_adjacent_values(field: str) -> None:
    values = [0.0, 1e-12, float(np.nextafter(1e-12, 1.0)), 1e-10, 5e-10, 1e-9]
    hashes = []
    for value in values:
        assumptions = AssumptionSet.empty(
            ("A",), metadata={"rare": value} if field == "metadata" else {}
        )
        assumptions = assumptions.with_linear_constraint(
            "rare",
            [0.0, value if field == "coefficient" else 1.0],
            "<=",
            value if field == "rhs" else 1.0,
        )
        hashes.append(assumptions.stable_hash())
    assert len(set(hashes)) == len(values)


def test_hash_normalizes_signed_zero_only() -> None:
    positive = AssumptionSet.empty(("A",)).with_marginal_interval("A", 0.0, 0.0)
    negative = AssumptionSet.empty(("A",)).with_marginal_interval("A", -0.0, -0.0)
    assert positive.stable_hash() == negative.stable_hash()
