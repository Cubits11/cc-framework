"""Floating-point LP preparation; never change declared scientific values.

An LP solver returns a numerical candidate, not a probability law.  This
module owns the transition between the two for the finite-atom LPs:

    solver output -> admissible candidate -> probability witness

A witness is returned only when it is a genuine probability vector satisfying
every original row under ``residual_tolerance``.  A failure to obtain one is
``ComputationUnresolvedError``, never an infeasibility claim.  Infeasibility
is reported only when every solver attempt reports it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog  # type: ignore[import-untyped]

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
MIN_HIGHS_TOL = 1.0e-10
_ROUNDOFF = 100.0 * float(np.finfo(np.float64).eps)
# Explicit algorithms: "highs" leaves the choice to a HiGHS heuristic.
LP_ATTEMPTS: tuple[tuple[str, bool], ...] = (
    ("highs-ds", True),
    ("highs-ds", False),
    ("highs-ipm", False),
)


class ComputationUnresolvedError(RuntimeError):
    """Numerical computation could not establish a trustworthy result.

    No solver attempt produced a validated probability witness, and the
    attempts did not unanimously report infeasibility. Neither feasibility nor
    infeasibility of the declared constraints is asserted.
    """


@dataclass(frozen=True)
class AtomLPSolution:
    """A validated endpoint witness and the solver attempt that produced it."""

    value: float
    solution: FloatArray
    status: int
    message: str
    method: str
    presolve: bool
    solver_tol: float
    clipped: bool


def validate_tolerance(tol: float) -> None:
    """Refuse tolerances HiGHS would silently replace with its default."""
    if not np.isfinite(tol) or tol < MIN_HIGHS_TOL:
        raise ValueError(f"feasibility_tol must be finite and >= {MIN_HIGHS_TOL:g}.")


def scale_rows(matrix: FloatArray, rhs: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Make nonzero right-hand sides unit-sized without changing the LP.

    An absolute solver tolerance on an unscaled 1e-12 probability can erase
    the entire constraint. Divide each nonzero-RHS row by abs(rhs); normalize
    zero-RHS rows by their largest coefficient. Refuse a model outside HiGHS'
    default matrix range rather than let it discard nonzero coefficients.
    """
    scale = np.where(rhs != 0.0, np.abs(rhs), np.max(np.abs(matrix), axis=1))
    scale = np.where(scale == 0.0, 1.0, scale)
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = matrix / scale[:, None]
        scaled_rhs = rhs / scale
    magnitude = np.abs(scaled)
    if (
        not np.all(np.isfinite(scaled))
        or np.any(magnitude >= 1.0e15)
        or np.any((matrix != 0.0) & (magnitude <= 1.0e-9))
    ):
        raise ValueError("LP constraints exceed the supported numerical resolution of HiGHS.")
    return scaled, scaled_rhs


def scale_objective(objective: FloatArray) -> FloatArray:
    """Remove a simplex-constant offset and normalize the objective range."""
    with np.errstate(over="ignore", invalid="ignore"):
        shifted = objective - np.min(objective)
    span = float(np.max(shifted))
    if not np.isfinite(span):
        raise ValueError("LP objective exceeds the supported numerical resolution of HiGHS.")
    if span == 0.0:
        return np.zeros_like(objective)
    scaled = shifted / span
    if np.any((shifted != 0.0) & (scaled <= 1.0e-9)):
        raise ValueError("LP objective exceeds the supported numerical resolution of HiGHS.")
    return scaled


def residual_tolerance(
    matrix: FloatArray, rhs: FloatArray, solution: FloatArray, tol: float
) -> FloatArray:
    """Relative RHS allowance plus dot-product roundoff, including zero RHS.

    In particular a nonnegative event constrained to zero cannot acquire a
    positive mass merely because that mass is below an absolute tolerance.
    """
    roundoff = _ROUNDOFF * (np.abs(matrix) @ np.abs(solution) + np.abs(rhs))
    return tol * np.abs(rhs) + roundoff


def structurally_zero_atoms(
    a_eq: FloatArray,
    b_eq: FloatArray,
    a_ub: FloatArray | None,
    b_ub: FloatArray | None,
) -> BoolArray:
    """Return atoms that carry zero mass in every exactly feasible law.

    On the simplex ``x >= 0, sum(x) = 1`` a row value ``a @ x`` is a convex
    combination of the ``a_j`` on the support. ``a @ x = max(a)`` therefore
    forces every atom with ``a_j < max(a)`` to zero, and ``a @ x = min(a)`` or
    ``a @ x <= min(a)`` forces every atom with ``a_j > min(a)`` to zero.
    Repeating on the remaining support reaches a fixpoint. The comparisons are
    exact on the stored binary64 rows, so fixing these atoms at zero leaves the
    exact feasible set unchanged; for an indicator row, ``P(E) = 1`` removes
    the ``E = 0`` face and ``P(E) = 0`` removes the ``E = 1`` face.
    """
    zero = np.zeros(a_eq.shape[1], dtype=bool)
    if not _has_simplex_row(a_eq, b_eq):
        return zero
    rows: list[tuple[FloatArray, float, bool]] = [
        (a_eq[i], float(b_eq[i]), True) for i in range(a_eq.shape[0])
    ]
    if a_ub is not None and b_ub is not None:
        rows.extend((a_ub[i], float(b_ub[i]), False) for i in range(a_ub.shape[0]))
    changed = True
    while changed:
        changed = False
        for row, rhs, is_equality in rows:
            support = ~zero
            high = float(np.max(row[support]))
            low = float(np.min(row[support]))
            if high == low:
                continue
            if is_equality and rhs == high:
                zero |= support & (row < high)
            elif rhs == low:
                zero |= support & (row > low)
            else:
                continue
            changed = True
    return zero


def nearest_face_rows(matrix: FloatArray, rhs: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Rewrite each row as its exactly equivalent representative nearest a face.

    On the simplex, ``a @ x (= or <=) b`` and ``(a - m) @ x (= or <=) b - m`` are the
    same constraint for any ``m`` (see the gauge lemma in the numerical contract).
    For each row whose RHS lies in ``[min(a), max(a)]``, ``m`` is the extreme nearer to ``b``.
    The RHS then measures the distance to the binding face, so row scaling and
    the relative allowance protect a rare complement exactly as they protect a
    rare value. A row is rewritten only when every subtraction is exact in
    binary64. Otherwise the declared row is kept, because rewriting it would
    change the declared scientific value.
    """
    rows, values = matrix.copy(), rhs.copy()
    low, high = matrix.min(axis=1), matrix.max(axis=1)
    inside = (high > low) & (rhs >= low) & (rhs <= high)
    shift = np.where(rhs - low <= high - rhs, low, high)
    for i in np.flatnonzero(inside & (shift != 0.0)):
        declared = np.append(matrix[i], rhs[i])
        moved = declared - shift[i]
        if _subtraction_is_exact(declared, float(shift[i]), moved):
            rows[i], values[i] = moved[:-1], moved[-1]
    return rows, values


def solve_atom_lp(
    objective: FloatArray,
    a_eq: FloatArray,
    b_eq: FloatArray,
    a_ub: FloatArray | None,
    b_ub: FloatArray | None,
    *,
    maximize: bool,
    tol: float,
    infeasible_error: Callable[[str], Exception],
) -> AtomLPSolution:
    """Optimize ``objective`` over the atom polytope and return a witness.

    Attempts run in order until one yields a validated probability witness.
    ``infeasible_error`` is raised only if every attempt reports infeasibility;
    any other failure raises ``ComputationUnresolvedError``.
    """
    if _has_simplex_row(a_eq, b_eq):
        a_eq, b_eq = nearest_face_rows(a_eq, b_eq)
        if a_ub is not None and b_ub is not None:
            a_ub, b_ub = nearest_face_rows(a_ub, b_ub)
    zero = structurally_zero_atoms(a_eq, b_eq, a_ub, b_ub)
    bounds = [(0.0, 0.0) if fixed else (0.0, 1.0) for fixed in zero]
    scaled_objective = scale_objective(objective)
    c = -scaled_objective if maximize else scaled_objective
    scaled_eq, scaled_eq_rhs = scale_rows(a_eq, b_eq)
    scaled_ub, scaled_ub_rhs = (
        scale_rows(a_ub, b_ub) if a_ub is not None and b_ub is not None else (None, None)
    )
    reasons: list[str] = []
    infeasible_reports = 0
    for solver_tol in _solver_tolerances(tol):
        for method, presolve in LP_ATTEMPTS:
            label = f"{method} presolve={presolve} tol={solver_tol:g}"
            result: Any = linprog(
                c,
                A_ub=scaled_ub,
                b_ub=scaled_ub_rhs,
                A_eq=scaled_eq,
                b_eq=scaled_eq_rhs,
                bounds=bounds,
                method=method,
                options={
                    "presolve": presolve,
                    "dual_feasibility_tolerance": solver_tol,
                    "primal_feasibility_tolerance": solver_tol,
                },
            )
            status = int(result.status)
            if status == 2:
                infeasible_reports += 1
                reasons.append(f"{label}: solver reported infeasible")
                continue
            if status != 0 or result.x is None:
                reasons.append(f"{label}: solver status {status}: {result.message}")
                continue
            candidate = np.asarray(result.x, dtype=float)
            defect = _candidate_defect(candidate, a_eq, b_eq, a_ub, b_ub, tol)
            if defect is not None:
                reasons.append(f"{label}: {defect}")
                continue
            witness, defect = _probability_witness(
                candidate, objective, a_eq, b_eq, a_ub, b_ub, tol
            )
            if defect is not None:
                reasons.append(f"{label}: {defect}")
                continue
            return AtomLPSolution(
                value=float(objective @ witness),
                solution=witness,
                status=status,
                message=str(result.message),
                method=method,
                presolve=presolve,
                solver_tol=solver_tol,
                clipped=witness is not candidate,
            )
    if infeasible_reports == len(reasons):
        raise infeasible_error(
            f"all {infeasible_reports} solver attempts reported infeasibility "
            "(solver-reported, not an exact certificate)."
        )
    raise ComputationUnresolvedError(
        "No solver attempt produced a validated probability witness; feasibility "
        "of the declarations is not decided. " + "; ".join(reasons)
    )


def _has_simplex_row(a_eq: FloatArray, b_eq: FloatArray) -> bool:
    return any(b_eq[i] == 1.0 and bool(np.all(a_eq[i] == 1.0)) for i in range(a_eq.shape[0]))


def _subtraction_is_exact(declared: FloatArray, shift: float, moved: FloatArray) -> bool:
    # Knuth's TwoSum recovers the exact rounding error of declared - shift.
    back = moved + shift
    error = (declared - back) + (-shift - (moved - back))
    return bool(np.all(error == 0.0) and np.all(np.isfinite(moved)))


def _solver_tolerances(tol: float) -> tuple[float, ...]:
    # HiGHS bounds use an absolute tolerance while CC rows use a relative one,
    # so an atom at -tol can be unrepairable in any row with |rhs| < 1. Retry
    # with the strictest supported backend tolerance; validation stays at tol.
    return (tol,) if tol <= MIN_HIGHS_TOL else (tol, MIN_HIGHS_TOL)


def _candidate_defect(
    candidate: FloatArray,
    a_eq: FloatArray,
    b_eq: FloatArray,
    a_ub: FloatArray | None,
    b_ub: FloatArray | None,
    tol: float,
) -> str | None:
    """Describe why a solver vector is not even a repairable candidate."""
    if candidate.ndim != 1 or candidate.size != a_eq.shape[1]:
        return "candidate is not an atom vector"
    if not np.all(np.isfinite(candidate)):
        return "candidate contains non-finite atom masses"
    box = tol + _ROUNDOFF
    if np.any(candidate < -box):
        return f"candidate has negative atom mass {float(np.min(candidate)):.3e}"
    if np.any(candidate > 1.0 + box):
        return f"candidate has atom mass {float(np.max(candidate)):.3e} above 1"
    defect = _row_defect(candidate, a_eq, b_eq, a_ub, b_ub, tol)
    return None if defect is None else f"candidate {defect}"


def _probability_witness(
    candidate: FloatArray,
    objective: FloatArray,
    a_eq: FloatArray,
    b_eq: FloatArray,
    a_ub: FloatArray | None,
    b_ub: FloatArray | None,
    tol: float,
) -> tuple[FloatArray, str | None]:
    """Return the candidate itself, or its clip to [0, 1] if that still validates.

    Clipping must keep every row inside its allowance and may not move the
    reported endpoint, ``objective @ witness``, beyond ``_endpoint_allowance``.

    The objective is expressed as ``q = (c - min c) / (max c - min c)``, which is
    the same for every ``alpha * c + beta`` with ``alpha > 0``. A negative
    ``alpha`` turns it into ``1 - q``. Clipping also changes total mass. So the
    movement is the larger of ``|q @ d|`` and ``|(1 - q) @ d|`` for
    ``d = witness - candidate``. That quantity is the same for every equivalent
    objective and bounds the movement of the reported value in either direction.
    """
    if np.all((candidate >= 0.0) & (candidate <= 1.0)):
        candidate.setflags(write=False)
        return candidate, None
    witness = np.clip(candidate, 0.0, 1.0)
    defect = _row_defect(witness, a_eq, b_eq, a_ub, b_ub, tol)
    if defect is not None:
        return witness, f"clipping to [0, 1] breaks the candidate: {defect}"
    low, high = float(np.min(objective)), float(np.max(objective))
    if high > low:  # a constant objective has the same value on every law
        canonical = (objective - low) / (high - low)
        shift = witness - candidate
        moved = max(abs(float(canonical @ shift)), abs(float((1.0 - canonical) @ shift)))
        raw_value = float(canonical @ candidate) / float(np.sum(candidate))
        allowance = _endpoint_allowance(raw_value, witness, tol)
        if moved > allowance:
            return witness, (
                f"clipping to [0, 1] moves the canonical objective by {moved:.3e}, "
                f"beyond its allowance {allowance:.3e}"
            )
    witness.setflags(write=False)
    return witness, None


def _endpoint_allowance(raw_value: float, witness: FloatArray, tol: float) -> float:
    # The canonical value lies in [0, 1]; its precision scale is the distance to
    # the nearer face, so rare values near 0 and near 1 keep relative precision.
    # Both terms are unchanged by value -> 1 - value.
    face_distance = max(0.0, min(raw_value, 1.0 - raw_value))
    return tol * face_distance + _ROUNDOFF * (float(np.sum(np.abs(witness))) + 1.0)


def _row_defect(
    solution: FloatArray,
    a_eq: FloatArray,
    b_eq: FloatArray,
    a_ub: FloatArray | None,
    b_ub: FloatArray | None,
    tol: float,
) -> str | None:
    total = float(np.sum(solution))
    if abs(total - 1.0) > tol + _ROUNDOFF * (float(np.sum(np.abs(solution))) + 1.0):
        return f"sums to {total!r}, not 1"
    defect = _worst_row(a_eq @ solution - b_eq, a_eq, b_eq, solution, tol, absolute=True)
    if defect is not None:
        return f"violates equality {defect}"
    if a_ub is not None and b_ub is not None:
        defect = _worst_row(a_ub @ solution - b_ub, a_ub, b_ub, solution, tol, absolute=False)
        if defect is not None:
            return f"violates inequality {defect}"
    return None


def _worst_row(
    residuals: FloatArray,
    matrix: FloatArray,
    rhs: FloatArray,
    solution: FloatArray,
    tol: float,
    *,
    absolute: bool,
) -> str | None:
    excess = np.abs(residuals) if absolute else residuals
    allowance = residual_tolerance(matrix, rhs, solution, tol)
    violated = excess > allowance
    if not np.any(violated):
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(violated, excess / allowance, 0.0)
    row = int(np.argmax(ratio))
    return (
        f"row {row} by {float(residuals[row]):.3e} "
        f"({float(ratio[row]):.3g}x its allowance {float(allowance[row]):.3e})"
    )
