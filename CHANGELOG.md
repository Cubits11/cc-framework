# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Preserve narrow declared intervals, rare positive LP atom masses, and distinct
  binary64 values in assumption hashes. Scale LP rows/objectives and validate
  witnesses relative to the declared constraints; remove midpoint collapse.
- Pass both feasibility tolerances on the Fréchet-class LP path. Refuse
  unsupported solver tolerances and model scales explicitly; document the
  numerical claim boundary in `docs/theory/numerical_contract.md`.
- Stop reporting numerical LP failures as infeasibility. `identified_region` and
  the LP branch of `frechet_bounds` now share one solver-to-witness path:
  - Returned witnesses contain no negative or above-one atom mass.
  - A clip is accepted only when every original row and the endpoint still
    validate.
  - Atoms forced to zero by an extreme declared right-hand side are fixed
    exactly.
  - Attempts are repeated at HiGHS' strictest supported tolerance.
  This fixes false `IdentificationInfeasibleError` on feasible mixed-scale
  declarations, such as a certain event combined with rare marginals.
- Refuse a `LinearQuery` or `LinearConstraint` built for one label order but
  used with another. Previously a `P(A)` query built under `("B", "A")` was
  silently evaluated as `P(B)` under `("A", "B")`. `.in_basis(labels)`
  re-indexes explicitly.
- Make LP numerics depend on the declaration's equivalence class, not on how it
  is written:
  - Each row is solved in its exactly equivalent form nearest its binding face,
    so `P(B) = 1 - 3.3e-10` now resolves `P(not B)` as sharply as declaring it
    directly.
  - Clip acceptance is invariant under `c -> alpha * c + beta`.
  - Reported endpoints are exactly their witnesses' values; post-solve snapping
    and clipping were removed.
  - Docstrings no longer call numerical endpoints "sharp" or solver-reported
    infeasibility "inconsistent".

### Compatibility

- Regenerate artifacts whose assumption hashes previously rounded small nonzero
  floats to zero. Old hashes cannot identify those declarations unambiguously.
- Invalid intervals previously clipped or collapsed now raise `ValueError`.
  LP models outside the documented numerical range and tolerances below
  `1e-10` now fail explicitly. Closed-form marginal-only bounds retain their
  wider numeric domain.
- New `ComputationUnresolvedError` (a `RuntimeError`, exported from
  `cc.kernel.strict`) is raised when no solver attempt yields a validated
  witness. Infeasibility errors are raised only when every attempt reports
  infeasibility. Code that caught the infeasibility errors to detect any LP
  failure must also catch this. Witness vectors from `frechet_bounds` and
  `identified_region` may differ from earlier releases, within the same
  validated rows.
- A query or constraint factory-built for a different label order now raises
  `ValueError`. Raw coefficient vectors are basis-unverified and unaffected.
- A declared value within about `1e-15` of either face of its row (for example
  `P(E) = 1 - 1e-16`) is now refused as below HiGHS' resolution. This matches
  its complement (`P(not E) = 1e-16`), which was already refused.
- Endpoints may now exceed `[min(c), max(c)]` by the witness's mass residual
  (at most `tol`) instead of being snapped.
- These are implementation/contract repairs, not new mathematical or empirical
  results. No deployment or measurement-validity claim is added.

## [0.3.0-rc1] - 2026-06-30

Release classification:

- **Paper Core v0.3** is release-candidate quality for reviewer use.
- **Enterprise Reference v0.1** remains an experimental reference architecture
  and is not promoted into the Paper Core release boundary.

### Added
- Release-candidate checklist for Paper Core v0.3 with required validation
  commands, optional skip policy, and explicit non-claims.
- Reviewer-facing documentation for the stable paper-core surface: finite-atom
  kernel, canonical metrics, endpoint witnesses, deterministic paper artifacts,
  validation matrix, and claim-bounded receipts.
- Clear Enterprise Reference v0.1 lane language for moto-backed AWS evidence
  integrity and dashboard smoke checks, separate from the paper-core lane.

### Changed
- README release framing now distinguishes release-candidate paper-core
  surfaces from experimental enterprise, dashboard, adapter, and legacy
  surfaces.
- Release documentation now records what passed, what was skipped or not run,
  and what the release explicitly does not claim.

### Validation
- Paper Core v0.3 validation evidence is recorded in
  `docs/release/V0_3_RC1_CHECKLIST.md`.
- Skipped optional lanes are treated as exclusions, not hidden passes.

### Non-Claims
- v0.3-rc1 does not prove deployment safety, certify deployed models, infer
  causality without causal assumptions, prove dataset representativeness, or
  establish enterprise production readiness.

### Breaking Changes
- None.

## [0.2.0] - 2026-01-14

### Added
- Evidence bundle runner and audit event override to support compliance workflows.
- Expanded guardrail adapter audits with evidence-based tests.

### Changed
- Made pytest coverage reporting opt-in to reduce default test overhead.
- Removed generated artifacts and log files from the repository to keep the tree clean.

### Breaking Changes
- None.

## [0.1.0] - 2025-08-27

### Added
- Initial release with core constructive-competition (CC) evaluation framework, guardrail adapters, and baseline configuration support.

### Breaking Changes
- None.
