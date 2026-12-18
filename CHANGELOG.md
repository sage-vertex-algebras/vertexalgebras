# Changelog

All notable changes to `sage-vertex-algebras`. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/): each version
lists what was added, changed, deprecated, removed and fixed. Versions
are numbered as Python packages are; until 0.1.0 the interface may still
change.

## [Unreleased]

### Added

- **Intertwining operators** (`vertex_algebras.intertwining_operator`):
  a base class for intertwining operators of type (M3; M1 M2) with their
  products `nproduct` and `ope` (modes in a coset of the integers), the
  transpose, and category checks of the Jacobi identity; the module action
  as an intertwining operator; intertwining operators of lattice modules
  (`V.intertwining_operator(M1, M2)` for lattice vertex algebras, also
  for rational inner products of the cosets; products by the C++ lattice
  engine).
- **Screening twists** (`M.screening_twist(v, W)`, Adamović–Milas): a
  module of a subalgebra W in the kernel of a screening operator on
  M ⊕ M', with the action deformed by Li's Δ-operator of the screening
  current v. L_0 is in general not diagonalisable: for example the
  projective cover of the vacuum module of the triplet algebra W(2),
  and logarithmic modules of the triplet algebras W(p) and W(p, p').
  `M.double_screening_twist(v1, v2, W)` deforms by two screenings
  (Adamović–Milas' modules with Jordan blocks of L_0 of rank 3; for the
  c = 0 triplet algebra W(2, 3) modules with the composition factors
  and socles of the projective covers P(1) and P(5)). The deformed action is computed with the Jacobi identity of
  the intertwining operators, without forming the deformed states, so
  large states (such as the composites of W(2, 3)'s weight-15 fields)
  act quickly.
- **Ext^1 from the definition** (`vertex_algebras.module_ext_by_definition`):
  `M.ext1_up_to(N, depth, algorithm='definition')` computes extensions as
  cocycles modulo coboundaries in a window of weights, from a presentation
  of the vertex algebra by strong generators, with no projective cover or
  Zhu algebra. It gives an upper bound for the dimension, so a computed 0
  proves that every extension splits (when M is generated in the window and
  every submodule of N meets it). Ranks are exact over the rationals, mod
  a prime (`modulus=p`), or mod several primes with the zero certified
  exactly over the rationals (`certify=True`).
- **Invariant bilinear forms** (`vertex_algebras.module_invariant_forms`):
  `M.invariant_forms_up_to(depth)` computes the bilinear forms on the
  weight spaces of M up to the lowest weight plus `depth` that satisfy the
  invariance relation of the contragredient module (Frenkel–Huang–Lepowsky)
  for the generators of the vertex algebra; generators need not be
  quasi-primary, and L_0 may have Jordan blocks. A module map M -> M' gives
  such a form, so the dimension bounds dim Hom(M, M') when M is generated
  in the window, and the ranks per weight show whether a form is
  nondegenerate (e.g. to show that a module is self-contragredient). Ranks
  exact over the rationals or mod a prime (`modulus=p`, still an upper
  bound).
- **Top quotients of induced modules** (`vertex_algebras.top_quotient_module`):
  `M.top_quotient()` for a module induced from a (higher) Zhu algebra
  module is the quotient by the largest submodule meeting the top levels
  trivially, computed degree by degree from lowering data by a C++ engine
  (threads; over the rationals and prime fields), with neither the PBW basis
  of the induced module nor the relations of a quotient vertex algebra. For
  a simple top this is the simple module; for a non-simple top it can be a
  projective cover, for example P(0) of the triplet algebras W(2) and
  W(2, 3) from a Jordan block of L_0 on the top.
- `VERTEX_ALGEBRAS_INTERN=1`: the C++ engine of induced modules over the
  rationals stores each distinct coefficient of its caches once, packed
  (about 2.5 times less memory, about 15% slower), for modules too large for
  memory. Results do not depend on it.

### Changed

- `M.ext1_up_to(N, depth, cover)`: the cover is now optional, and
  `algorithm=` chooses between `'cover'` (the projective cover, as before)
  and `'definition'`. Without `algorithm`, a given cover selects `'cover'`.
  Existing calls are unchanged.
- Faster linear algebra modulo a prime: spans over a prime field GF(p),
  p < 2^63, eliminate in C++ as those over the rationals do (for example
  the computations of `ext1_up_to` and `invariant_forms_up_to` with
  `modulus=`). With several threads (`VertexAlgebraParallelism`), each
  batch of vectors is first reduced in parallel, over the rationals and
  modulo a prime (the same results for any number of threads).
- Faster screening twists: the action by the deformed states is summed in
  C++, with the products of basis vectors memoized there and computed in
  batches; `ext1_up_to(..., algorithm='definition')` and
  `invariant_forms_up_to` also pause Python's cyclic garbage collector.
  For the W(2, 3) projectives: the invariant forms of P(5) in weights <= 7
  in 75 s instead of 8 minutes, Ext^1(P(1), W(2)) modulo a prime in under
  3 minutes instead of 41 (with the faster pivots of spans and the
  memoized grades of lattice modules). `ext1_up_to(...,
  algorithm='definition')` computes the action of each generator on the
  window at once; screening twists compute such batches of actions in
  threads (`VertexAlgebraParallelism`). Spans over GF(p) no longer collect and
  rank all their keys again before every batch. Quotient modules act on
  batches of vectors through their cover module's batch (for example a
  simple module found as a submodule of a quotient of a screening twist).
  Modulo a prime, the equations of the nonlinear OPEs and the relations
  are built in C++ (with the exact module actions still from Python):
  Ext^1(P(5), W(5)) modulo a prime in 36 minutes instead of 12.7 hours,
  with the same equations and peak memory (about 30 GB).
  Over QQ, the bound after each batch of equations is counted without an
  echelon form, and spans keep an exact basis of their annihilator for
  larger codimensions, updated by a correction of the rank of each batch;
  the equations of several batches are inserted together while they
  cannot bring the bound to 0; the sums of memoized parts of the equations
  run in Python integers over a common denominator: Ext^1(P(1), W(7))
  exactly in 13 minutes, about 5 times faster, with half the peak memory
  (13 GB).

### Fixed

- The reduced echelon rows of a span read straight after a batch switched it
  to the dense backend raised an `AttributeError` (internal `_Block.rows()`).
- Presentations split by a horizontal grading: `P.relations(w)` without a
  grade raised `ValueError` instead of returning the relations of all
  grades, and checking a morphism out of such a presentation
  (`P.hom(images, check_weight=w)`) raised a `TypeError`.

## [0.1.0a6] - 2026-11-30

Third preview release: Zhu's C_2 algebra, faster ideals, submodules and
induced modules, and the reference manual online. The project has moved
to the GitHub organisation `sage-vertex-algebras`.

### Added

- The reference manual is online:
  https://sage-vertex-algebras.github.io/vertexalgebras/ (linked from the
  README and the package's PyPI page).
- **Zhu's C_2 algebra** R_V = V/C_2(V) with its Poisson bracket
  (`V.c2_algebra()`, for conformally graded vertex algebras):
  elements, `lift`, `poisson_bracket`; bases of C_2(V) and of R_V by
  weight, also by horizontal grade; the character; a presentation as a
  quotient of a polynomial ring up to a weight (`cover_ring`,
  `ideal_up_to`); C_2-cofiniteness (`is_c2_cofinite`: `True` or
  `Unknown`) and the associated variety up to a weight; the arc algebra,
  its character and a test of classical freeness up to a weight
  (`arc_ideal_up_to`, `arc_algebra_character`,
  `is_classically_free_up_to`). For universal vertex algebras R_V is
  the polynomial algebra on the generators, read off without linear
  algebra; lattice vertex algebras of lattices that are not positive
  definite have R_V = 0.
- Example notebook `17_c2_algebras.ipynb`: the C_2 algebra of the
  Virasoro algebra and of minimal models, presentations, associated
  varieties, arc algebras and the Rogers–Ramanujan identities.

### Changed

- The project moved to the GitHub organisation `sage-vertex-algebras`:
  the repository is now https://github.com/sage-vertex-algebras/vertexalgebras
  (the old addresses redirect); all links point there.
- Ideals and submodules are computed faster: raising operators are
  applied in a fixed order only, products are computed in batches, and
  submodules skip the weight spaces their generators cannot reach (about
  three times faster for the ideal of L_1(sl_2) up to weight 10, about
  twice as fast for submodules of affine modules). The results are the
  same.
- Induced modules of quotients (`induced_module_up_to`), projective
  covers and Ext^1 are about 10% faster: no actions into pieces the
  relations already fill, cached conversions of the engines'
  coefficients, the recursion of the higher Zhu algebras' module
  matrices shared by all modules of an algebra. The results are the
  same.
- README: the quick install is a list of steps; using the notebooks and
  testing the installation have their own sections, for every way of
  installing; the hints are under "Troubleshooting".

### Fixed

- README, "Testing the installation": with Sage 10.10 the doctest
  command also ran pytest and ended with "no tests ran" instead of "All
  tests passed!"; the command now tests the installed package's files.

## [0.1.0a5] - 2026-11-24

Second preview release. This release is about installation; the
mathematics is unchanged from 0.1.0a4.

### Added

- `install.sh`: installs Miniforge (unless conda is installed already),
  a conda environment with SageMath, the package and a copy of the
  example notebooks, on Linux, macOS and Windows (in WSL), asking before
  each step; no administrator rights, no changes to shell settings.
- The example notebooks and the test suite come with the package:
  `python -m vertex_algebras.examples <folder>` copies the notebooks,
  their guide and the tests to a new folder.
- README: sections on upgrading and uninstalling.

### Changed

- SageMath 10.10 or later is required (was 10.9). Importing the package
  with an older Sage stops with a message saying so.
- README: the installation guide is rewritten (quick install, conda and
  pip, from the repository).
- The interrupt (Ctrl-C) time limits of the extended tests allow for
  slower machines.

### Fixed

- `tests/platform_report.sh` works in a downloaded release folder and in
  a copied notebook folder, and no longer shows a build error when the
  package was installed with pip.

### Removed

- Support for Sage 10.9, whose doctester crashed on macOS (the known
  issue of 0.1.0a4).

## [0.1.0a4] - 2026-11-21

First public preview release.

[Unreleased]: https://github.com/sage-vertex-algebras/vertexalgebras/compare/v0.1.0a6...HEAD
[0.1.0a6]: https://github.com/sage-vertex-algebras/vertexalgebras/compare/v0.1.0a5...v0.1.0a6
[0.1.0a5]: https://github.com/sage-vertex-algebras/vertexalgebras/compare/v0.1.0a4...v0.1.0a5
[0.1.0a4]: https://github.com/sage-vertex-algebras/vertexalgebras/releases/tag/v0.1.0a4
