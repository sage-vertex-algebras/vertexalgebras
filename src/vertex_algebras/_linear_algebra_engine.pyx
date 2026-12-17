# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) Cardiff University 2026
r"""
Cython wrapper of ``_linear_algebra_engine.hpp``: sparse reduced echelon forms
in C++ over rational function fields ``QQ(x_1, ..., x_n)`` (FLINT
``fmpz_mpoly_q``) and number fields (FLINT ``nf_elem``), built when the
package is installed (``meson.build``).  Sage-free: keys are
integer ids, coefficients engine terms ``(exponents, num, den)``:

- :class:`Echelon` (``QQ(x...)``): a coefficient is a fraction ``(numerator,
  denominator)`` of polynomials, or (``*_lifted``) one polynomial in
  ``x_1..x_n, u_1..u_m`` with ``u_j = 1/p_j`` (:meth:`Echelon.set_subst`);
- :class:`NFEchelon`: a polynomial in the generator ``t`` of the field;
- :class:`QEchelon_`, :class:`ModEchelon_` (``QQ``, ``GF(p)``): a fraction
  of integers (the sparse phase of ``_keyed_spans._Block``);
- :class:`BilinearSums_`: memoized sums of bilinear maps over ``QQ`` (the
  action of ``module_twists.SectorTwistedModule``).

Used by ``_keyed_spans._FracBlock`` and ``_EngineSpan``.

AUTHORS:

- Christopher Raymond, Simon Wood (2026): initial version
"""
include "_engine_base.pxi"
from libcpp cimport bool as cbool
from libc.stdint cimport int64_t, uint64_t
from libc.string cimport memcpy

cdef extern from "_linear_algebra_engine.hpp" namespace "vae":
    ctypedef vector[pair[uint32_t, pair[CoefData, CoefData]]] FracData
    ctypedef vector[pair[uint32_t, CoefData]] PolyData
    cdef cppclass FracEchelon:
        FracEchelon(long, cbool) except +_raise_error
        void set_subst(const vector[CoefData] &) except +_raise_error
        void set_rank(uint32_t, int64_t)
        vector[cbool] insert_frac(const vector[FracData] &, PollFn) except +_raise_error
        vector[cbool] insert_lifted(const vector[PolyData] &, PollFn) except +_raise_error
        cbool contains_frac(const FracData &, PollFn) except +_raise_error
        cbool contains_lifted(const PolyData &, PollFn) except +_raise_error
        FracData reduce_frac(const FracData &, PollFn) except +_raise_error
        FracData coordinates_frac(const FracData &, cbool &, PollFn) except +_raise_error
        FracData coordinates_lifted(const PolyData &, cbool &, PollFn) except +_raise_error
        vector[uint32_t] pivots()
        FracData row(uint32_t) except +_raise_error
        vector[cbool] done
    cdef cppclass NFEchelon:
        NFEchelon(const CoefData &, cbool) except +_raise_error
        void set_rank(uint32_t, int64_t)
        vector[cbool] insert_many(const vector[PolyData] &, PollFn) except +_raise_error
        cbool contains(const PolyData &, PollFn) except +_raise_error
        PolyData reduce(const PolyData &, PollFn) except +_raise_error
        PolyData coordinates(const PolyData &, cbool &, PollFn) except +_raise_error
        vector[uint32_t] pivots()
        PolyData row(uint32_t) except +_raise_error
        vector[cbool] done


cdef extern from "_linear_algebra_engine.hpp" namespace "vae":
    ctypedef vector[pair[uint32_t, pair[Num, Num]]] QData
    cdef cppclass QEchelon:
        QEchelon(cbool) except +_raise_error
        void set_rank(uint32_t, int64_t)
        void set_nlabels(uint32_t)
        void load_row(uint32_t, const QData &, const QData &) except +_raise_error
        vector[cbool] insert_many(const vector[QData] &, PollFn, int) except +_raise_error nogil
        double fill(int64_t)
        vector[pair[uint32_t, pair[QData, QData]]] rows() except +_raise_error
        vector[uint32_t] keys() except +_raise_error
        vector[pair[uint32_t, QData]] row_list() except +_raise_error
        vector[uint32_t] pivots()
        vector[cbool] done
    cdef cppclass ModEchelon:
        ModEchelon(cbool, uint64_t) except +_raise_error
        void set_rank(uint32_t, int64_t)
        void set_nlabels(uint32_t)
        void load_row(uint32_t, const QData &, const QData &) except +_raise_error
        vector[cbool] insert_many(const vector[QData] &, PollFn, int) except +_raise_error nogil
        double fill(int64_t)
        vector[pair[uint32_t, pair[QData, QData]]] rows() except +_raise_error
        vector[uint32_t] keys() except +_raise_error
        vector[pair[uint32_t, QData]] row_list() except +_raise_error
        vector[uint32_t] pivots()
        vector[cbool] done


cdef QData _q_in(object v) except *:
    cdef QData d
    cdef pair[uint32_t, pair[Num, Num]] t
    for k, num, den in v:
        t.first = k
        _num_in(t.second.first, num)
        _num_in(t.second.second, den)
        d.push_back(t)
    return d


cdef list _q_out(const QData &d):
    cdef list out = []
    cdef size_t i
    for i in range(d.size()):
        out.append((d[i].first, _num_out(d[i].second.first), _num_out(d[i].second.second)))
    return out


cdef class QEchelon_:
    r"""
    A sparse reduced echelon form over `\QQ` (FLINT ``fmpq``): the sparse
    phase of ``_keyed_spans._Block`` over ``QQ`` (same pivots: the key of
    largest rank; combos by label index).  Vectors are lists of
    ``(key id, numerator, denominator)`` (Python integers).

    EXAMPLES::

        sage: from vertex_algebras._linear_algebra_engine import QEchelon_
        sage: E = QEchelon_(True); E.set_ranks([(0, 0), (1, 1), (2, 2)])
        sage: E.insert_many([[(0, 1, 1), (1, 2, 1)], [(0, 2, 1), (1, 4, 1)], [(1, 1, 3), (2, 1, 1)]])
        [True, False, True]
        sage: E.rows()          # e_0/2 + e_1, and v_3 - row_1/3 = -e_0/6 + e_2 (combos: accepted vectors 0, 1)
        [(1, [(0, 1, 2), (1, 1, 1)], [(0, 1, 2)]),
         (2, [(0, -1, 6), (2, 1, 1)], [(0, -1, 6), (1, 1, 1)])]
        sage: E.fill(3)
        0.7
    """
    cdef QEchelon *e

    def __cinit__(self, bint combos):
        """
        An empty echelon form.

        TESTS::

            sage: from vertex_algebras._linear_algebra_engine import QEchelon_
            sage: QEchelon_(False).rows(), QEchelon_(False).fill(5)
            ([], 0.0)
        """
        self.e = new QEchelon(combos)

    def __dealloc__(self):
        del self.e

    def set_ranks(self, ranks):
        """
        ``ranks``: pairs ``(key id, rank)``; the pivot of a new row is its
        key of largest rank.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import QEchelon_
            sage: E = QEchelon_(False); E.set_ranks([(0, 1), (1, 0)])
            sage: E.insert_many([[(0, 1, 1), (1, 1, 1)]]); E.rows()[0][0]
            [True]
            0
        """
        for k, r in ranks:
            self.e.set_rank(k, r)

    def set_nlabels(self, n):
        """
        The label index of the next inserted vector (combos refer to label
        indices): the number of vectors a loaded block already labelled.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import QEchelon_
            sage: E = QEchelon_(True); E.set_nlabels(5)
            sage: E.insert_many([[(0, 2, 1)]]); E.rows()
            [True]
            [(0, [(0, 1, 1)], [(5, 1, 2)])]
        """
        self.e.set_nlabels(n)

    def load_row(self, p, row, combo):
        """
        Load an existing row ``(pivot, row, combo)`` (e.g. of a Python block).

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import QEchelon_
            sage: E = QEchelon_(True); E.set_ranks([(0, 0), (1, 1)]); E.set_nlabels(1)
            sage: E.load_row(1, [(0, 1, 1), (1, 1, 1)], [(0, 1, 1)])
            sage: E.insert_many([[(1, 1, 1)], [(0, 1, 1), (1, 1, 1)]])
            [True, False]
            sage: E.load_row(1, [], [])
            Traceback (most recent call last):
            ...
            ValueError: pivot already loaded
        """
        self.e.load_row(p, _q_in(row), _q_in(combo))

    def insert_many(self, vecs, int nthreads=1):
        """
        Insert the vectors; return for each whether it was independent (an
        interrupt keeps the committed ones: :meth:`done`).

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import QEchelon_
            sage: E = QEchelon_(False)
            sage: E.insert_many([[(0, 1, 2)], [(0, 3, 1)], [(1, 2**70, 3)]])
            [True, False, True]

        TESTS:

        With threads (each batch reduced by the rows of its start in
        parallel, then inserted in order): the same flags, rows and combos
        as one by one::

            sage: set_random_seed(5)
            sage: def rv(): return [(randint(0, 40), randint(-9, 9), randint(1, 4)) for _ in range(randint(1, 8))]
            sage: batches = [[rv() for _ in range(30)] for _ in range(6)]
            sage: A, B = QEchelon_(True), QEchelon_(True)
            sage: fa = [f for b in batches for f in A.insert_many(b)]
            sage: fb = [f for b in batches for f in B.insert_many(b, nthreads=3)]
            sage: fa == fb, A.rows() == B.rows(), fa.count(True)
            (True, True, 41)
        """
        cdef vector[QData] vs
        cdef vector[cbool] r
        for v in vecs:
            vs.push_back(_q_in(v))
        if nthreads > 1:
            with nogil:
                r = self.e.insert_many(vs, <PollFn>_poll, nthreads)
        else:
            r = self.e.insert_many(vs, <PollFn>_poll, 1)
        return list(r)

    def done(self):
        """
        The flags of the vectors of the last batch committed so far.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import QEchelon_
            sage: E = QEchelon_(False); _ = E.insert_many([[(0, 1, 1)], [(0, 2, 1)]]); E.done()
            [True, False]
        """
        return list(self.e.done)

    def fill(self, ncols):
        """
        ``_Block._fill``: entries of the rows and combos over
        ``r (ncols + r)``.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import QEchelon_
            sage: E = QEchelon_(True); _ = E.insert_many([[(0, 1, 1), (1, 1, 1)]]); E.fill(2)
            1.0
        """
        return self.e.fill(ncols)

    def keys(self):
        """
        The key ids of the rows, sorted.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import QEchelon_
            sage: E = QEchelon_(False); _ = E.insert_many([[(3, 2, 1), (4, -1, 5)], [(7, 1, 1)]])
            sage: E.keys()
            [3, 4, 7]
        """
        return list(self.e.keys())

    def pivots(self):
        """
        The pivot key ids, in insertion order (without converting the
        rows).

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import QEchelon_
            sage: E = QEchelon_(False); _ = E.insert_many([[(3, 2, 1), (4, -1, 5)], [(7, 1, 1)], [(3, 1, 1)]]); E.pivots()
            [4, 7, 3]
        """
        return list(self.e.pivots())

    def row_list(self):
        """
        The rows without their combos, ``(pivot, row)``, pivots in
        insertion order.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import QEchelon_
            sage: E = QEchelon_(True); _ = E.insert_many([[(3, 2, 1), (4, -1, 5)]]); E.row_list()
            [(4, [(3, -10, 1), (4, 1, 1)])]
        """
        cdef vector[pair[uint32_t, QData]] r = self.e.row_list()
        cdef size_t i
        return [(r[i].first, _q_out(r[i].second)) for i in range(r.size())]

    def rows(self):
        """
        All rows ``(pivot, row, combo)``, pivots in insertion order.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import QEchelon_
            sage: E = QEchelon_(False); _ = E.insert_many([[(3, 2, 1), (4, -1, 5)]]); E.rows()
            [(4, [(3, -10, 1), (4, 1, 1)], [])]
        """
        cdef vector[pair[uint32_t, pair[QData, QData]]] r = self.e.rows()
        cdef size_t i
        return [(r[i].first, _q_out(r[i].second.first), _q_out(r[i].second.second))
                for i in range(r.size())]


cdef class ModEchelon_:
    r"""
    A sparse reduced echelon form over `\GF{p}`, ``p`` a prime below
    `2^{63}` (FLINT ``nmod``): :class:`QEchelon_` over a prime field (the
    sparse phase of ``_keyed_spans._Block`` over ``GF(p)``).  Vectors are
    lists of ``(key id, numerator, denominator)`` (Python integers; the
    denominator must be a unit modulo ``p``); output coefficients are
    ``(key id, value, 1)`` with ``0 <= value < p``.  The caller checks
    that ``p`` is prime.

    EXAMPLES::

        sage: from vertex_algebras._linear_algebra_engine import ModEchelon_
        sage: E = ModEchelon_(True, 7); E.set_ranks([(0, 0), (1, 1), (2, 2)])
        sage: E.insert_many([[(0, 1, 1), (1, 2, 1)], [(0, 2, 1), (1, 4, 1)], [(1, 1, 3), (2, 1, 1)]])
        [True, False, True]
        sage: E.rows()          # as QEchelon_, modulo 7: 1/2 = 4, -1/6 = 1
        [(1, [(0, 4, 1), (1, 1, 1)], [(0, 4, 1)]), (2, [(0, 1, 1), (2, 1, 1)], [(0, 1, 1), (1, 1, 1)])]
        sage: E.fill(3), E.keys(), E.row_list()[0]
        (0.7, [0, 1, 2], (1, [(0, 4, 1), (1, 1, 1)]))
        sage: E.insert_many([[(3, 7, 1)], [(3, -1, 1)], [(4, 2**70, 2**65 + 1)]])
        [False, True, True]
        sage: E.set_nlabels(9); E.load_row(5, [(5, 1, 1)], [(9, 1, 1)]); E.insert_many([[(5, 3, 1)]])
        [False]
        sage: E.done()
        [False]

    TESTS::

        sage: ModEchelon_(False, 7).insert_many([[(0, 1, 7)]])
        Traceback (most recent call last):
        ...
        ValueError: denominator divisible by the modulus
        sage: ModEchelon_(False, 1)
        Traceback (most recent call last):
        ...
        ValueError: ModFld: modulus out of range
        sage: E = ModEchelon_(False, 2**61 - 1); E.insert_many([[(0, -1, 1), (1, 2**61, 1)]]); E.rows()
        [True]
        [(1, [(0, 2305843009213693950, 1), (1, 1, 1)], [])]
    """
    cdef ModEchelon *e

    def __cinit__(self, bint combos, p):
        self.e = new ModEchelon(combos, <uint64_t>int(p))

    def __dealloc__(self):
        del self.e

    def set_ranks(self, ranks):
        """
        As :meth:`QEchelon_.set_ranks`.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import ModEchelon_
            sage: E = ModEchelon_(False, 5); E.set_ranks([(0, 1), (1, 0)])
            sage: E.insert_many([[(0, 1, 1), (1, 1, 1)]]); E.rows()[0][0]
            [True]
            0
        """
        for k, r in ranks:
            self.e.set_rank(k, r)

    def set_nlabels(self, n):
        """
        As :meth:`QEchelon_.set_nlabels`.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import ModEchelon_
            sage: E = ModEchelon_(True, 5); E.set_nlabels(5)
            sage: E.insert_many([[(0, 2, 1)]]); E.rows()
            [True]
            [(0, [(0, 1, 1)], [(5, 3, 1)])]
        """
        self.e.set_nlabels(n)

    def load_row(self, p, row, combo):
        """
        As :meth:`QEchelon_.load_row`.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import ModEchelon_
            sage: E = ModEchelon_(True, 5); E.load_row(0, [(0, 1, 1)], [(0, 1, 1)]); E.rows()
            [(0, [(0, 1, 1)], [(0, 1, 1)])]
        """
        self.e.load_row(p, _q_in(row), _q_in(combo))

    def insert_many(self, vecs, int nthreads=1):
        """
        As :meth:`QEchelon_.insert_many`.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import ModEchelon_
            sage: ModEchelon_(False, 3).insert_many([[(0, 1, 2)], [(0, 3, 1)], [(1, 4, 1)]])
            [True, False, True]

        TESTS:

        With threads, as :meth:`QEchelon_.insert_many` (also the combos)::

            sage: set_random_seed(5)
            sage: def rv(): return [(randint(0, 40), randint(-9, 9), 1) for _ in range(randint(1, 8))]
            sage: batches = [[rv() for _ in range(30)] for _ in range(6)]
            sage: for combos in [False, True]:
            ....:     A, B = ModEchelon_(combos, 101), ModEchelon_(combos, 101)
            ....:     fa = [f for b in batches for f in A.insert_many(b)]
            ....:     fb = [f for b in batches for f in B.insert_many(b, nthreads=3)]
            ....:     assert fa == fb and A.rows() == B.rows()
            sage: fa.count(True)
            41
        """
        cdef vector[QData] vs
        cdef vector[cbool] r
        for v in vecs:
            vs.push_back(_q_in(v))
        if nthreads > 1:
            with nogil:
                r = self.e.insert_many(vs, <PollFn>_poll, nthreads)
        else:
            r = self.e.insert_many(vs, <PollFn>_poll, 1)
        return list(r)

    def done(self):
        """
        As :meth:`QEchelon_.done`.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import ModEchelon_
            sage: E = ModEchelon_(False, 3); _ = E.insert_many([[(0, 1, 1)], [(0, 2, 1)]]); E.done()
            [True, False]
        """
        return list(self.e.done)

    def fill(self, ncols):
        """
        As :meth:`QEchelon_.fill`.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import ModEchelon_
            sage: E = ModEchelon_(True, 3); _ = E.insert_many([[(0, 1, 1), (1, 1, 1)]]); E.fill(2)
            1.0
        """
        return self.e.fill(ncols)

    def keys(self):
        """
        As :meth:`QEchelon_.keys`.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import ModEchelon_
            sage: E = ModEchelon_(False, 3); _ = E.insert_many([[(3, 2, 1), (4, 1, 1)], [(7, 1, 1)]]); E.keys()
            [3, 4, 7]
        """
        return list(self.e.keys())

    def pivots(self):
        """
        The pivot key ids, in insertion order (without converting the
        rows).

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import ModEchelon_
            sage: E = ModEchelon_(False, 5); _ = E.insert_many([[(3, 2, 1), (4, 1, 1)], [(7, 1, 1)], [(3, 1, 1)]]); E.pivots()
            [4, 7, 3]
        """
        return list(self.e.pivots())

    def row_list(self):
        """
        As :meth:`QEchelon_.row_list`.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import ModEchelon_
            sage: E = ModEchelon_(True, 3); _ = E.insert_many([[(3, 2, 1), (4, 1, 1)]]); E.row_list()
            [(4, [(3, 2, 1), (4, 1, 1)])]
        """
        cdef vector[pair[uint32_t, QData]] r = self.e.row_list()
        cdef size_t i
        return [(r[i].first, _q_out(r[i].second)) for i in range(r.size())]

    def rows(self):
        """
        As :meth:`QEchelon_.rows`.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import ModEchelon_
            sage: E = ModEchelon_(True, 3); _ = E.insert_many([[(3, 2, 1), (4, 1, 1)]]); E.rows()
            [(4, [(3, 2, 1), (4, 1, 1)], [(0, 1, 1)])]
        """
        cdef vector[pair[uint32_t, pair[QData, QData]]] r = self.e.rows()
        cdef size_t i
        return [(r[i].first, _q_out(r[i].second.first), _q_out(r[i].second.second))
                for i in range(r.size())]


cdef extern from "_linear_algebra_engine.hpp" namespace "vae":
    cdef cppclass ProdKey:
        uint32_t op, w, u
        int64_t num, den
    ctypedef vector[pair[pair[uint32_t, uint32_t], pair[Num, Num]]] SumData
    ctypedef vector[pair[pair[pair[uint32_t, uint32_t], int64_t], pair[pair[Num, Num], QData]]] TermData
    cdef cppclass BSJob "vae::BilinearSums::Job":
        uint32_t a, s
        int64_t num, den
        QData x
    cdef cppclass BilinearSums:
        BilinearSums() except +_raise_error
        cbool has_terms(uint32_t, uint32_t)
        void set_terms(uint32_t, uint32_t, const TermData &) except +_raise_error
        void set_product(uint32_t, int64_t, int64_t, uint32_t, uint32_t, const QData &) except +_raise_error
        size_t memo_size()
        int act(const QData &, int64_t, int64_t, uint32_t, const QData &, SumData &, PollFn) except +_raise_error
        void act_many(const vector[QData] &, const vector[BSJob] &, int, PollFn, vector[int] &,
                      vector[SumData] &) except +_raise_error nogil
        vector[uint32_t] missing_terms
        vector[pair[uint32_t, uint32_t]] missing_terms_many
        vector[ProdKey] missing_products


cdef class BilinearSums_:
    r"""
    Memoized sums of bilinear maps over `\QQ` (FLINT ``fmpq``): the terms
    of a sector-twisted module (``module_twists.SectorTwistedModule``).
    For a key ``b`` and a sector ``s`` the caller registers the TERMS ``(j,
    c, d, op, w)`` (:meth:`set_terms`) and the products ``op(w')_(m) u`` of
    keys (:meth:`set_product`); :meth:`act` gives the sum over ``b`` in
    ``dV``, the terms of ``(b, s)``, ``w'`` in ``w`` and ``u`` in ``x`` of
    ``dV[b] c w[w'] x[u] op(w')_(n - d) u`` in sector ``j``.  Keys and
    operators are integer ids, coefficients ``(key, numerator,
    denominator)``, modes ``n = num / den``, ``d`` integers.

    EXAMPLES:

    One term ``(j, c, d, op, w) = (1, 2, 1, 0, 3 e_5 + e_6)`` of ``(b,
    s) = (7, 0)``; the products of ``e_5`` and ``e_6`` with ``e_9`` at
    the mode ``1/2 - 1``::

        sage: from vertex_algebras._linear_algebra_engine import BilinearSums_
        sage: E = BilinearSums_()
        sage: E.act([(7, 1, 1)], 1, 2, 0, [(9, 1, 1)])
        ('terms', [7])
        sage: E.set_terms(7, 0, [(1, 2, 1, 1, 0, [(5, 3, 1), (6, 1, 1)])])
        sage: E.act([(7, 1, 1)], 1, 2, 0, [(9, 1, 1)])
        ('products', [(0, -1, 2, 5, 9), (0, -1, 2, 6, 9)])
        sage: E.set_product(0, -1, 2, 5, 9, [(4, 1, 3)]); E.set_product(0, -1, 2, 6, 9, [(4, -1, 1), (8, 1, 1)])
        sage: E.act([(7, 1, 1)], 1, 2, 0, [(9, 1, 1)])       # 2 (3 (e_4/3) + (-e_4 + e_8)) = 2 e_8
        [(1, 8, 2, 1)]
        sage: E.act([(7, -1, 2)], 1, 2, 0, [(9, 3, 1)]), E.memo_size(), E.has_terms(7, 0), E.has_terms(7, 1)
        ([(1, 8, -3, 1)], 2, True, False)
        sage: E.act([(7, 1, 1)], 1, 2, 1, [(9, 1, 1)])      # no terms in sector 1
        ('terms', [7])
        sage: E.set_terms(7, 1, []); E.act([(7, 1, 1)], 1, 2, 1, [(9, 1, 1)])
        []

    TESTS:

    Random terms and products with assorted denominators (the common
    denominator of the sum is raised as needed) against the sum in
    Python::

        sage: set_random_seed(3)
        sage: def rq(): return QQ.random_element(30, 12)
        sage: def rvec(n, keys): return {k: rq() for k in sample(keys, n)}
        sage: E = BilinearSums_(); P = {}; T = {}
        sage: def data(v): return [(k, int(c.numerator()), int(c.denominator())) for k, c in v.items()]
        sage: for b in range(4):
        ....:     T[b] = [(randint(0, 2), rq(), randint(-1, 1), randint(0, 1), rvec(3, range(10))) for _ in range(3)]
        ....:     E.set_terms(b, 0, [(j, int(c.numerator()), int(c.denominator()), d, o, data(w))
        ....:                        for j, c, d, o, w in T[b]])
        sage: dV, x, n = rvec(3, range(4)), rvec(2, range(20, 25)), QQ(5/2)
        sage: while True:
        ....:     r = E.act(data(dV), 5, 2, 0, data(x))
        ....:     if not r or r[0] != 'products':
        ....:         break
        ....:     for o, mn, md, w, u in r[1]:
        ....:         P[o, QQ((mn, md)), w, u] = v = rvec(randint(0, 4), range(30, 40))
        ....:         E.set_product(o, mn, md, w, u, data(v))
        sage: ref = {}
        sage: for b, cb in dV.items():
        ....:     for j, c, d, o, w in T[b]:
        ....:         for wk, cw in w.items():
        ....:             for u, cu in x.items():
        ....:                 for k, v in P.get((o, n - d, wk, u), {}).items():
        ....:                     ref[j, k] = ref.get((j, k), 0) + cb * c * cw * cu * v
        sage: {(j, k): QQ((a, b)) for j, k, a, b in r} == {k: v for k, v in ref.items() if v}
        True
    """
    cdef BilinearSums *e

    def __cinit__(self):
        self.e = new BilinearSums()

    def __dealloc__(self):
        del self.e

    def has_terms(self, b, s):
        """
        Whether the terms of ``(b, s)`` are registered.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import BilinearSums_
            sage: BilinearSums_().has_terms(0, 0)
            False
        """
        return self.e.has_terms(b, s)

    def set_terms(self, b, s, terms):
        """
        Register the terms of ``(b, s)``: tuples ``(j, cnum, cden, d, op,
        w)``, ``w`` a list ``(key, numerator, denominator)``.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import BilinearSums_
            sage: E = BilinearSums_(); E.set_terms(0, 0, [(1, 1, 0, 0, 0, [])])
            Traceback (most recent call last):
            ...
            ValueError: zero denominator
        """
        cdef TermData td
        cdef pair[pair[pair[uint32_t, uint32_t], int64_t], pair[pair[Num, Num], QData]] t
        for j, cn, cd, d, op, w in terms:
            t.first.first.first = j
            t.first.first.second = op
            t.first.second = d
            _num_in(t.second.first.first, cn)
            _num_in(t.second.first.second, cd)
            t.second.second = _q_in(w)
            td.push_back(t)
        self.e.set_terms(b, s, td)

    def set_product(self, op, num, den, w, u, val):
        """
        Register the product ``op(w)_(num/den) u`` (``val``: a list ``(key,
        numerator, denominator)``).

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import BilinearSums_
            sage: E = BilinearSums_(); E.set_product(0, 1, 1, 2, 3, []); E.memo_size()
            1
        """
        self.e.set_product(op, num, den, w, u, _q_in(val))

    def memo_size(self):
        """
        The number of products registered.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import BilinearSums_
            sage: BilinearSums_().memo_size()
            0
        """
        return self.e.memo_size()

    def act(self, dV, num, den, s, x):
        """
        The sum (see the class): a list ``(j, key, numerator,
        denominator)``, or ``('terms', [b, ...])`` / ``('products', [(op,
        num, den, w, u), ...])`` when terms or products are missing.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import BilinearSums_
            sage: BilinearSums_().act([], 0, 1, 0, [])
            []
        """
        cdef SumData out
        cdef QData a = _q_in(dV), b = _q_in(x)
        cdef int r = self.e.act(a, num, den, s, b, out, <PollFn>_poll)
        cdef size_t i
        if r == 1:
            return ('terms', list(self.e.missing_terms))
        if r == 2:
            return ('products', [(self.e.missing_products[i].op, self.e.missing_products[i].num,
                                  self.e.missing_products[i].den, self.e.missing_products[i].w,
                                  self.e.missing_products[i].u)
                                 for i in range(self.e.missing_products.size())])
        return [(out[i].first.first, out[i].first.second, _num_out(out[i].second.first),
                 _num_out(out[i].second.second)) for i in range(out.size())]

    def act_many(self, dVs, jobs, int nthreads=1):
        """
        :meth:`act` for many jobs ``(a, num, den, s, x)`` (``dV = dVs[a]``)
        at once, in ``nthreads`` threads: ``(results, terms, products)``
        with ``results[k]`` the sum of job ``k`` (a list as :meth:`act`'s)
        or ``None`` if something it needs is missing, ``terms`` the
        missing ``(b, s)`` and ``products`` the missing products of all
        jobs, each once, in the order of the jobs.  The results do not
        depend on ``nthreads``.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import BilinearSums_
            sage: E = BilinearSums_()
            sage: dVs = [[(7, 1, 1)]]; jobs = [(0, 1, 2, 0, [(9, 1, 1)]), (0, 3, 2, 0, [(9, 2, 1)])]
            sage: E.act_many(dVs, jobs)
            ([None, None], [(7, 0)], [])
            sage: E.set_terms(7, 0, [(1, 2, 1, 1, 0, [(5, 3, 1), (6, 1, 1)])])
            sage: r, t, P = E.act_many(dVs, jobs); r, t, P
            ([None, None], [], [(0, -1, 2, 5, 9), (0, -1, 2, 6, 9), (0, 1, 2, 5, 9), (0, 1, 2, 6, 9)])
            sage: for (o, n, d, w, u), v in zip(P, [[(5, 1, 1)], [(4, 2, 1)], [(5, 1, 1)], []]):
            ....:     E.set_product(o, n, d, w, u, v)
            sage: E.act_many(dVs, jobs, 2) == ([E.act(dVs[0], 1, 2, 0, [(9, 1, 1)]),
            ....:                               E.act(dVs[0], 3, 2, 0, [(9, 2, 1)])], [], [])
            True
            sage: E.act_many(dVs, jobs)[0]
            [[(1, 5, 6, 1), (1, 4, 4, 1)], [(1, 5, 12, 1)]]

        TESTS:

        Random terms and products, with threads and without, against
        :meth:`act` job by job::

            sage: set_random_seed(3)
            sage: E = BilinearSums_()
            sage: def rq(n): return [(randint(0, 30), randint(-9, 9) or 1, randint(1, 5)) for _ in range(n)]
            sage: for b in range(12):
            ....:     E.set_terms(b, 0, [(randint(0, 2), randint(1, 4), randint(1, 3), randint(0, 2), 0, rq(3))
            ....:                        for _ in range(2)])
            sage: dVs = [[(b, randint(1, 5), randint(1, 3)) for b in sample(range(12), 4)] for _ in range(5)]
            sage: jobs = [(randint(0, 4), randint(-3, 3), 1, 0, rq(3)) for _ in range(40)]
            sage: _, _, P = E.act_many(dVs, jobs)
            sage: for (o, n, d, w, u) in P:
            ....:     E.set_product(o, n, d, w, u, rq(randint(0, 3)))
            sage: r1, r4 = E.act_many(dVs, jobs, 1), E.act_many(dVs, jobs, 4)
            sage: r1 == r4 and r1[0] == [E.act(dVs[a], n, d, s, x) for a, n, d, s, x in jobs]
            True
        """
        cdef vector[QData] dv
        cdef vector[BSJob] js
        cdef BSJob J
        cdef vector[int] status
        cdef vector[SumData] outs
        cdef size_t i, k
        for d in dVs:
            dv.push_back(_q_in(d))
        for a, num, den, s, x in jobs:
            J.a, J.num, J.den, J.s = a, num, den, s
            J.x = _q_in(x)
            js.push_back(J)
        if nthreads > 1:
            with nogil:
                self.e.act_many(dv, js, nthreads, <PollFn>_poll, status, outs)
        else:
            self.e.act_many(dv, js, 1, <PollFn>_poll, status, outs)
        res = []
        for k in range(status.size()):
            if status[k]:
                res.append(None)
            else:
                res.append([(outs[k][i].first.first, outs[k][i].first.second, _num_out(outs[k][i].second.first),
                             _num_out(outs[k][i].second.second)) for i in range(outs[k].size())])
        terms = [(self.e.missing_terms_many[i].first, self.e.missing_terms_many[i].second)
                 for i in range(self.e.missing_terms_many.size())]
        prods = [(self.e.missing_products[i].op, self.e.missing_products[i].num,
                  self.e.missing_products[i].den, self.e.missing_products[i].w,
                  self.e.missing_products[i].u) for i in range(self.e.missing_products.size())]
        return res, terms, prods


cdef extern from "_linear_algebra_engine.hpp" namespace "vae":
    ctypedef vector[pair[int64_t, vector[pair[int64_t, uint64_t]]]] NmodKernel
    NmodKernel nmod_kernel(int64_t, int64_t, uint64_t, const int64_t *, const int64_t *,
                           const uint64_t *, size_t, int) except +_raise_error nogil


def nmod_kernel_triplets(int64_t nrows, int64_t ncols, uint64_t p, rows, cols, vals,
                         int nthreads=1):
    """
    The right kernel modulo the prime ``p`` of the ``nrows x ncols`` matrix
    with entries the sums of the triplets ``(rows[t], cols[t], vals[t])``
    (buffers of signed / unsigned 64-bit integers, e.g. ``array('q')`` /
    ``array('Q')``, ``vals`` reduced mod ``p``): one vector per non-pivot
    column ``f``, ``(f, [(pivot column, value), ...])`` (value 1 at ``f``).
    The GIL is released during the elimination (FLINT, ``nthreads``).

    EXAMPLES:

    The kernel of the row `(1, 2, 3)` modulo 7::

        sage: from array import array
        sage: from vertex_algebras._linear_algebra_engine import nmod_kernel_triplets
        sage: nmod_kernel_triplets(1, 3, 7, array('q', [0, 0, 0]), array('q', [0, 1, 2]),
        ....:                      array('Q', [1, 2, 3]))
        [(1, [(0, 5)]), (2, [(0, 4)])]
        sage: nmod_kernel_triplets(1, 3, 7, array('q', [0]), array('q', [0, 1]),
        ....:                      array('Q', [1]))
        Traceback (most recent call last):
        ...
        ValueError: rows, cols and vals differ in length
    """
    cdef const int64_t[:] r = rows
    cdef const int64_t[:] c = cols
    cdef const uint64_t[:] v = vals
    if not (r.shape[0] == c.shape[0] == v.shape[0]):
        raise ValueError('rows, cols and vals differ in length')
    cdef size_t n = r.shape[0]
    cdef NmodKernel res
    cdef const int64_t *rp = &r[0] if n else NULL
    cdef const int64_t *cp = &c[0] if n else NULL
    cdef const uint64_t *vp = &v[0] if n else NULL
    with nogil:
        res = nmod_kernel(nrows, ncols, p, rp, cp, vp, n, nthreads)
    cdef list out = []
    cdef size_t i, j
    for i in range(res.size()):
        out.append((res[i].first, [(res[i].second[j].first, res[i].second[j].second)
                                   for j in range(res[i].second.size())]))
    return out


cdef FracData _frac_in(object vec) except *:
    cdef FracData d
    cdef pair[uint32_t, pair[CoefData, CoefData]] t
    for k, num, den in vec:
        t.first = k
        t.second.first = _coef_in(num)
        t.second.second = _coef_in(den)
        d.push_back(t)
    return d


cdef list _frac_out(const FracData &d):
    cdef list out = []
    cdef size_t i
    for i in range(d.size()):
        out.append((d[i].first, _coef_out(d[i].second.first), _coef_out(d[i].second.second)))
    return out


cdef PolyData _poly_in(object vec) except *:
    cdef PolyData d
    cdef pair[uint32_t, CoefData] t
    for k, terms in vec:
        t.first = k
        t.second = _coef_in(terms)
        d.push_back(t)
    return d


cdef list _poly_out(const PolyData &d):
    cdef list out = []
    cdef size_t i
    for i in range(d.size()):
        out.append((d[i].first, _coef_out(d[i].second)))
    return out


cdef class Echelon:
    r"""
    A sparse reduced echelon form over ``QQ(x_1, ..., x_nvars)``; with
    ``combos`` the rows are also kept as combinations of the inserted
    vectors (for :meth:`coordinates`).

    EXAMPLES:

    Over `\QQ(x)`; a coefficient is a pair (numerator, denominator) of
    polynomials in engine terms::

        sage: from vertex_algebras._linear_algebra_engine import Echelon
        sage: c = lambda n, d=1: [((0,), n, d)]     # constants in QQ[x]
        sage: x = [((1,), 1, 1)]
        sage: E = Echelon(1, True)
        sage: E.set_ranks([(0, 0), (1, 1), (2, 2)])
        sage: v1 = [(0, c(1), c(1)), (1, x, c(1))]                # e0 + x e1
        sage: v2 = [(0, c(2), c(1)), (1, x, c(1)), (2, c(1), c(1))]   # 2 e0 + x e1 + e2
        sage: v3 = [(0, c(3), c(1)), (1, [((1,), 2, 1)], c(1)), (2, c(1), c(1))]
        sage: E.insert_many([v1, v2, v3])
        [True, True, False]
        sage: E.pivots()
        [1, 2]
    """
    cdef FracEchelon *e

    def __cinit__(self, long nvars, bint combos):
        """
        An empty echelon form over ``QQ(x_1, ..., x_nvars)``.

        TESTS::

            sage: from vertex_algebras._linear_algebra_engine import Echelon
            sage: E = Echelon(2, False); E.pivots()
            []
        """

        self.e = new FracEchelon(nvars, combos)

    def __dealloc__(self):
        del self.e

    def set_ranks(self, ranks):
        """``ranks``: pairs ``(key id, rank)``; the pivot of a new row is its
        key of largest rank.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Echelon
            sage: c = lambda n, d=1: [((0,), n, d)]     # constants in QQ[x]
            sage: x = [((1,), 1, 1)]
            sage: E = Echelon(1, True)
            sage: E.set_ranks([(0, 0), (1, 1), (2, 2)])
            sage: v1 = [(0, c(1), c(1)), (1, x, c(1))]                    # e0 + x e1
            sage: v2 = [(0, c(2), c(1)), (1, x, c(1)), (2, c(1), c(1))]   # 2 e0 + x e1 + e2
            sage: v3 = [(0, c(3), c(1)), (1, [((1,), 2, 1)], c(1)), (2, c(1), c(1))]
            sage: E.insert_many([v1, v2, v3])
            [True, True, False]
            sage: F = Echelon(1, False); F.set_ranks([(0, 1), (1, 0)])
            sage: F.insert_many([v1]), F.pivots()
            ([True], [0])
        """
        for k, r in ranks:
            self.e.set_rank(k, r)

    def set_subst(self, polys):
        """The lifted input: ``u_j = 1/polys[j]`` (polynomials in the
        ``nvars`` variables).

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Echelon
            sage: E = Echelon(1, True)
            sage: E.set_subst([[((1,), 1, 1), ((0,), 1, 1)]])   # u = 1/(x + 1)
            sage: E.insert_many_lifted([[(0, [((0, 1), 1, 1)])],    # u e0
            ....:                       [(0, [((1, 0), 1, 1)])]])   # x e0
            [True, False]
            sage: E.pivots()
            [0]
        """
        cdef vector[CoefData] ps
        for p in polys:
            ps.push_back(_coef_in(p))
        self.e.set_subst(ps)

    def insert_many(self, vecs):
        """
        Insert the vectors ``vecs`` (lists of ``(key id, numerator,
        denominator)``); return for each whether it was independent.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Echelon
            sage: c = lambda n, d=1: [((0,), n, d)]     # constants in QQ[x]
            sage: x = [((1,), 1, 1)]
            sage: E = Echelon(1, True)
            sage: E.set_ranks([(0, 0), (1, 1), (2, 2)])
            sage: v1 = [(0, c(1), c(1)), (1, x, c(1))]                    # e0 + x e1
            sage: v2 = [(0, c(2), c(1)), (1, x, c(1)), (2, c(1), c(1))]   # 2 e0 + x e1 + e2
            sage: v3 = [(0, c(3), c(1)), (1, [((1,), 2, 1)], c(1)), (2, c(1), c(1))]
            sage: E.insert_many([v1, v2, v3])
            [True, True, False]
            sage: E.insert_many([[(0, c(1), c(1))]])
            [True]
        """
        cdef vector[FracData] vs
        for v in vecs:
            vs.push_back(_frac_in(v))
        return list(self.e.insert_frac(vs, <PollFn>_poll))

    def insert_many_lifted(self, vecs):
        """
        :meth:`insert_many` for lifted vectors (lists of ``(key id,
        polynomial in x..., u...)``, see :meth:`set_subst`).

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Echelon
            sage: E = Echelon(1, True)
            sage: E.set_subst([[((1,), 1, 1), ((0,), 1, 1)]])   # u = 1/(x + 1)
            sage: E.insert_many_lifted([[(0, [((0, 1), 1, 1)])],    # u e0
            ....:                       [(0, [((1, 0), 1, 1)])]])   # x e0
            [True, False]
            sage: E.insert_many_lifted([[(1, [((0, 0), 1, 1)])]])
            [True]
        """

        cdef vector[PolyData] vs
        for v in vecs:
            vs.push_back(_poly_in(v))
        return list(self.e.insert_lifted(vs, <PollFn>_poll))

    def contains(self, vec):
        """
        Whether ``vec`` lies in the span.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Echelon
            sage: c = lambda n, d=1: [((0,), n, d)]     # constants in QQ[x]
            sage: x = [((1,), 1, 1)]
            sage: E = Echelon(1, True)
            sage: E.set_ranks([(0, 0), (1, 1), (2, 2)])
            sage: v1 = [(0, c(1), c(1)), (1, x, c(1))]                    # e0 + x e1
            sage: v2 = [(0, c(2), c(1)), (1, x, c(1)), (2, c(1), c(1))]   # 2 e0 + x e1 + e2
            sage: v3 = [(0, c(3), c(1)), (1, [((1,), 2, 1)], c(1)), (2, c(1), c(1))]
            sage: E.insert_many([v1, v2, v3])
            [True, True, False]
            sage: E.contains(v3), E.contains([(0, c(1), c(1))])
            (True, False)
        """
        return self.e.contains_frac(_frac_in(vec), <PollFn>_poll)

    def contains_lifted(self, vec):
        """
        :meth:`contains` for a lifted vector.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Echelon
            sage: E = Echelon(1, True)
            sage: E.set_subst([[((1,), 1, 1), ((0,), 1, 1)]])   # u = 1/(x + 1)
            sage: E.insert_many_lifted([[(0, [((0, 1), 1, 1)])],    # u e0
            ....:                       [(0, [((1, 0), 1, 1)])]])   # x e0
            [True, False]
            sage: E.contains_lifted([(0, [((0, 0), 1, 1)])])
            True
            sage: E.contains_lifted([(1, [((0, 0), 1, 1)])])
            False
        """

        return self.e.contains_lifted(_poly_in(vec), <PollFn>_poll)

    def reduce(self, vec):
        """
        ``vec`` reduced by the rows (zero iff ``vec`` lies in the span).

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Echelon
            sage: c = lambda n, d=1: [((0,), n, d)]     # constants in QQ[x]
            sage: x = [((1,), 1, 1)]
            sage: E = Echelon(1, True)
            sage: E.set_ranks([(0, 0), (1, 1), (2, 2)])
            sage: v1 = [(0, c(1), c(1)), (1, x, c(1))]                    # e0 + x e1
            sage: v2 = [(0, c(2), c(1)), (1, x, c(1)), (2, c(1), c(1))]   # 2 e0 + x e1 + e2
            sage: v3 = [(0, c(3), c(1)), (1, [((1,), 2, 1)], c(1)), (2, c(1), c(1))]
            sage: E.insert_many([v1, v2, v3])
            [True, True, False]
            sage: E.reduce([(1, c(1), c(1))])        # e1 = -1/x e0 modulo the span
            [(0, [((0,), -1, 1)], [((1,), 1, 1)])]
            sage: E.reduce(v3)
            []
        """
        return _frac_out(self.e.reduce_frac(_frac_in(vec), <PollFn>_poll))

    def coordinates(self, vec):
        """
        ``vec`` as a combination of the inserted vectors (by their position
        among all inserts), or ``None`` if it is not in the span.

        EXAMPLES:

        `v_3 = v_1 + v_2`::

            sage: from vertex_algebras._linear_algebra_engine import Echelon
            sage: c = lambda n, d=1: [((0,), n, d)]     # constants in QQ[x]
            sage: x = [((1,), 1, 1)]
            sage: E = Echelon(1, True)
            sage: E.set_ranks([(0, 0), (1, 1), (2, 2)])
            sage: v1 = [(0, c(1), c(1)), (1, x, c(1))]                    # e0 + x e1
            sage: v2 = [(0, c(2), c(1)), (1, x, c(1)), (2, c(1), c(1))]   # 2 e0 + x e1 + e2
            sage: v3 = [(0, c(3), c(1)), (1, [((1,), 2, 1)], c(1)), (2, c(1), c(1))]
            sage: E.insert_many([v1, v2, v3])
            [True, True, False]
            sage: E.coordinates(v3)
            [(0, [((0,), 1, 1)], [((0,), 1, 1)]), (1, [((0,), 1, 1)], [((0,), 1, 1)])]
            sage: E.coordinates([(0, c(1), c(1))]) is None
            True
        """
        cdef cbool ok = False
        cdef FracData r = self.e.coordinates_frac(_frac_in(vec), ok, <PollFn>_poll)
        return _frac_out(r) if ok else None

    def coordinates_lifted(self, vec):
        r"""
        :meth:`coordinates` of a lifted vector.

        EXAMPLES:

        `(x + 1) e_0 = (x + 1)^2 \cdot u e_0`::

            sage: from vertex_algebras._linear_algebra_engine import Echelon
            sage: E = Echelon(1, True)
            sage: E.set_subst([[((1,), 1, 1), ((0,), 1, 1)]])   # u = 1/(x + 1)
            sage: E.insert_many_lifted([[(0, [((0, 1), 1, 1)])],    # u e0
            ....:                       [(0, [((1, 0), 1, 1)])]])   # x e0
            [True, False]
            sage: E.coordinates_lifted([(0, [((1, 0), 1, 1), ((0, 0), 1, 1)])])
            [(0, [((2,), 1, 1), ((1,), 2, 1), ((0,), 1, 1)], [((0,), 1, 1)])]
        """

        cdef cbool ok = False
        cdef FracData r = self.e.coordinates_lifted(_poly_in(vec), ok, <PollFn>_poll)
        return _frac_out(r) if ok else None

    def pivots(self):
        """
        The pivots (key ids) of the rows, in the order of their creation.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Echelon
            sage: c = lambda n, d=1: [((0,), n, d)]     # constants in QQ[x]
            sage: x = [((1,), 1, 1)]
            sage: E = Echelon(1, True)
            sage: E.set_ranks([(0, 0), (1, 1), (2, 2)])
            sage: v1 = [(0, c(1), c(1)), (1, x, c(1))]                    # e0 + x e1
            sage: v2 = [(0, c(2), c(1)), (1, x, c(1)), (2, c(1), c(1))]   # 2 e0 + x e1 + e2
            sage: v3 = [(0, c(3), c(1)), (1, [((1,), 2, 1)], c(1)), (2, c(1), c(1))]
            sage: E.insert_many([v1, v2, v3])
            [True, True, False]
            sage: E.pivots()
            [1, 2]
        """
        return list(self.e.pivots())

    def row(self, uint32_t p):
        """
        The reduced row of pivot ``p``.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Echelon
            sage: c = lambda n, d=1: [((0,), n, d)]     # constants in QQ[x]
            sage: x = [((1,), 1, 1)]
            sage: E = Echelon(1, True)
            sage: E.set_ranks([(0, 0), (1, 1), (2, 2)])
            sage: v1 = [(0, c(1), c(1)), (1, x, c(1))]                    # e0 + x e1
            sage: v2 = [(0, c(2), c(1)), (1, x, c(1)), (2, c(1), c(1))]   # 2 e0 + x e1 + e2
            sage: v3 = [(0, c(3), c(1)), (1, [((1,), 2, 1)], c(1)), (2, c(1), c(1))]
            sage: E.insert_many([v1, v2, v3])
            [True, True, False]
            sage: E.row(2)
            [(0, [((0,), 1, 1)], [((0,), 1, 1)]), (2, [((0,), 1, 1)], [((0,), 1, 1)])]
        """
        return _frac_out(self.e.row(p))

    def done(self):
        """The flags of the last batch, also of an interrupted one (its
        inserts are atomic: those listed are committed).

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Echelon
            sage: c = lambda n, d=1: [((0,), n, d)]     # constants in QQ[x]
            sage: x = [((1,), 1, 1)]
            sage: E = Echelon(1, True)
            sage: E.set_ranks([(0, 0), (1, 1), (2, 2)])
            sage: v1 = [(0, c(1), c(1)), (1, x, c(1))]                    # e0 + x e1
            sage: v2 = [(0, c(2), c(1)), (1, x, c(1)), (2, c(1), c(1))]   # 2 e0 + x e1 + e2
            sage: v3 = [(0, c(3), c(1)), (1, [((1,), 2, 1)], c(1)), (2, c(1), c(1))]
            sage: E.insert_many([v1, v2, v3])
            [True, True, False]
            sage: E.done()
            [True, True, False]
        """
        return list(self.e.done)


cdef class NFEchelon_:
    r"""
    A sparse reduced echelon form over the number field of the defining
    polynomial ``minpoly`` (engine terms of a polynomial in ``t``).

    EXAMPLES:

    Over `\QQ(\sqrt 5)`; the second vector is `t` times the first::

        sage: from vertex_algebras._linear_algebra_engine import NFEchelon_
        sage: E = NFEchelon_([((0,), -5, 1), ((2,), 1, 1)], True)   # t^2 = 5
        sage: E.set_ranks([(0, 0), (1, 1)])
        sage: t, one = [((1,), 1, 1)], [((0,), 1, 1)]
        sage: E.insert_many([[(0, one), (1, t)], [(0, t), (1, [((0,), 5, 1)])]])
        [True, False]
        sage: E.row(1)
        [(0, [((1,), 1, 5)]), (1, [((0,), 1, 1)])]
    """
    cdef NFEchelon *e

    def __cinit__(self, minpoly, bint combos):
        """
        An empty echelon form over the number field of ``minpoly``.

        TESTS::

            sage: from vertex_algebras._linear_algebra_engine import NFEchelon_
            sage: NFEchelon_([((0,), -2, 1), ((2,), 1, 1)], False).pivots()
            []
        """

        self.e = new NFEchelon(_coef_in(minpoly), combos)

    def __dealloc__(self):
        del self.e

    def set_ranks(self, ranks):
        """
        ``ranks``: pairs ``(key id, rank)``; the pivot of a new row is its
        key of largest rank.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import NFEchelon_
            sage: E = NFEchelon_([((0,), -5, 1), ((2,), 1, 1)], True)   # t^2 = 5
            sage: E.set_ranks([(0, 0), (1, 1)])
            sage: t, one = [((1,), 1, 1)], [((0,), 1, 1)]
            sage: E.insert_many([[(0, one), (1, t)], [(0, t), (1, [((0,), 5, 1)])]])
            [True, False]
            sage: E.pivots()
            [1]
        """
        for k, r in ranks:
            self.e.set_rank(k, r)

    def insert_many(self, vecs):
        """
        Insert the vectors ``vecs`` (lists of ``(key id, polynomial in
        t)``); return for each whether it was independent.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import NFEchelon_
            sage: E = NFEchelon_([((0,), -5, 1), ((2,), 1, 1)], True)   # t^2 = 5
            sage: E.set_ranks([(0, 0), (1, 1)])
            sage: t, one = [((1,), 1, 1)], [((0,), 1, 1)]
            sage: E.insert_many([[(0, one), (1, t)], [(0, t), (1, [((0,), 5, 1)])]])
            [True, False]
            sage: E.insert_many([[(0, one)]])
            [True]
        """
        cdef vector[PolyData] vs
        for v in vecs:
            vs.push_back(_poly_in(v))
        return list(self.e.insert_many(vs, <PollFn>_poll))

    def contains(self, vec):
        """
        Whether ``vec`` lies in the span.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import NFEchelon_
            sage: E = NFEchelon_([((0,), -5, 1), ((2,), 1, 1)], True)   # t^2 = 5
            sage: E.set_ranks([(0, 0), (1, 1)])
            sage: t, one = [((1,), 1, 1)], [((0,), 1, 1)]
            sage: E.insert_many([[(0, one), (1, t)], [(0, t), (1, [((0,), 5, 1)])]])
            [True, False]
            sage: E.contains([(0, [((0,), 2, 1)]), (1, [((1,), 2, 1)])])
            True
            sage: E.contains([(1, one)])
            False
        """
        return self.e.contains(_poly_in(vec), <PollFn>_poll)

    def reduce(self, vec):
        """
        ``vec`` reduced by the rows.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import NFEchelon_
            sage: E = NFEchelon_([((0,), -5, 1), ((2,), 1, 1)], True)   # t^2 = 5
            sage: E.set_ranks([(0, 0), (1, 1)])
            sage: t, one = [((1,), 1, 1)], [((0,), 1, 1)]
            sage: E.insert_many([[(0, one), (1, t)], [(0, t), (1, [((0,), 5, 1)])]])
            [True, False]
            sage: E.reduce([(1, one)])
            [(0, [((1,), -1, 5)])]
        """
        return _poly_out(self.e.reduce(_poly_in(vec), <PollFn>_poll))

    def coordinates(self, vec):
        """
        ``vec`` as a combination of the inserted vectors, or ``None``.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import NFEchelon_
            sage: E = NFEchelon_([((0,), -5, 1), ((2,), 1, 1)], True)   # t^2 = 5
            sage: E.set_ranks([(0, 0), (1, 1)])
            sage: t, one = [((1,), 1, 1)], [((0,), 1, 1)]
            sage: E.insert_many([[(0, one), (1, t)], [(0, t), (1, [((0,), 5, 1)])]])
            [True, False]
            sage: E.coordinates([(0, [((0,), 2, 1)]), (1, [((1,), 2, 1)])])
            [(0, [((0,), 2, 1)])]
            sage: E.coordinates([(1, one)]) is None
            True
        """
        cdef cbool ok = False
        cdef PolyData r = self.e.coordinates(_poly_in(vec), ok, <PollFn>_poll)
        return _poly_out(r) if ok else None

    def pivots(self):
        """
        The pivots (key ids) of the rows.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import NFEchelon_
            sage: E = NFEchelon_([((0,), -5, 1), ((2,), 1, 1)], True)   # t^2 = 5
            sage: E.set_ranks([(0, 0), (1, 1)])
            sage: t, one = [((1,), 1, 1)], [((0,), 1, 1)]
            sage: E.insert_many([[(0, one), (1, t)], [(0, t), (1, [((0,), 5, 1)])]])
            [True, False]
            sage: E.pivots()
            [1]
        """
        return list(self.e.pivots())

    def row(self, uint32_t p):
        """
        The reduced row of pivot ``p``.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import NFEchelon_
            sage: E = NFEchelon_([((0,), -5, 1), ((2,), 1, 1)], True)   # t^2 = 5
            sage: E.set_ranks([(0, 0), (1, 1)])
            sage: t, one = [((1,), 1, 1)], [((0,), 1, 1)]
            sage: E.insert_many([[(0, one), (1, t)], [(0, t), (1, [((0,), 5, 1)])]])
            [True, False]
            sage: E.row(1)
            [(0, [((1,), 1, 5)]), (1, [((0,), 1, 1)])]
        """
        return _poly_out(self.e.row(p))

    def done(self):
        """
        The flags of the last batch, also of an interrupted one.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import NFEchelon_
            sage: E = NFEchelon_([((0,), -5, 1), ((2,), 1, 1)], True)   # t^2 = 5
            sage: E.set_ranks([(0, 0), (1, 1)])
            sage: t, one = [((1,), 1, 1)], [((0,), 1, 1)]
            sage: E.insert_many([[(0, one), (1, t)], [(0, t), (1, [((0,), 5, 1)])]])
            [True, False]
            sage: E.done()
            [True, False]
        """
        return list(self.e.done)


cdef extern from "_linear_algebra_engine.hpp" namespace "vae":
    ctypedef vector[pair[uint32_t, uint64_t]] SparseMod
    ctypedef int (*ActCB)(void *, int, uint32_t, int64_t, uint32_t, SparseMod &) noexcept
    ctypedef int (*BracketCB)(void *, uint32_t, uint32_t, vector[SparseMod] &) noexcept
    cdef cppclass E1Job "vae::Ext1Parts::Job":
        int kind
        uint32_t m
        int64_t i, j, p, q
    cdef cppclass Ext1Parts:
        Ext1Parts(uint64_t, size_t, int64_t, int64_t, int64_t, cbool, const vector[int64_t] &) except +_raise_error
        void set_ukey(uint32_t, uint32_t, int64_t, int64_t, int64_t, uint32_t, uint32_t) except +_raise_error
        void set_weights(const vector[int64_t] &, const vector[int64_t] &) except +_raise_error
        void set_nblock(int64_t, const vector[uint32_t] &) except +_raise_error
        void set_gen_keys(const vector[uint32_t] &) except +_raise_error
        void set_rows(const uint64_t *, size_t) except +_raise_error
        void set_var(int64_t, int64_t, uint32_t, uint32_t, uint32_t) except +_raise_error
        void set_ope(uint32_t, uint32_t, const vector[SparseMod] &) except +_raise_error
        void set_relations(const vector[SparseMod] &) except +_raise_error
        void set_callbacks(void *, ActCB, BracketCB)
        size_t memo_size()
        vector[uint64_t] memo_stats()
        void equations(const vector[E1Job] &, PollFn, vector[int] &, vector[vector[uint32_t]] &,
                       vector[vector[uint64_t]] &) except +_raise_error


cdef SparseMod _sparse_mod_in(object x) except *:
    cdef SparseMod v
    cdef pair[uint32_t, uint64_t] t
    for a, c in x:
        t.first = a
        t.second = c
        v.push_back(t)
    return v


cdef int _e1_act(void *ctx, int side, uint32_t key, int64_t mode, uint32_t k, SparseMod &out) noexcept with gil:
    cdef Ext1Parts_ E = <Ext1Parts_>ctx
    cdef SparseMod v
    try:
        res = E._owner._engine_act(side, key, mode, k)
        if res is None:
            return 1
        v = _sparse_mod_in(res)
        out.swap(v)
        return 0
    except BaseException as err:
        E._error = err
        return -1


cdef int _e1_bracket(void *ctx, uint32_t B, uint32_t A, vector[SparseMod] &out) noexcept with gil:
    cdef Ext1Parts_ E = <Ext1Parts_>ctx
    try:
        out.clear()
        for x in E._owner._engine_bracket(B, A):
            out.push_back(_sparse_mod_in(x))
        return 0
    except BaseException as err:
        E._error = err
        return -1


cdef class Ext1Parts_:
    r"""
    The equations of ``module_ext_by_definition._Ext1Equations`` after its
    reduction modulo a word-size prime ``p``: the same recursion, in C++
    on FLINT ``nmod`` vectors over the ``r`` parameters.  Keys of the
    universal algebra ``U``, of ``M`` and of ``N`` are ids; weights are
    integers (the true weights times ``L``).  The data: the keys of ``U``
    (:meth:`set_ukey`), the weights of ``M`` and ``N`` and the bases of
    the weight spaces of ``N`` (:meth:`set_weights`, :meth:`set_nblock`),
    the keys of the generators, the parameter rows of the unknowns
    ``f_i(p) m`` at ``k`` (:meth:`set_rows`, :meth:`set_var`), the OPEs of
    the generators and the relations; the actions on ``M`` and ``N`` and
    the brackets of ``U`` through the methods ``_engine_act(side, key,
    mode, k)`` (``None`` beyond the cap, else a list ``(key, c)`` with the
    exact support and ``c`` mod ``p``) and ``_engine_bracket(B, A)`` of
    ``owner``.

    EXAMPLES:

    One generator of weight 1 acting by zero, ``M`` and ``N`` one key of
    weight 0, one unknown ``f_0(0)`` with parameter row ``(1, 2)``; the
    relation ``G_0`` at the modes 0 (a row), 1 (zero) and -1 (beyond the
    cap 0)::

        sage: from vertex_algebras._linear_algebra_engine import Ext1Parts_
        sage: class Owner:
        ....:     def _engine_act(self, side, key, mode, k):
        ....:         return []
        ....:     def _engine_bracket(self, B, A):
        ....:         return []
        sage: E = Ext1Parts_(Owner(), 7, 2, 1, 0, 0, True, [1])
        sage: E.set_ukey(0, 1, 0, 0, 1, 0, 0)
        sage: E.set_weights([0], [0]); E.set_nblock(0, [0]); E.set_gen_keys([0])
        sage: import numpy as np
        sage: E.set_rows(np.array([[1, 2]], dtype=np.uint64)); E.set_var(0, 0, 0, 0, 0)
        sage: E.set_relations([[(0, 3)]])
        sage: st, out = E.equations([(1, 0, 0, 0, 0, 0), (1, 0, 0, 1, 0, 0), (1, 0, 0, -1, 0, 0)])
        sage: st, out[0]
        ([2, 1, 0], ([0], array([[3, 6]], dtype=uint64)))

    The commutator of ``G_0`` with itself at the modes 0, 0 (it acts by
    zero, so the equation is zero)::

        sage: E.equations([(0, 0, 0, 0, 0, 0)])[0]
        [1]

    An exception in a callback reaches the caller::

        sage: class Bad(Owner):
        ....:     def _engine_act(self, side, key, mode, k):
        ....:         raise ValueError('no action')
        sage: E = Ext1Parts_(Bad(), 7, 2, 1, 0, 0, True, [1])
        sage: E.set_ukey(0, 1, 0, 0, 1, 0, 0)
        sage: E.set_weights([0], [0]); E.set_nblock(0, [0]); E.set_gen_keys([0])
        sage: E.set_rows(np.array([[1, 2]], dtype=np.uint64)); E.set_var(0, 0, 0, 0, 0)
        sage: E.equations([(0, 0, 0, 0, 0, 0)])
        Traceback (most recent call last):
        ...
        ValueError: no action
    """
    cdef Ext1Parts *e
    cdef public object _owner
    cdef public object _error
    cdef size_t r

    def __cinit__(self, owner, uint64_t p, size_t r, int64_t L, int64_t wmin, int64_t cap, rewrite, h):
        cdef vector[int64_t] hv = h
        self.e = new Ext1Parts(p, r, L, wmin, cap, bool(rewrite), hv)
        self.r = r
        self._owner = owner
        self._error = None
        self.e.set_callbacks(<void *>self, <ActCB>_e1_act, <BracketCB>_e1_bracket)

    def __dealloc__(self):
        del self.e

    def set_ukey(self, uint32_t key, uint32_t length, int64_t i, int64_t a, int64_t hk,
                 uint32_t suffix, uint32_t single):
        """
        The key ``key`` of ``U``: ``length`` factors, the first ``(i, a)``,
        weight ``hk`` (scaled), the ids of ``key[1:]`` and of ``key[:1]``.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Ext1Parts_
            sage: E = Ext1Parts_(None, 7, 1, 1, 0, 0, True, [1]); E.set_ukey(3, 0, 0, 0, 0, 0, 0)
        """
        self.e.set_ukey(key, length, i, a, hk, suffix, single)

    def set_weights(self, wM, wN):
        """
        The (scaled) weights of the keys of ``M`` and of ``N``, by id.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Ext1Parts_
            sage: E = Ext1Parts_(None, 7, 1, 1, 0, 0, True, [1]); E.set_weights([0, 1], [0])
        """
        cdef vector[int64_t] a = wM, b = wN
        self.e.set_weights(a, b)

    def set_nblock(self, int64_t w, keys):
        """
        The basis of the weight ``w`` of ``N`` (ids, in the order of the
        rows of the blocks).

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Ext1Parts_
            sage: E = Ext1Parts_(None, 7, 1, 1, 0, 0, True, [1]); E.set_weights([], [0, 0])
            sage: E.set_nblock(0, [1, 0])
        """
        cdef vector[uint32_t] k = keys
        self.e.set_nblock(w, k)

    def set_gen_keys(self, keys):
        """
        The ids of the keys ``((i, 0),)`` of the generators.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Ext1Parts_
            sage: Ext1Parts_(None, 7, 1, 1, 0, 0, True, [1]).set_gen_keys([0])
        """
        cdef vector[uint32_t] k = keys
        self.e.set_gen_keys(k)

    def set_rows(self, rows):
        """
        The parameter rows (a C-contiguous ``uint64`` array with ``r``
        columns).

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Ext1Parts_
            sage: import numpy as np
            sage: Ext1Parts_(None, 7, 2, 1, 0, 0, True, [1]).set_rows(np.zeros((3, 2), dtype=np.uint64))
        """
        cdef const uint64_t[:, ::1] mv = rows
        if mv.shape[0] and <size_t>mv.shape[1] != self.r:
            raise ValueError('the rows must have r columns')
        self.e.set_rows(&mv[0, 0] if mv.shape[0] else NULL, mv.shape[0])

    def set_var(self, int64_t i, int64_t p, uint32_t m, uint32_t k, uint32_t row):
        """
        The unknown ``f_i(p) m`` at ``k``: the parameter row ``row``.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Ext1Parts_
            sage: import numpy as np
            sage: E = Ext1Parts_(None, 7, 2, 1, 0, 0, True, [1]); E.set_rows(np.zeros((1, 2), dtype=np.uint64))
            sage: E.set_var(0, 0, 0, 0, 0)
        """
        self.e.set_var(i, p, m, k, row)

    def set_ope(self, uint32_t i, uint32_t j, ope):
        """
        The OPE of the generators ``i`` and ``j``: for each ``k >= 0`` a
        list ``(key of U, c)`` (the exact support, ``c`` mod ``p``).

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Ext1Parts_
            sage: Ext1Parts_(None, 7, 1, 1, 0, 0, True, [1]).set_ope(0, 0, [[], [(0, 2)]])
        """
        cdef vector[SparseMod] v
        for x in ope:
            v.push_back(_sparse_mod_in(x))
        self.e.set_ope(i, j, v)

    def set_relations(self, rels):
        """
        The relations, as lists ``(key of U, c)``.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Ext1Parts_
            sage: Ext1Parts_(None, 7, 1, 1, 0, 0, True, [1]).set_relations([[(0, 1)]])
        """
        cdef vector[SparseMod] v
        for x in rels:
            v.push_back(_sparse_mod_in(x))
        self.e.set_relations(v)

    def memo_size(self):
        """
        The number of memoized ``f``-parts.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Ext1Parts_
            sage: Ext1Parts_(None, 7, 1, 1, 0, 0, True, [1]).memo_size()
            0
        """
        return self.e.memo_size()

    def memo_stats(self):
        """
        A dictionary of the sizes of the memos: ``f``-parts (``parts``),
        their blocks, rows, zero rows and entries; actions and their terms;
        matrices of ``N``; brackets.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Ext1Parts_
            sage: Ext1Parts_(None, 7, 1, 1, 0, 0, True, [1]).memo_stats()['parts']
            0
        """
        v = self.e.memo_stats()
        return dict(zip(['parts', 'blocks', 'rows', 'zero_rows', 'entries', 'actions',
                         'action_terms', 'matrices', 'brackets'], v))

    def equations(self, jobs):
        """
        The equations ``jobs``: ``(0, m, i, j, p, q)`` (the commutator of
        the generators ``i``, ``j`` at the modes ``p``, ``q`` on ``m``) or
        ``(1, m, ri, n, 0, 0)`` (the relation ``ri`` at the mode ``n``).
        Returns ``(status, rows)``: status 0 (dropped: a term beyond the
        cap), 1 (zero) or 2, and for status 2 ``(keys of N, array)``, the
        nonzero rows of the equation (else ``None``).  See the class for
        examples.

        EXAMPLES::

            sage: from vertex_algebras._linear_algebra_engine import Ext1Parts_
            sage: Ext1Parts_(None, 7, 1, 1, 0, 0, True, [1]).equations([])
            ([], [])
        """
        import numpy as np
        cdef vector[E1Job] js
        cdef E1Job J
        cdef vector[int] status
        cdef vector[vector[uint32_t]] keys
        cdef vector[vector[uint64_t]] out
        cdef uint64_t[:, ::1] mv
        cdef size_t n, nk
        for kind, m, i, j, p, q in jobs:
            J.kind, J.m, J.i, J.j, J.p, J.q = kind, m, i, j, p, q
            js.push_back(J)
        self._error = None
        try:
            self.e.equations(js, <PollFn>_poll, status, keys, out)
        except BaseException:
            err, self._error = self._error, None
            if err is not None:
                raise err
            raise
        res = []
        for n in range(status.size()):
            if status[n] != 2:
                res.append(None)
                continue
            nk = keys[n].size()
            arr = np.empty((nk, self.r), dtype=np.uint64)
            if nk and self.r:
                mv = arr
                memcpy(&mv[0, 0], out[n].data(), nk * self.r * sizeof(uint64_t))
            res.append((list(keys[n]), arr))
        return list(status), res
