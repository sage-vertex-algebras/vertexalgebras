# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) Cardiff University 2026
r"""
Intertwining operators among modules of a vertex algebra.

An intertwining operator ``Y`` of type ``(M3; M1 M2)`` over a vertex
algebra ``V`` is a linear map ``M1 ⊗ M2 -> M3{z}``, ``Y(w, z) u = Σ_n w_(n)
u z^{-n-1}``, satisfying the Jacobi identity with the action of ``V`` and
the translation property (Frenkel–Huang–Lepowsky [FHL1993]_, Definition
5.4.1; logarithmic intertwining operators [HLZ2014]_ are not covered here).
For a pair ``(w, u)`` of homogeneous vectors the modes ``n`` lie in one
coset ``r + ZZ`` with ``r`` in ``[0, 1)``
(:meth:`IntertwiningOperator.offset`); the operators here have the same
coset for all pairs.

The base class :class:`IntertwiningOperator` holds the API and the checks
(``TestSuite``): Borcherds' commutator formula, the iterate formula and the
translation property.  Implementations provide the raw products:

- :class:`ModuleActionIntertwiningOperator`: the action of ``V`` on a
  module ``M``, of type ``(M; V, M)``.
- :class:`TransposedIntertwiningOperator`: the skew-symmetric transpose
  ``Y^t(u, z) w = (-1)^{|u||w|} e^{z L_{-1}} Y(w, -z) u`` of type ``(M3;
  M2 M1)`` (integral exponents; ``L_{-1} = T_(0)`` for the conformal vector
  ``T`` of ``V``).
- :class:`~vertex_algebras.lattice_vertex_algebra_module.LatticeIntertwiningOperator`:
  the intertwining operators among the
  simple modules ``V_{λ+L}`` of a lattice vertex algebra.

EXAMPLES:

The action of a lattice vertex algebra on its module ``V_{1/2+L}``, and its
transpose, which gives ``Y(e^{1/2}, z) e^{q}`` for ``e^q`` in ``V``::

    sage: import vertex_algebras as va
    sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
    sage: J = va.Lattice(QQ, matrix([[2]])).J(0)
    sage: V = va.Lattice(QQ, matrix([[2]]), conformal_vector=J.no(J)/4)
    sage: M = V.simple_module([1/2])
    sage: Y = ModuleActionIntertwiningOperator(M); Y.modules() == (V.adjoint_module(), M, M)
    True
    sage: Yt = Y.transpose()
    sage: Yt.nproduct(M.monomial(((), (1/2,))), V.e([-1]), -1)
    -1/2*:J0 e^(-1/2):
    sage: TestSuite(Y).run(); TestSuite(Yt).run()

AUTHORS:

- Christopher Raymond, Simon Wood (2026): initial version
"""

from sage.arith.misc import binomial
from sage.functions.other import factorial
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ
from sage.structure.sage_object import SageObject
from sage.structure.unique_representation import UniqueRepresentation


def _add_into(out, d, c):
    r"""
    ``out += c * d`` for raw dicts.

    TESTS::

        sage: from vertex_algebras.intertwining_operator import _add_into
        sage: out = {'a': 1}; _add_into(out, {'a': -1, 'b': 2}, 3); out
        {'a': -2, 'b': 6}
    """
    for k, x in d.items():
        y = out.get(k)
        out[k] = c * x if y is None else y + c * x


def _clean(d):
    r"""
    The raw dict ``d`` without zero coefficients.

    TESTS::

        sage: from vertex_algebras.intertwining_operator import _clean
        sage: _clean({'a': 0, 'b': 1})
        {'b': 1}
    """
    return {k: c for k, c in d.items() if c}


class IntertwiningOperator(UniqueRepresentation, SageObject):
    r"""
    An intertwining operator of type ``(M3; M1 M2)`` over a vertex algebra
    ``V``; see the module documentation.

    Subclasses implement the raw hooks:

    - ``_product_key(w, n, u)`` -- ``w_(n) u`` for basis keys ``w`` of
      ``M1`` and ``u`` of ``M2``, a raw dict over the keys of ``M3``
      (``n`` in ``offset() + ZZ``)
    - ``_nmax_key(w, u)`` -- an upper bound of the ``n`` with ``w_(n) u !=
      0`` (in ``offset() + ZZ``)
    - ``_offset()`` -- ``r`` in ``[0, 1)`` with all modes in ``r + ZZ``
      (default 0)

    INPUT:

    - ``M1``, ``M2``, ``M3`` -- modules over the same vertex algebra
      (``M1`` may be the adjoint module of ``V``)

    EXAMPLES::

        sage: import vertex_algebras as va
        sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
        sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
        sage: Y = ModuleActionIntertwiningOperator(M); L = V.gen('L')
        sage: v = M.highest_weight_vector(); a = V.adjoint_module()(L)
        sage: Y.nproduct(a, v, 1), Y.ope(a, v)
        (1/16*v, [L_{-1} v, 1/16*v])
        sage: Y.modules() == (V.adjoint_module(), M, M), Y.vertex_algebra() is V
        (True, True)
    """

    def __init__(self, M1, M2, M3):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import IntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); W = va.Virasoro(QQ, 1, conformal_vector='L')
            sage: IntertwiningOperator(V.adjoint_module(), V.adjoint_module(), W.adjoint_module())
            Traceback (most recent call last):
            ...
            ValueError: the modules of an intertwining operator must be modules over one vertex algebra
        """
        V = M3.vertex_algebra()
        if any(not getattr(M, '_is_vertex_algebra_module', False) or M.vertex_algebra() is not V
               for M in (M1, M2, M3)):
            raise ValueError('the modules of an intertwining operator must be modules over one vertex algebra')
        self._V = V
        self._M1, self._M2, self._M3 = M1, M2, M3
        self._prod_cache = {}

    def _repr_(self):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L')
            sage: ModuleActionIntertwiningOperator(V.verma_module(0))
            Intertwining operator of type (Verma module ...; Adjoint module of ..., Verma module ...)
        """
        return 'Intertwining operator of type ({}; {}, {})'.format(self._M3, self._M1, self._M2)

    def vertex_algebra(self):
        r"""
        The vertex algebra ``V`` whose modules this operator intertwines.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L')
            sage: ModuleActionIntertwiningOperator(V.verma_module(0)).vertex_algebra() is V
            True
        """
        return self._V

    def modules(self):
        r"""
        The type ``(M1, M2, M3)``: ``Y(w, z) u`` lies in ``M3{z}`` for ``w``
        in ``M1`` and ``u`` in ``M2``.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(0)
            sage: ModuleActionIntertwiningOperator(M).modules() == (V.adjoint_module(), M, M)
            True
        """
        return (self._M1, self._M2, self._M3)

    def _offset(self):
        r"""
        ``r`` in ``[0, 1)`` with every mode in ``r + ZZ`` (default 0).

        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L')
            sage: ModuleActionIntertwiningOperator(V.verma_module(0))._offset()
            0
        """
        return ZZ.zero()

    def offset(self):
        r"""
        The coset ``r + ZZ`` (``0 <= r < 1``) of the modes ``n`` of
        ``Y(w, z) u = Σ_n w_(n) u z^{-n-1}``: ``r = 0`` iff the operator has
        integral powers of ``z``.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[6]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[6]]), conformal_vector=J.no(J)/12)
            sage: M = V.simple_module([1/6])
            sage: V.intertwining_operator(M, M).offset(), V.intertwining_operator(M, V.simple_module([1/2])).offset()
            (5/6, 1/2)
        """
        return self._offset()

    def _check_mode(self, n):
        r"""
        ``n`` as a rational in ``offset() + ZZ`` (``ValueError`` otherwise).

        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L')
            sage: ModuleActionIntertwiningOperator(V.verma_module(0))._check_mode(1/2)
            Traceback (most recent call last):
            ...
            ValueError: the mode 1/2 is not in 0 + ZZ
        """
        n = QQ(n)
        if n - self._offset() not in ZZ:
            raise ValueError('the mode {} is not in {} + ZZ'.format(n, self._offset()))
        return ZZ(n) if n in ZZ else n

    def _product_mono(self, w, n, u):
        r"""
        ``w_(n) u`` for basis keys, cached (raw dicts, the cache contract).

        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(0)
            sage: Y = ModuleActionIntertwiningOperator(M); Y._product_mono(((0, 0),), 1, ((), 0))
            {}
            sage: all(isinstance(d, dict) for d in Y._prod_cache.values())
            True
        """
        key = (w, n, u)
        r = self._prod_cache.get(key)
        if r is None:
            if n > self._nmax_key(w, u):
                r = {}
            else:
                r = _clean(self._product_key(w, n, u))
            self._prod_cache[key] = r
        return r

    def _product_keys_many(self, tasks):
        r"""
        The products ``w_(n) u`` of basis keys for the ``tasks`` ``(w, n,
        u)``: a list of raw dicts without zero coefficients, not cached
        (for callers that keep their own memo).  Subclasses may compute
        them together (e.g. in one call of a C++ engine).

        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(0)
            sage: Y = ModuleActionIntertwiningOperator(M)
            sage: tasks = [(((0, 0),), 0, ((), 0)), (((0, 0),), 5, ((), 0))]
            sage: Y._product_keys_many(tasks)
            [{(((0, -1),), 0): 1}, {}]
            sage: _ == [Y._product_mono(w, n, u) for w, n, u in tasks]
            True
        """
        out = []
        for w, n, u in tasks:
            if n > self._nmax_key(w, u):
                out.append({})
            else:
                out.append(_clean(self._product_key(w, n, u)))
        return out

    def _product_raw(self, dw, n, du):
        r"""
        ``w_(n) u`` for raw dicts ``dw`` (over ``M1``) and ``du`` (over
        ``M2``), a raw dict over ``M3``.

        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(0)
            sage: ModuleActionIntertwiningOperator(M)._product_raw({((0, 0),): 2}, 0, {((), 0): 1})
            {(((0, -1),), 0): 2}
        """
        out = {}
        for w, cw in dw.items():
            for u, cu in du.items():
                _add_into(out, self._product_mono(w, n, u), cw * cu)
        return _clean(out)

    def nproduct(self, w, u, n):
        r"""
        The mode ``w_(n) u``: the coefficient of ``z^{-n-1}`` in ``Y(w, z)
        u``, an element of ``M3``.

        INPUT:

        - ``w`` -- a vector of ``M1``
        - ``u`` -- a vector of ``M2``
        - ``n`` -- a rational number in ``offset() + ZZ``

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[2]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[2]]), conformal_vector=J.no(J)/4)
            sage: M = V.simple_module([1/2]); Y = V.intertwining_operator(M, M)
            sage: w = M.monomial(((), (1/2,))); u = M.monomial(((), (-1/2,)))
            sage: Y.offset(), Y.nproduct(w, u, -1/2), Y.nproduct(w, w, -3/2)
            (1/2, -|0>, e^(1))
        """
        M1, M2, M3 = self._M1, self._M2, self._M3
        w, u = M1(w), M2(u)
        n = self._check_mode(n)
        return M3._from_dict(self._product_raw(dict(w.monomial_coefficients()), n,
                                               dict(u.monomial_coefficients())))

    def _nmax(self, w, u):
        r"""
        An upper bound of the modes ``n`` with ``w_(n) u != 0`` for vectors
        (``None`` if one of them is zero).

        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(0)
            sage: Y = ModuleActionIntertwiningOperator(M); Y._nmax(V.adjoint_module()(V.gen(0)), M.highest_weight_vector())
            1
        """
        bounds = [self._nmax_key(a, b) for a in w.support() for b in u.support()]
        return max(bounds) if bounds else None

    def ope(self, w, u):
        r"""
        The singular part of ``Y(w, z) u``: the list of ``w_(r+k) u`` for
        ``k = 0, 1, ...`` up to the last nonzero one (``r =``
        :meth:`offset`).

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[2]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[2]]), conformal_vector=J.no(J)/4)
            sage: M = V.simple_module([1/2]); Y = V.intertwining_operator(M, M)
            sage: Y.ope(M.monomial(((), (1/2,))), M.monomial(((), (-1/2,))))
            []
            sage: Y.ope(M.monomial(((), (1/2,))), M.monomial(((), (-3/2,))))
            [e^(-1)]
        """
        w, u = self._M1(w), self._M2(u)
        r = self._offset()
        nmax = self._nmax(w, u)
        if nmax is None:
            return []
        out = [self.nproduct(w, u, r + k) for k in range(ZZ(nmax - r) + 1)]
        while out and out[-1].is_zero():
            out.pop()
        return out

    def transpose(self):
        r"""
        The transpose ``Y^t(u, z) w = (-1)^{|u||w|} e^{z L_{-1}} Y(w, -z) u``
        of type ``(M3; M2 M1)`` (needs integral powers of ``z`` and a
        conformal vector of ``V``).

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[2]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[2]]), conformal_vector=J.no(J)/4)
            sage: M = V.simple_module([1/2]); Y = V.intertwining_operator(V.simple_module([0]), M)
            sage: Y.transpose().modules() == (M, V.simple_module([0]), M)
            True
        """
        return TransposedIntertwiningOperator(self)

    def clear_caches(self):
        r"""
        Forget the computed products.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(0)
            sage: Y = ModuleActionIntertwiningOperator(M); Y.ope(V.adjoint_module()(V.gen(0)), M.highest_weight_vector())
            [L_{-1} v]
            sage: Y.clear_caches(); Y._prod_cache
            {}
        """
        self._prod_cache.clear()

    # -------------------------------------------------------------- #
    #  Checks                                                          #
    # -------------------------------------------------------------- #

    def _test_elements(self, tester):
        r"""
        ``(a's, w's, u's)``: some homogeneous elements of ``V``, ``M1`` and
        ``M2`` for the checks.

        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L')
            sage: Y = ModuleActionIntertwiningOperator(V.verma_module(0))
            sage: [len(x) for x in Y._test_elements(Y._tester())]
            [2, 3, 2]
        """
        from .vertex_algebra_categories import _some_vertex_algebra_elements
        As = []
        for a in list(_some_vertex_algebra_elements(self._V))[:2] + list(self._V.gens())[:6]:
            if not a.is_zero() and a not in As:
                As.append(a)
        ws = [x for x in self._M1.some_elements() if not x.is_zero()][:3]
        us = [x for x in self._M2.some_elements() if not x.is_zero()][:3]
        return As, ws, us

    def _test_commutator(self, **options):
        r"""
        Borcherds' commutator formula ``a_(p) w_(q) u - (-1)^{|a||w|} w_(q)
        a_(p) u = Σ_j C(p, j) (a_(j) w)_(p+q-j) u`` for ``0 <= p <= 2`` and
        ``q`` in ``offset() + {-2, ..., 2}``.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L')
            sage: ModuleActionIntertwiningOperator(V.verma_module(1/16))._test_commutator()
        """
        tester = self._tester(**options)
        As, ws, us = self._test_elements(tester)
        r = self._offset()
        for a in As:
            for w in ws:
                s = (-1) ** (a.parity() * w.parity())
                aw = a.ope(w)
                for u in us:
                    for p in range(3):
                        for q in range(-2, 3):
                            q = r + q
                            lhs = a.nproduct(self.nproduct(w, u, q), p) - s * self.nproduct(w, a.nproduct(u, p), q)
                            rhs = self._M3.zero()
                            for j in range(min(p + 1, len(aw))):
                                rhs += binomial(p, j) * self.nproduct(aw[j], u, p + q - j)
                            tester.assertEqual(lhs, rhs)

    def _test_iterate(self, **options):
        r"""
        The iterate formula ``(a_(p) w)_(q) u = Σ_j (-1)^j C(p, j) (a_(p-j)
        w_(q+j) u - (-1)^{p + |a||w|} w_(p+q-j) a_(j) u)`` for ``0 <= p <= 2``,
        and the normally ordered product ``(a_(-1) w)_(q) u = Σ_j a_(-1-j)
        w_(q+j) u + (-1)^{|a||w|} Σ_j w_(q-1-j) a_(j) u``, ``q`` in
        ``offset() + {-2, ..., 2}``.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L')
            sage: ModuleActionIntertwiningOperator(V.verma_module(1/16))._test_iterate()
        """
        tester = self._tester(**options)
        As, ws, us = self._test_elements(tester)
        r = self._offset()
        for a in As:
            for w in ws:
                s = (-1) ** (a.parity() * w.parity())
                for u in us:
                    nwu = self._nmax(w, u)
                    au = a.ope(u)
                    for q in range(-2, 3):
                        q = r + q
                        for p in range(3):
                            lhs = self.nproduct(a.nproduct(w, p), u, q)
                            rhs = self._M3.zero()
                            for j in range(p + 1):
                                t = a.nproduct(self.nproduct(w, u, q + j), p - j)
                                if j < len(au):
                                    t -= (-1) ** p * s * self.nproduct(w, au[j], p + q - j)
                                rhs += (-1) ** j * binomial(p, j) * t
                            tester.assertEqual(lhs, rhs)
                        lhs = self.nproduct(a.nproduct(w, -1), u, q)
                        rhs = self._M3.zero()
                        if nwu is not None:
                            for j in range(ZZ(nwu - q) + 1):
                                rhs += a.nproduct(self.nproduct(w, u, q + j), -1 - j)
                        for j in range(len(au)):
                            rhs += s * self.nproduct(w, au[j], q - 1 - j)
                        tester.assertEqual(lhs, rhs)

    def _test_translation(self, **options):
        r"""
        ``(L_{-1} w)_(n) u = -n w_(n-1) u`` (``L_{-1} = T_(0)`` for the
        conformal vector ``T`` of ``V``; skipped without one), ``n`` in
        ``offset() + {-2, ..., 2}``.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L')
            sage: ModuleActionIntertwiningOperator(V.verma_module(1/16))._test_translation()
        """
        tester = self._tester(**options)
        T = self._V.conformal_vector()
        if T is None:
            return
        As, ws, us = self._test_elements(tester)
        r = self._offset()
        for w in ws:
            dw = T.nproduct(w, 0)
            for u in us:
                for n in range(-2, 3):
                    n = r + n
                    tester.assertEqual(self.nproduct(dw, u, n), -n * self.nproduct(w, u, n - 1))


class ModuleActionIntertwiningOperator(IntertwiningOperator):
    r"""
    The action ``Y_M`` of ``V`` on a module ``M``, an intertwining operator
    of type ``(M; V, M)`` (``V`` as its adjoint module).

    INPUT:

    - ``M`` -- a module over a vertex algebra ``V`` with an adjoint module

    EXAMPLES::

        sage: import vertex_algebras as va
        sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
        sage: V = va.Affine(QQ, 'A1', 1, conformal_vector='sugawara'); E, H, F = V.gens()
        sage: A = V.adjoint_module(); Y = ModuleActionIntertwiningOperator(A)
        sage: Y.nproduct(A(E), A(F), 0) == A(E.nproduct(F, 0))
        True
        sage: TestSuite(Y).run()
    """

    @staticmethod
    def __classcall_private__(cls, M):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: M = va.Virasoro(QQ, 1/2, conformal_vector='L').verma_module(0)
            sage: ModuleActionIntertwiningOperator(M) is ModuleActionIntertwiningOperator(M)
            True
            sage: loads(dumps(ModuleActionIntertwiningOperator(M))) is ModuleActionIntertwiningOperator(M)
            True
        """
        return super().__classcall__(cls, M)

    def __init__(self, M):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: M = va.Virasoro(QQ, 1/2, conformal_vector='L').verma_module(0)
            sage: ModuleActionIntertwiningOperator(M).modules()[1] is M
            True
        """
        IntertwiningOperator.__init__(self, M.vertex_algebra().adjoint_module(), M, M)

    def _product_key(self, w, n, u):
        r"""
        ``a_(n) m`` for the key ``a`` of ``V``.

        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: ModuleActionIntertwiningOperator(M)._product_key(((0, 0),), 1, ((), 0))
            {((), 0): 1/16}
        """
        return self._M3._action_mono(w, n, u)

    def _nmax_key(self, w, u):
        r"""
        The module's bound.

        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: ModuleActionIntertwiningOperator(M)._nmax_key(((0, 0),), ((), 0))
            1
        """
        return self._M3._nmax_key(w, u)


class TransposedIntertwiningOperator(IntertwiningOperator):
    r"""
    The transpose ``Y^t(u, z) w = (-1)^{|u||w|} e^{z L_{-1}} Y(w, -z) u`` of
    an intertwining operator ``Y`` of type ``(M3; M1 M2)`` with integral
    powers: ``u_(n) w = (-1)^{|u||w|} Σ_{j >= 0} (-1)^{n+j+1} L_{-1}^j / j!
    (w_(n+j) u)`` ([FHL1993]_, Prop. 5.4.7).  ``L_{-1} = T_(0)`` for the
    conformal vector ``T`` of ``V``.

    INPUT:

    - ``Y`` -- an intertwining operator with :meth:`~IntertwiningOperator.offset` 0

    EXAMPLES:

    The transpose of the action of ``V`` on ``M`` (the "module-to-algebra"
    product ``m_(n) a`` of the extension ``V ⊕ M``); transposing twice
    gives back ``Y``::

        sage: import vertex_algebras as va
        sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
        sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
        sage: Y = ModuleActionIntertwiningOperator(M); Yt = Y.transpose(); L = V.gen('L')
        sage: Yt.ope(M.highest_weight_vector(), V.adjoint_module()(L))
        [-15/16*L_{-1} v, 1/16*v]
        sage: Ytt = Yt.transpose(); A = V.adjoint_module(); v = M.highest_weight_vector()
        sage: all(Ytt.nproduct(A(L), v, n) == Y.nproduct(A(L), v, n) for n in range(-2, 3))
        True
        sage: TestSuite(Yt).run()

    TESTS::

        sage: import vertex_algebras as va
        sage: J = va.Lattice(QQ, matrix([[2]])).J(0)
        sage: V = va.Lattice(QQ, matrix([[2]]), conformal_vector=J.no(J)/4)
        sage: M = V.simple_module([1/2]); V.intertwining_operator(M, M).transpose()
        Traceback (most recent call last):
        ...
        ValueError: the transpose needs integral powers of z (offset 0, not 1/2)
        sage: va.Lattice(QQ, matrix([[2]])).intertwining_operator(V.simple_module([0]), V.simple_module([0]))
        Traceback (most recent call last):
        ...
        ValueError: ... is not a module over ...
    """

    @staticmethod
    def __classcall_private__(cls, Y):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator, TransposedIntertwiningOperator
            sage: M = va.Virasoro(QQ, 1/2, conformal_vector='L').verma_module(0); Y = ModuleActionIntertwiningOperator(M)
            sage: TransposedIntertwiningOperator(Y) is Y.transpose()
            True
        """
        return super().__classcall__(cls, Y)

    def __init__(self, Y):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: Y = ModuleActionIntertwiningOperator(va.Virasoro(QQ, 1/2).verma_module(0)); Y.transpose()
            Traceback (most recent call last):
            ...
            ValueError: the transpose needs the conformal vector of the vertex algebra (L_{-1} = T_(0))
        """
        if Y._offset() != 0:
            raise ValueError('the transpose needs integral powers of z (offset 0, not {})'.format(Y._offset()))
        T = Y.vertex_algebra().conformal_vector()
        if T is None:
            raise ValueError('the transpose needs the conformal vector of the vertex algebra (L_{-1} = T_(0))')
        M1, M2, M3 = Y.modules()
        IntertwiningOperator.__init__(self, M2, M1, M3)
        self._Y = Y
        self._T = dict(T.monomial_coefficients())

    def _repr_(self):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: ModuleActionIntertwiningOperator(va.Virasoro(QQ, 1/2, conformal_vector='L').verma_module(0)).transpose()
            Transpose of Intertwining operator of type ...
        """
        return 'Transpose of {}'.format(self._Y)

    def _product_key(self, u, n, w):
        r"""
        ``u_(n) w = (-1)^{|u||w|} Σ_j (-1)^{n+j+1} L_{-1}^j/j! (w_(n+j) u)``.

        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: ModuleActionIntertwiningOperator(M).transpose()._product_key(((), 0), 0, ((0, 0),))
            {(((0, -1),), 0): -15/16}
        """
        Y = self._Y
        M3 = self._M3
        s = (-1) ** (self._M1._parity_key(u) * self._M2._parity_key(w))
        out = {}
        top = Y._nmax_key(w, u)
        for j in range(ZZ(top - n) + 1):
            d = Y._product_mono(w, n + j, u)
            for _ in range(j):
                if not d:
                    break
                d = M3._action_raw(self._T, 0, d)
            if d:
                _add_into(out, d, s * QQ(-1) ** (n + j + 1) / factorial(j))
        return out

    def _nmax_key(self, u, w):
        r"""
        ``Y``'s bound for ``(w, u)``.

        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: ModuleActionIntertwiningOperator(M).transpose()._nmax_key(((), 0), ((0, 0),))
            1
        """
        return self._Y._nmax_key(w, u)
