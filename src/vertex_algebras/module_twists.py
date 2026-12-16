# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) Cardiff University 2026
r"""
Pullbacks, twists, spectral flows and screening twists of modules.

- :class:`PullbackModule` (``M.pullback(φ)``): for a morphism of vertex
  algebras ``φ: U -> V`` and a ``V``-module ``M``, the ``U``-module on the
  same space with ``a_(n) m = φ(a)_(n) m``; ``M.twist(σ)`` for an
  automorphism ``σ`` of ``V`` (``M^σ``).  Restrictions to subalgebras are
  pullbacks along their inclusions.

- :class:`ScreeningTwistedModule` (``M.screening_twist(v, W)``) and
  :class:`DoubleScreeningTwistedModule` (``M.double_screening_twist(v1,
  v2, W)``): Adamović–Milas' deformations by screening currents
  ([AM2009]_, [AM2012]_), modules of subalgebras ``W`` in the kernel of
  screening operators on sums of modules (the sectors), with Jordan blocks
  of ``L_0``; their common base class :class:`SectorTwistedModule`.

- :class:`SpectralFlowModule` (``M.spectral_flow(h)``): H. Li's
  ``Δ``-operator twist: [Li1997]_, (3.6), Lemma 3.3, Props. 2.1 and
  3.2 (stated there for regular vertex operator algebras and primary
  ``h`` of weight 1; the code checks only the conditions below).  For
  ``h ∈ V`` with ``h_(n) h = δ_{n,1} γ`` (``n >= 0``) and ``h_(0)``
  semisimple with integer eigenvalues on ``V``,

  ``Δ(h, z) = z^{h_(0)} exp(Σ_{k >= 1} h_(k) / (-k) (-z)^{-k})``

  and ``(M, Y_M(Δ(h, z) ·, z))`` is again a module.  For a basis vector
  ``a`` of ``V`` with ``h_(0) a = q a``, ``Δ(h, z) a = Σ_j a_j z^{q - j}``
  with ``a_0 = a``, ``j a_j = Σ_{k=1}^j k c_k h_(k) a_{j-k}``, ``c_k =
  (-1)^{k+1}/k`` (the ``h_(k)``, ``k >= 1``, commute), so the new action is
  ``a_(n) m = Σ_j (a_j)_(n + q - j) m``.  With a conformal vector ``T``,
  ``Δ(h, z) T = T + z^{-1} T_1 + z^{-2} T_2`` (``T_1 = h_(1) T``, ``= h``
  for primary ``h``; ``T_2 = γ/2`` then), so the new ``L_0`` is ``L_0 +
  (T_1)_(0) + T_2``: weights shift by the eigenvalue of ``(T_1)_(0)``, a
  linear function of the grade.  Spectral flow leaves positive energy;
  the graded weight spaces stay finite.

EXAMPLES:

Spectral flow of a lattice module by ``J_μ``, ``μ`` in the dual lattice, is
the module of the shifted coset (Li's simple currents; the flow keeps
the grades of ``M``, those of the coset are shifted by ``μ``)::

    sage: import vertex_algebras as va
    sage: J = va.Lattice(QQ, matrix([[2]])).J(0)
    sage: L = va.Lattice(QQ, matrix([[2]]), conformal_vector=J.no(J)/4,
    ....:                horizontal_grading='lattice')
    sage: M = L.simple_module([0]); F = M.spectral_flow(L.J(0)/2)
    sage: N = L.simple_module([1/2]); G = N.horizontal_grading_group()
    sage: all(F.character(5, G([p])) == N.character(5, G([p + 1/2])) for p in [0, 1, -1, 2])
    True
    sage: F.character(3, G([0]))
    q^(1/4) + q^(5/4) + 2*q^(9/4) + O(q^3)

AUTHORS:

- Christopher Raymond, Simon Wood (2026): initial version
"""

from sage.arith.functions import lcm
from sage.arith.misc import binomial
from sage.misc.functional import denominator
from sage.rings.infinity import Infinity
from sage.rings.integer_ring import ZZ
from sage.rings.rational_field import QQ

from .vertex_algebra_module import VertexAlgebraModule


def _key_dict(V, a):
    r"""
    The coefficients of a vertex algebra element (``a`` an element).

    TESTS::

        sage: import vertex_algebras as va
        sage: from vertex_algebras.module_twists import _key_dict
        sage: V = va.Virasoro(QQ, 1/2); _key_dict(V, V.gen(0))
        {((0, 0),): 1}
    """
    return dict(V(a).monomial_coefficients())


def _some_key(M):
    r"""
    A basis key of ``M``: of its highest weight vector, else of lowest
    weight.

    TESTS::

        sage: import vertex_algebras as va
        sage: from vertex_algebras.module_twists import _some_key
        sage: H = va.FreeBosons(QQ); J = H.gen(0); H = H.with_conformal_vector(J.no(J)/2)
        sage: _some_key(H.adjoint_module())
        ()
    """
    try:
        return next(iter(M.highest_weight_vector().support()))
    except AttributeError:
        return next(iter(M.weight_space(M._weight_base()).iter_basis_keys()))


def _rewrap_weight_space(P, S, weight, horizontal_grade):
    r"""
    The weight space ``S`` of the underlying module (spanned by basis keys)
    as a weight space of ``P`` (same keys) of weight ``weight``.

    TESTS::

        sage: import vertex_algebras as va
        sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(0).simple_quotient()
        sage: P = M.pullback(End(V).identity()); P.weight_space(2).basis()
        [L_{-2} v]
    """
    from .weight_spaces import WeightSpace, _KeyEnumeration
    if not hasattr(S, 'iter_basis_keys'):
        raise NotImplementedError('weight spaces of {} are not spanned by basis keys'.format(P))
    finite = S.is_finite_dimensional()
    return WeightSpace(P, weight, horizontal_grade, _KeyEnumeration(finite, factory=S.iter_basis_keys))


def _inverse(phi):
    r"""
    The inverse of an endomorphism ``phi`` of a vertex algebra (also of an
    involution whose inverse is not computed by ``inverse()``), or ``None``.

    TESTS::

        sage: import vertex_algebras as va
        sage: from vertex_algebras.module_twists import _inverse
        sage: L = va.Lattice(QQ, matrix([[2]])); J, ep, em = L.gens()
        sage: s = L.hom([em, ep], L); _inverse(s) == s
        True
        sage: H = va.FreeBosons(QQ); J = H.gen(0)
        sage: _inverse(va.Virasoro(QQ, 1).hom([J.no(J)/2], H)) is None
        True
    """
    if phi.domain() is not phi.codomain():
        return None
    for cand in (None, phi):
        try:
            return phi.inverse(cand)
        except (ValueError, NotImplementedError, TypeError):
            pass
    return None


class PullbackModule(VertexAlgebraModule):
    r"""
    The pullback ``φ^* M`` of a ``V``-module ``M`` along a morphism ``φ: U ->
    V``: the space of ``M`` with ``a_(n) m = φ(a)_(n) m`` for ``a ∈ U``.
    Conformally graded with ``M``'s weights iff ``φ`` maps the conformal
    vector of ``U`` to that of ``V``; graded by ``M``'s grading group when
    ``φ`` maps every generator to an element of the same grade.

    INPUT:

    - ``M`` -- a module over a vertex algebra ``V``
    - ``phi`` -- a morphism of vertex algebras ``φ: U -> V`` (its codomain
      must be ``V`` itself)
    - ``name`` -- (default: ``'Pullback'``) a string used in the repr;
      ``'Twist'`` (as ``M.twist(σ)`` passes) prints ``Twist of M by σ``

    EXAMPLES:

    The Chevalley involution of ``sl_2`` swaps the highest weights of the
    Weyl modules ``E_0 ↦ -F_0``: the doublet stays a doublet, with the
    roles of its vectors exchanged::

        sage: import vertex_algebras as va
        sage: V = va.Affine(QQ, 'A1', 1, conformal_vector='sugawara'); E, H, F = V.gen(0), V.gen(1), V.gen(2)
        sage: sigma = V.hom([-F, -H, -E], V)
        sage: U = V.zhu_algebra().module({'alpha[1]': matrix([[0, 1], [0, 0]]),
        ....:     'alphacheck[1]': matrix([[1, 0], [0, -1]]), '-alpha[1]': matrix([[0, 0], [1, 0]])})
        sage: M = V.induced_module(U); Mt = M.twist(sigma); Mt
        Twist of Induced module ... by Vertex algebra endomorphism of ...
        sage: u0, u1 = [Mt(M.monomial(((), j))) for j in (0, 1)]
        sage: H.mode(u0, 0) == -u0, H.mode(u1, 0) == u1
        (True, True)
        sage: Mt.character(3) == M.character(3)
        True
        sage: TestSuite(Mt).run()
    """

    def __init__(self, M, phi, name='Pullback'):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: P = M.pullback(End(V).identity()); P.vertex_algebra() is V
            True
            sage: M.pullback(va.FreeBosons(QQ).hom([va.FreeBosons(QQ).gen(0)]))
            Traceback (most recent call last):
            ...
            ValueError: the codomain of the morphism must be the vertex algebra of the module
        """
        if phi.codomain() is not M.vertex_algebra():
            raise ValueError('the codomain of the morphism must be the vertex algebra of the module')
        U = phi.domain()
        self._M = M
        self._phi = phi
        self._name = name
        self._phi_memo = {}
        graded = M._is_graded_module and phi.is_conformal()
        if M._mgrading is not None and self._grade_preserving(phi):
            self._mgrading = M._mgrading
        VertexAlgebraModule.__init__(self, U, M._indices, super=M._is_super_module, graded=graded)

    @staticmethod
    def _grade_preserving(phi):
        r"""
        Whether ``φ`` maps every generator to an element of the same grade
        (same grading group).

        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.module_twists import PullbackModule
            sage: V = va.Affine(QQ, 'A1', 1); E, H, F = V.gens()
            sage: PullbackModule._grade_preserving(End(V).identity()), PullbackModule._grade_preserving(V.hom([-F, -H, -E], V))
            (True, False)
        """
        U, V = phi.domain(), phi.codomain()
        if U._grading is None or V._grading is None or U._grading['group'] is not V._grading['group']:
            return False
        gens = dict(zip(U.variable_names(), U.gens()))
        for n, img in phi.im_gens_dict().items():
            if img.is_zero():
                continue
            try:
                if V.horizontal_grade(img) != U.horizontal_grade(gens[n]):
                    return False
            except ValueError:
                return False
        return True

    def _repr_(self):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: M.pullback(End(V).identity())
            Pullback of Verma module ... along Vertex algebra endomorphism of ...
        """
        prep = 'by' if self._name == 'Twist' else 'along'
        return '{} of {} {} {}'.format(self._name, self._M, prep, repr(self._phi).split('\n')[0])

    def underlying_module(self):
        r"""
        The module ``M`` pulled back.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: M.pullback(End(V).identity()).underlying_module() is M
            True
        """
        return self._M

    def morphism(self):
        r"""
        The morphism ``φ`` pulled back along.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: M.pullback(End(V).identity()).morphism() == End(V).identity()
            True
        """
        return self._phi

    def _image(self, a):
        r"""
        ``φ`` of the basis key ``a`` of ``U``, a raw dict over ``V``'s keys.

        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.FermionicGhosts(QQ); b, c = V.gens()
            sage: M = V.adjoint_module().pullback(V.hom([c, b])); M._image(((0, 0),))
            {((1, 0),): 1}
        """
        try:
            return self._phi_memo[a]
        except KeyError:
            U, V = self._phi.domain(), self._phi.codomain()
            d = self._phi_memo[a] = _key_dict(V, self._phi(U.monomial(a)))
            return d

    def _action_key(self, a, n, m):
        r"""
        ``a_(n) m = φ(a)_(n) m``.

        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.FermionicGhosts(QQ); b, c = V.gens()
            sage: A = V.adjoint_module(); M = A.pullback(V.hom([c, b]))
            sage: b.nproduct(M(A(c)), 0) == M(A(c.nproduct(c, 0))), b.nproduct(M(A(b)), 0)
            (True, |0>)
        """
        return self._M._action_raw(self._image(a), n, {m: self._one_R})

    def _nmax_key(self, a, m):
        r"""
        The largest ``n`` with ``φ(a)_(n) m`` possibly nonzero.

        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: M.pullback(End(V).identity())._nmax_key(((0, 0),), ((), 0))
            1
        """
        d = self._image(a)
        return max((self._M._nmax_key(b, m) for b in d), default=-1)

    def _parity_key(self, m):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.FermionicGhosts(QQ); b, c = V.gens()
            sage: V.adjoint_module().pullback(V.hom([c, b]))._parity_key(((0, 0),))
            1
        """
        return self._M._parity_key(m)

    def _repr_term(self, m):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: M.pullback(End(V).identity())._repr_term(((), 0))
            'v'
        """
        return self._M._repr_term(m)

    def _weight_key(self, m):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: M.pullback(End(V).identity())._weight_key(((), 0))
            1/16
        """
        return self._M._weight_key(m)

    def _weight_space_enumeration(self, W, G):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: M.pullback(End(V).identity()).weight_space(1/16 + 2).dimension()
            2
        """
        return self._M._weight_space_enumeration(W, G)

    def weight_space(self, weight, horizontal_grade=None):
        r"""
        ``M``'s weight space, with the vectors of ``self``.

        INPUT:

        - ``weight`` -- a conformal weight
        - ``horizontal_grade`` -- (default: ``None``) a grade of ``M``'s
          grading group, or ``None`` for all grades

        OUTPUT:

        A weight space of ``self`` on the basis keys of ``M``'s weight
        space (``ValueError`` if ``self`` is not conformally graded,
        ``NotImplementedError`` if ``M``'s weight space is not spanned by
        basis keys).

        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: M.pullback(End(V).identity()).weight_space(1/16 + 1).basis()
            [L_{-1} v]
        """
        if not self._is_graded_module:
            raise ValueError('{} is not conformally graded'.format(self))
        return _rewrap_weight_space(self, self._M.weight_space(weight, horizontal_grade), weight, horizontal_grade)

    def _weight_bounds(self, G):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: M.pullback(End(V).identity())._weight_bounds(None)
            (1/16, 16)
        """
        return self._M._weight_bounds(G)

    def _weight_base(self):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: M.pullback(End(V).identity())._weight_base()
            1/16
        """
        return self._M._weight_base()

    def _key_order(self, m):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: P = M.pullback(End(V).identity()); P._key_order(((), 0)) == M._key_order(((), 0))
            True
        """
        return self._M._key_order(m)

    def _grade_key(self, m):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: L = va.Lattice(QQ, matrix([[2]]), horizontal_grading='lattice')
            sage: M = L.simple_module([1/2]); P = M.pullback(End(L).identity())
            sage: P._grade_key(((), (1/2,)))
            (1,)
        """
        if self._mgrading is None:
            return VertexAlgebraModule._grade_key(self, m)
        return self._M._grade_key(m)

    def _is_simple(self):
        r"""
        A twist of a simple module by an automorphism is simple; other
        pullbacks are not known to be.

        TESTS::

            sage: import vertex_algebras as va
            sage: L = va.Lattice(QQ, matrix([[2]])); J, ep, em = L.gens()
            sage: M = L.simple_module([0]); M.twist(L.hom([em, ep], L))._is_simple()
            True
        """
        return _inverse(self._phi) is not None and self._M._is_simple()

    def highest_weight_vector(self):
        r"""
        ``M``'s highest weight vector, in ``self``.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: M.pullback(End(V).identity()).highest_weight_vector()
            v
        """
        return self(self._M.highest_weight_vector())

    def _element_constructor_(self, x):
        r"""
        Vectors of ``M`` convert (same space).

        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.Virasoro(QQ, 1/2, conformal_vector='L'); M = V.verma_module(1/16)
            sage: P = M.pullback(End(V).identity()); P(M.highest_weight_vector()).parent() is P
            True
        """
        if getattr(x, 'parent', None) is not None and x.parent() is self._M:
            return self._from_dict(dict(x.monomial_coefficients()))
        return VertexAlgebraModule._element_constructor_(self, x)


class SpectralFlowModule(VertexAlgebraModule):
    r"""
    The spectral flow (H. Li's ``Δ``-twist) of a ``V``-module ``M`` by ``h
    ∈ V``: the space of ``M`` with ``Y(a, z) = Y_M(Δ(h, z) a, z)``; see the
    module documentation and [Li1997]_.

    INPUT:

    - ``M`` -- a module over a vertex algebra ``V``
    - ``h`` -- an element of ``V`` (converted into ``V``) with ``h_(n) h =
      δ_{n,1} γ`` for ``n >= 0`` (``γ`` a scalar), ``h_(0)`` acting with
      integer eigenvalues on the generators of ``V``, and of grade 0 if
      ``V`` is graded; ``ValueError`` otherwise

    The result is conformally graded when ``M`` is, ``V`` has a conformal
    vector ``T`` and ``Δ(h, z) T`` has the form described in the module
    documentation.

    EXAMPLES:

    Spectral flow of the vacuum of ``V^1(sl_2)`` by ``H/2`` (``h_(0)`` has
    the eigenvalues ``±1`` on ``E``, ``F``): the top of the result is the
    image of the vacuum, of weight ``k/4 = 1/4`` and charge ``H_0 = k = 1``,
    the highest weight vector of the doublet module ([Li1997]_, Prop. 3.5)::

        sage: import vertex_algebras as va
        sage: V = va.Affine(QQ, 'A1', 1, conformal_vector='sugawara'); E, H, F = V.gens()
        sage: M = V.induced_module(V.zhu_algebra().module({'alpha[1]': matrix([[0]]),
        ....:     'alphacheck[1]': matrix([[0]]), '-alpha[1]': matrix([[0]])}))
        sage: S = M.spectral_flow(H/2); v = S(M.highest_weight_vector())
        sage: S._weight_key(((), 0)), H.mode(v, 0) == v, E.mode(v, 0).is_zero(), F.mode(v, 0).is_zero()
        (1/4, True, True, False)
        sage: TestSuite(S).run()

    TESTS:

    The flow of ``V_{λ+L}`` by ``J_μ`` (``μ`` in the dual lattice, in the
    coordinates of the basis of ``L``) is ``V_{λ+μ+L}``: graded characters
    agree with the grades shifted by ``μ``, and ``J_i(0)`` acts on the image
    of ``e^p`` by ``B(x_i, p + μ)``. Checked for ``A_2`` and the odd
    lattice ``√3 Z``::

        sage: import vertex_algebras as va
        sage: for B, lam, mu in [(matrix([[2, -1], [-1, 2]]), [0, 0], [2/3, 1/3]),
        ....:                    (matrix([[2, -1], [-1, 2]]), [1/3, 2/3], [1/3, 2/3]),
        ....:                    (matrix([[3]]), [1/3], [1/3])]:
        ....:     L0 = va.Lattice(QQ, B); r = B.nrows(); Bi = B.inverse()
        ....:     T = sum(Bi[i, j] * L0.J(i).no(L0.J(j)) for i in range(r) for j in range(r)) / 2
        ....:     L = va.Lattice(QQ, B, conformal_vector=T, horizontal_grading='lattice')
        ....:     M = L.simple_module(lam); F = M.spectral_flow(sum(mu[i] * L.J(i) for i in range(r)))
        ....:     N = L.simple_module([lam[i] + mu[i] for i in range(r)]); G = N.horizontal_grading_group()
        ....:     l, m = vector(QQ, lam), vector(QQ, mu)
        ....:     grades = [l + vector(QQ, [s] + [0] * (r - 1)) for s in (0, 1, -1)]
        ....:     w = M.highest_weight_vector(); v = F(w); p = vector(QQ, w.leading_support()[1])
        ....:     print(F.character(2, G(grades[0])),
        ....:           all(F.character(4, G(g)) == N.character(4, G(g + m)) for g in grades),
        ....:           all(L.J(i).nproduct(v, 0) == (B * (p + m))[i] * v for i in range(r)))
        q^(1/3) + 2*q^(4/3) + O(q^2) True True
        q^(4/3) + O(q^2) True True
        q^(2/3) + q^(5/3) + O(q^2) True True

    Heisenberg Fock modules: the flow of ``F_0`` by ``3J`` acts as ``F_3``;
    flows compose (by ``J``, then ``2J``), the flow by ``-3J`` undoes the one
    by ``3J``, and the flow by 0 changes nothing::

        sage: Hb = va.FreeBosons(QQ); J = Hb.gen(0); Hb = Hb.with_conformal_vector(J.no(J)/2); J = Hb.gen(0)
        sage: fock = lambda a: Hb.induced_module(Hb.zhu_algebra().module({'alpha': matrix([[a]])}))
        sage: F0, F3 = fock(0), fock(3)
        sage: keys = [k for w in range(4) for k in F0.weight_space(w).basis_keys()]
        sage: def same(S1, S2):
        ....:     return all(J.nproduct(S1.monomial(k), n).monomial_coefficients()
        ....:                == J.nproduct(S2.monomial(k), n).monomial_coefficients()
        ....:                for k in keys for n in range(-2, 3))
        sage: S3 = F0.spectral_flow(3*J)
        sage: same(S3, F3), S3.character(9) == F3.character(9)
        (True, True)
        sage: same(F0.spectral_flow(J).spectral_flow(2*J), S3), same(F3.spectral_flow(-3*J), F0), same(F0.spectral_flow(0*J), F0)
        (True, True, True)

    At the admissible level ``k = -1/2`` the flow of ``L(-1/2)`` by ``H/2``
    is not positive energy: the lowest weight of a grade decreases without
    bound as the grade decreases. The graded pieces are finite, and the new
    ``L_0 = T_(1)`` acts on every basis vector by its weight::

        sage: V = va.Affine(QQ, 'A1', -1/2, conformal_vector='sugawara'); E, H, F = V.gens()
        sage: L = V.induced_module(V.zhu_algebra().module({'alpha[1]': matrix([[0]]),
        ....:     'alphacheck[1]': matrix([[0]]), '-alpha[1]': matrix([[0]])})).simple_quotient()
        sage: S = L.spectral_flow(H/2); G = L.horizontal_grading_group()
        sage: ws = {g: S._shift(S._grade_coords(G([g]))) for g in [-4, -2, 0, 2, 4]}; ws
        {-4: -17/8, -2: -9/8, 0: -1/8, 2: 7/8, 4: 15/8}
        sage: [S.weight_space(ws[g] + d, G([g])).dimension() for g in [-2, 0, 2] for d in range(3)]
        [0, 1, 2, 1, 1, 3, 0, 1, 2]
        sage: T = V.conformal_vector()
        sage: keys = [b for g in [-2, 0, 2] for d in range(3) for b in S.weight_space(ws[g] + d, G([g])).basis_keys()]
        sage: all(T.nproduct(S.monomial(b), 1) == S._weight_key(b) * S.monomial(b) for b in keys)
        True
    """

    def __init__(self, M, h):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.Affine(QQ, 'A1', 1, conformal_vector='sugawara'); E, H, F = V.gens()
            sage: M = V.adjoint_module()
            sage: M.spectral_flow(E)
            Traceback (most recent call last):
            ...
            ValueError: h_(0) does not act with integer eigenvalues on the generators of V (alphacheck[1]: None)
            sage: M.spectral_flow(H.no(H))
            Traceback (most recent call last):
            ...
            ValueError: h_(n) h must be zero for n >= 0 except n = 1 (a multiple of the vacuum)
            sage: M.spectral_flow(H/4)
            Traceback (most recent call last):
            ...
            ValueError: h_(0) does not act with integer eigenvalues on the generators of V (alpha[1]: 1/2)
        """
        V = M.vertex_algebra()
        h = V(h)
        self._M = M
        self._h = h
        poles = h.ope(h)
        if any(not p.is_zero() for i, p in enumerate(poles) if i != 1):
            raise ValueError('h_(n) h must be zero for n >= 0 except n = 1 (a multiple of the vacuum)')
        gam = poles[1] if len(poles) > 1 else V.zero()
        if gam.is_zero():
            self._gamma = QQ.zero()
        else:
            d = gam.monomial_coefficients()
            if set(d) != {V._vacuum_key()}:
                raise ValueError('h_(n) h must be zero for n >= 0 except n = 1 (a multiple of the vacuum)')
            self._gamma = d[V._vacuum_key()]
        self._coeffs = {}
        for name, g in zip(V.variable_names(), V.gens()):
            q = self._eigenvalue(g)
            if q is None or q not in ZZ:
                raise ValueError('h_(0) does not act with integer eigenvalues on the generators of V ({}: {})'.format(name, q))
        if V._grading is not None and any(any(x != 0 for x in V._grade_key(k)) for k in h.support()):
            raise ValueError('h must be homogeneous of grade 0')
        T = V.conformal_vector()
        graded = M._is_graded_module and T is not None
        self._mgrading = M._mgrading
        self._eig_memo = {}
        if graded:
            Tj = self._delta(T)
            if any(j >= 3 and not x.is_zero() for j, x in Tj.items()) or any(j < 0 for j in Tj):
                graded = False
            else:
                self._T1 = Tj.get(1, V.zero())
                T2 = Tj.get(2, V.zero())
                d = T2.monomial_coefficients()
                if set(d) - {V._vacuum_key()}:
                    graded = False
                self._t2 = d.get(V._vacuum_key(), QQ.zero())
        VertexAlgebraModule.__init__(self, V, M._indices, super=M._is_super_module, graded=graded)

    def _repr_(self):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: H = va.FreeBosons(QQ); M = H.adjoint_module(); M.spectral_flow(H.gen(0))
            Spectral flow of Adjoint module of ... by alpha
        """
        return 'Spectral flow of {} by {}'.format(self._M, self._h)

    def underlying_module(self):
        r"""
        The module ``M`` flowed.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: H = va.FreeBosons(QQ); M = H.adjoint_module(); M.spectral_flow(H.gen(0)).underlying_module() is M
            True
        """
        return self._M

    def _eigenvalue(self, a):
        r"""
        The eigenvalue of ``h_(0)`` on the element ``a`` of ``V``, ``None``
        if ``a`` is not an eigenvector.

        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.Affine(QQ, 'A1', 1); E, H, F = V.gens()
            sage: S = V.adjoint_module().spectral_flow(H/2)
            sage: S._eigenvalue(E), S._eigenvalue(E + F)
            (1, None)
        """
        b = self._h.nproduct(a, 0)
        if b.is_zero():
            return QQ.zero()
        da, db = a.monomial_coefficients(), b.monomial_coefficients()
        if set(da) != set(db):
            return None
        k = next(iter(da))
        q = db[k] / da[k]
        return q if b == q * a else None

    def _delta(self, a):
        r"""
        ``Δ(h, z) a`` for an ``h_(0)``-eigenvector ``a`` with eigenvalue
        ``q``: ``{j: a_j}`` with ``Δ(h, z) a = Σ_j a_j z^{q - j}``.

        TESTS::

            sage: import vertex_algebras as va
            sage: V = va.Affine(QQ, 'A1', 1, conformal_vector='sugawara'); E, H, F = V.gens()
            sage: S = V.adjoint_module().spectral_flow(H/2)
            sage: d = S._delta(V.conformal_vector()); sorted(d), d[1] == H/2, d[2]
            ([0, 1, 2], True, 1/4)
        """
        h = self._h
        out = {0: a}
        reach = len(h.ope(a)) - 1
        j = 1
        while j <= reach:
            acc = a.parent().zero()
            for k in range(1, j + 1):
                prev = out.get(j - k)
                if prev is None or prev.is_zero():
                    continue
                acc += k * (QQ(-1) ** (k + 1) / k) * h.nproduct(prev, k)
            acc = acc / j
            if not acc.is_zero():
                out[j] = acc
                reach = max(reach, j + len(h.ope(acc)) - 1)
            j += 1
        return out

    def _coefficients(self, a):
        r"""
        For a basis key ``a`` of ``V``: ``(q, [(j, raw dict of a_j)])``.

        TESTS::

            sage: import vertex_algebras as va
            sage: H = va.FreeBosons(QQ); S = H.adjoint_module().spectral_flow(H.gen(0))
            sage: S._coefficients(((0, 0),))
            (0, [(0, {((0, 0),): 1}), (1, {(): 1})])
        """
        try:
            return self._coeffs[a]
        except KeyError:
            pass
        V = self._M.vertex_algebra()
        x = V.monomial(a)
        q = self._eigenvalue(x)
        if q is None or q not in ZZ:
            raise ValueError('h_(0) is not diagonal with integer eigenvalues on {}'.format(x))
        q = ZZ(q)
        out = (q, [(j, dict(y.monomial_coefficients())) for j, y in sorted(self._delta(x).items())])
        self._coeffs[a] = out
        return out

    def _action_key(self, a, n, m):
        r"""
        ``a_(n) m = Σ_j (a_j)_(n + q - j) m``.

        TESTS::

            sage: import vertex_algebras as va
            sage: H = va.FreeBosons(QQ); J = H.gen(0); A = H.adjoint_module()
            sage: S = A.spectral_flow(2*J); v = S(A(H.one()))
            sage: J.nproduct(v, 0) == 2*v
            True
        """
        q, coeffs = self._coefficients(a)
        out = {}
        one = self._one_R
        for j, d in coeffs:
            r = self._M._action_raw(d, n + q - j, {m: one})
            for k, c in r.items():
                out[k] = out.get(k, 0) + c
        return {k: c for k, c in out.items() if c}

    def _nmax_key(self, a, m):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: H = va.FreeBosons(QQ); A = H.adjoint_module(); S = A.spectral_flow(H.gen(0))
            sage: S._nmax_key(((0, 0),), ())
            0
        """
        q, coeffs = self._coefficients(a)
        return max((self._M._nmax_key(b, m) - q + j for j, d in coeffs for b in d), default=-1)

    def _parity_key(self, m):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: H = va.FreeBosons(QQ); A = H.adjoint_module(); A.spectral_flow(H.gen(0))._parity_key(())
            0
        """
        return self._M._parity_key(m)

    def _repr_term(self, m):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: H = va.FreeBosons(QQ); A = H.adjoint_module(); A.spectral_flow(H.gen(0))._repr_term(())
            '|0>'
        """
        return self._M._repr_term(m)

    def _key_order(self, m):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: H = va.FreeBosons(QQ); A = H.adjoint_module(); A.spectral_flow(H.gen(0))._key_order(())
            (0, ())
        """
        return self._M._key_order(m)

    def _grade_key(self, m):
        r"""
        ``M``'s grades (``h`` has grade 0).

        TESTS::

            sage: import vertex_algebras as va
            sage: L = va.Lattice(QQ, matrix([[2]]), horizontal_grading='lattice')
            sage: M = L.simple_module([1/2]); M.spectral_flow(L.J(0))._grade_key(((), (1/2,)))
            (1,)
        """
        return self._M._grade_key(m)

    # -------------------------------------------------------------- #
    #  Weights                                                         #
    # -------------------------------------------------------------- #

    def _t1_eigenvalue(self, m):
        r"""
        The eigenvalue of ``(T_1)_(0)`` on the basis key ``m`` of ``M``
        (``ValueError`` if ``m`` is not an eigenvector).

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[2]])).J(0)
            sage: L = va.Lattice(QQ, matrix([[2]]), conformal_vector=J.no(J)/4)
            sage: S = L.simple_module([1/2]).spectral_flow(L.J(0))
            sage: S._t1_eigenvalue(((), (1/2,)))
            1
        """
        try:
            return self._eig_memo[m]
        except KeyError:
            pass
        d = self._M._action_raw(dict(self._T1.monomial_coefficients()), 0, {m: self._one_R})
        if set(d) - {m}:
            raise ValueError('(T_1)_(0) is not diagonal on the basis of {}'.format(self._M))
        e = self._eig_memo[m] = QQ(d.get(m, 0))
        return e

    def _weight_key(self, m):
        r"""
        ``wt_M(m) + (T_1)_(0)-eigenvalue + T_2``.

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[2]])).J(0)
            sage: L = va.Lattice(QQ, matrix([[2]]), conformal_vector=J.no(J)/4)
            sage: S = L.simple_module([0]).spectral_flow(L.J(0)/2)
            sage: S._weight_key(((), (0,))), S._weight_key(((), (-1,)))
            (1/4, 1/4)
        """
        return self._M._weight_key(m) + self._t1_eigenvalue(m) + self._t2

    def _functional(self):
        r"""
        ``(ν, c)``: the eigenvalue of ``(T_1)_(0)`` on a vector of grade
        ``G`` (coordinates of the module's grading group) is ``ν·G + c``;
        ``ν`` is ``None`` when it is zero on ``V`` (then ``c`` is the
        eigenvalue everywhere).

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[2]])).J(0)
            sage: L = va.Lattice(QQ, matrix([[2]]), conformal_vector=J.no(J)/4,
            ....:                horizontal_grading='lattice')
            sage: L.simple_module([1/2]).spectral_flow(L.J(0))._functional()
            ((1), 0)
        """
        try:
            return self._nu
        except AttributeError:
            pass
        from sage.matrix.constructor import matrix
        from sage.modules.free_module_element import vector
        M = self._M
        V = M.vertex_algebra()
        T1 = self._T1
        eigs = []
        for g in V.gens():
            b = T1.nproduct(g, 0)
            q = QQ.zero()
            if not b.is_zero():
                k = next(iter(g.monomial_coefficients()))
                q = b.monomial_coefficients().get(k, 0) / g.monomial_coefficients()[k]
            eigs.append((g, q))
        m0 = _some_key(M)
        if all(q == 0 for g, q in eigs):
            self._nu = (None, self._t1_eigenvalue(m0))
            return self._nu
        iota = M._require_module_grading()
        A, B = iota.A, iota.B
        if A.torsion:
            raise NotImplementedError('spectral flow on modules graded by groups with torsion')
        rows = [vector(QQ, [QQ(x) for x in A.coords(V.horizontal_grade(g))]) for g, q in eigs]
        nuA = matrix(QQ, rows).solve_right(vector(QQ, [q for g, q in eigs]))
        Mi = iota.M.change_ring(QQ) if B.kind == 'vector' else iota.M.change_ring(QQ).matrix_from_rows(list(B.free))
        if Mi.rank() < Mi.nrows():
            raise NotImplementedError('the grading group of the module is larger than that of V')
        nuB = Mi.transpose().solve_right(nuA)
        free = list(range(B.k)) if B.kind == 'vector' else list(B.free)

        def nu(G):
            return sum((nuB[i] * QQ(G[j]) for i, j in enumerate(free)), QQ.zero())
        c = self._t1_eigenvalue(m0) - nu(M._grade_key(m0))
        self._nu = (nuB, c)
        self._nu_fun = nu
        return self._nu

    def _shift(self, G):
        r"""
        The weight shift of the vectors of grade ``G`` (``None``: all
        grades, only if the shift does not depend on the grade).

        TESTS::

            sage: import vertex_algebras as va
            sage: H = va.FreeBosons(QQ); J = H.gen(0); H = H.with_conformal_vector(J.no(J)/2)
            sage: S = H.adjoint_module().spectral_flow(2*H.gen(0)); S._shift(None)
            2
        """
        nuB, c = self._functional()
        if nuB is None:
            return c + self._t2
        if G is None:
            raise ValueError('the weights of a spectral flow depend on the grade: give a grade')
        return self._nu_fun(G) + c + self._t2

    def _weight_space_enumeration(self, W, G):
        r"""
        ``M``'s keys of weight ``W - shift(G)`` and grade ``G``.

        TESTS::

            sage: import vertex_algebras as va
            sage: H = va.FreeBosons(QQ); J = H.gen(0); H = H.with_conformal_vector(J.no(J)/2)
            sage: S = H.adjoint_module().spectral_flow(2*H.gen(0)); S.weight_space(4).dimension()
            2
        """
        return self._M._weight_space_enumeration(W - self._shift(G), G)

    def weight_space(self, weight, horizontal_grade=None):
        r"""
        ``M``'s weight space of weight ``weight - shift(G)`` and grade
        ``G``, with the vectors of ``self``.

        INPUT:

        - ``weight`` -- a conformal weight of ``self``
        - ``horizontal_grade`` -- (default: ``None``) a grade ``G`` of
          ``M``'s grading group (the flow keeps ``M``'s grades), or
          ``None`` for all grades (then the shift must not depend on the
          grade)

        OUTPUT:

        A weight space of ``self`` on the basis keys of ``M``'s weight
        space of weight ``weight - shift(G)`` (``ValueError`` if ``self``
        is not conformally graded).

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[2]])).J(0)
            sage: L = va.Lattice(QQ, matrix([[2]]), conformal_vector=J.no(J)/4,
            ....:                horizontal_grading='lattice')
            sage: S = L.simple_module([0]).spectral_flow(L.J(0)/2); G = S.horizontal_grading_group()
            sage: S.weight_space(1/4, G([-1])).basis()
            [e^(-1)]
        """
        if not self._is_graded_module:
            raise ValueError('{} is not conformally graded'.format(self))
        G = None if horizontal_grade is None else self._grade_coords(horizontal_grade)
        S = self._M.weight_space(weight - self._shift(G), horizontal_grade)
        return _rewrap_weight_space(self, S, weight, horizontal_grade)

    def _weight_bounds(self, G):
        r"""
        ``M``'s bounds shifted (``None`` for all grades when the shift
        depends on the grade).

        TESTS::

            sage: import vertex_algebras as va
            sage: H = va.FreeBosons(QQ); J = H.gen(0); H = H.with_conformal_vector(J.no(J)/2)
            sage: S = H.adjoint_module().spectral_flow(2*H.gen(0)); S._weight_bounds(None)
            (2, 1)
        """
        lb, D = self._M._weight_bounds(G)
        try:
            s = self._shift(G)
        except ValueError:
            return None, D
        D = lcm(ZZ(D), denominator(QQ(s)))
        if lb is None:
            return None, D
        from sage.rings.infinity import Infinity
        if lb == Infinity:
            return lb, D
        return lb + s, D

    def _is_simple(self):
        r"""
        A spectral flow of a simple module is simple (the flow by ``-h``
        undoes it).

        TESTS::

            sage: import vertex_algebras as va
            sage: L = va.Lattice(QQ, matrix([[2]])); M = L.simple_module([0])
            sage: M.spectral_flow(L.J(0)/2)._is_simple()
            True
        """
        return self._M._is_simple()

    def highest_weight_vector(self):
        r"""
        ``M``'s highest weight vector, in ``self`` (not of lowest weight
        in general).

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: L = va.Lattice(QQ, matrix([[2]])); M = L.simple_module([1/2])
            sage: M.spectral_flow(L.J(0)).highest_weight_vector()
            e^(1/2)
        """
        return self(self._M.highest_weight_vector())

    def _element_constructor_(self, x):
        r"""
        Vectors of ``M`` convert (same space).

        TESTS::

            sage: import vertex_algebras as va
            sage: H = va.FreeBosons(QQ); A = H.adjoint_module(); S = A.spectral_flow(H.gen(0))
            sage: S(A(H.one())).parent() is S
            True
        """
        if getattr(x, 'parent', None) is not None and x.parent() is self._M:
            return self._from_dict(dict(x.monomial_coefficients()))
        return VertexAlgebraModule._element_constructor_(self, x)


def _screening_checks(V, v, what='screening current'):
    r"""
    Check that ``v`` is an even primary vector of weight 1 of a module over
    ``V`` (for the conformal vector of ``V``); return its module.

    TESTS::

        sage: import vertex_algebras as va
        sage: from vertex_algebras.module_twists import _screening_checks
        sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
        sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
        sage: Mh = V.simple_module([1/2]); _screening_checks(V, Mh.monomial(((), (-1/2,)))) is Mh
        True
        sage: _screening_checks(V, Mh.monomial(((), (1/2,))))
        Traceback (most recent call last):
        ...
        ValueError: the screening current must be a primary vector of weight 1
    """
    M = v.parent()
    if not getattr(M, '_is_vertex_algebra_module', False) or M.vertex_algebra() is not V:
        raise ValueError('the {} must be a vector of a module over {}'.format(what, V))
    T = V.conformal_vector()
    if T is None:
        raise ValueError('a screening twist needs the conformal vector of {}'.format(V))
    if T.nproduct(v, 1) != v or any(not T.nproduct(v, n).is_zero() for n in (2, 3)):
        raise ValueError('the {} must be a primary vector of weight 1'.format(what))
    if any(M._parity_key(k) for k in v.support()):
        raise ValueError('the {} must be even'.format(what))
    return M


def _integral_intertwiner(V, M1, M2):
    r"""
    ``V.intertwining_operator(M1, M2)``, refused unless its powers of
    ``z`` are integral.

    TESTS::

        sage: import vertex_algebras as va
        sage: from vertex_algebras.module_twists import _integral_intertwiner
        sage: V = va.Lattice(QQ, matrix([[4]]))
        sage: _integral_intertwiner(V, V.simple_module([1/2]), V.simple_module([1/2])).offset()
        0
        sage: _integral_intertwiner(V, V.simple_module([1/2]), V.simple_module([1/4]))
        Traceback (most recent call last):
        ...
        ValueError: the intertwining operator must have integral powers of z
    """
    if not hasattr(V, 'intertwining_operator'):
        raise ValueError('{} has no intertwining operators: give them'.format(V))
    S = V.intertwining_operator(M1, M2)
    if S.offset() != 0:
        raise ValueError('the intertwining operator must have integral powers of z')
    return S


def _positive_products(R, vd, d, kmin=1):
    r"""
    ``[(k, raw dict of v_(k) x)]`` for ``k >= kmin`` with nonzero
    product, ``v = vd`` and ``x = d`` raw dicts, for an intertwining
    operator ``R`` (the bound of ``k`` from ``R._nmax_key``).

    TESTS::

        sage: import vertex_algebras as va
        sage: from vertex_algebras.module_twists import _positive_products
        sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
        sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
        sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
        sage: R = ModuleActionIntertwiningOperator(V.simple_module([1/2])).transpose()
        sage: _positive_products(R, {((), (-1/2,)): 1}, {(((0, 0), (0, 0)), (0,)): 1})
        [(1, {((), (-1/2,)): 4})]
    """
    top = max((R._nmax_key(w, x) for w in vd for x in d), default=-1)
    out = []
    for k in range(kmin, ZZ(top) + 1):
        r = R._product_raw(vd, k, d)
        if r:
            out.append((k, r))
    return out


def _current_operator(M):
    r"""
    An intertwining operator giving ``v_(k) b`` for ``v ∈ M`` and ``b ∈
    V`` (keys of ``V``): of type ``(M; M, V_L)`` for a lattice vertex
    algebra (its module ``V_L`` has the keys of ``V``; the vertex operator
    formula, much faster), else the transpose of the action of ``V`` on
    ``M`` (skew symmetry).  Both give the same products.

    TESTS:

    The two operators agree, also with a nontrivial cocycle::

        sage: import vertex_algebras as va
        sage: from vertex_algebras.module_twists import _current_operator
        sage: from vertex_algebras.intertwining_operator import ModuleActionIntertwiningOperator
        sage: V = va.Lattice(QQ, matrix([[2, 1], [1, 2]]))
        sage: V = V.with_conformal_vector(sum(V.J(i).no(V.J(i)) for i in range(2))/3 - V.J(0).no(V.J(1))/3)
        sage: M = V.simple_module([1/3, 1/3]); vd = {((), (1/3, 1/3)): 1}
        sage: I = _current_operator(M); I.modules()[1] is V.simple_module([0, 0])
        True
        sage: R = ModuleActionIntertwiningOperator(M).transpose()
        sage: all(I._product_raw(vd, k, {b: 1}) == R._product_raw(vd, k, {b: 1})  # long time
        ....:     for h in range(4) for b in V.weight_space(h).basis_keys() for k in range(-2, h + 2))
        True
    """
    from .intertwining_operator import ModuleActionIntertwiningOperator
    from .lattice_vertex_algebra import LatticeVertexAlgebra
    V = M.vertex_algebra()
    if isinstance(V, LatticeVertexAlgebra):
        return V.intertwining_operator(M, V.simple_module([0] * V.rank()))
    return ModuleActionIntertwiningOperator(M).transpose()


class SectorTwistedModule(VertexAlgebraModule):
    r"""
    Base class of the screening twists: a module of a vertex subalgebra
    ``W ⊂ V`` on a direct sum ``M_0 ⊕ ... ⊕ M_r`` of ``V``-modules (the
    sectors; keys ``(i, m)``), on which ``a ∈ W`` acts by the action of
    ``V`` on each sector plus TERMS ``c S(w)_(n-d)`` from sector ``i`` to a
    later sector ``j``, ``w = c_1_(k_1) ... c_r_(k_r) a`` a state made by
    CURRENTS ``c_i`` (vectors of ``V``-modules) and ``S`` an intertwining
    operator.

    Subclasses call ``_init_sectors()`` and set ``_currents`` (``{name:
    (raw dict, weight)}``), ``_cur_ops`` (``{name: {sector: (intertwining
    operator, target sector)}}``: the modes of the current on a sector)
    and ``_chains``: the terms ``(i, j, letters, coef, d)``, ``letters``
    the pairs ``(name, h)`` of the currents (outermost first; ``h`` a lower
    bound of the weights of the module of the state the letter makes),
    ``coef(ks)`` and ``d(ks)`` the coefficient and the shift for the modes
    ``ks``, then the intertwining operators making the states (one per
    letter, ``w = c_(k) y`` from ``y``) and the operator ``S`` of the
    states.  Two ways to act, with the same results: a small element (at
    most ``_ITERATE_MIN`` monomials of ``V``) by its states, formed and
    memoized per monomial (``_terms()``; fast when it acts on many
    vectors); a large sum by the iterate formula (``_twisted_raw()``),
    never forming the states.  Both need the intertwining operators to
    satisfy the Jacobi identity among themselves (as those of a
    generalized lattice vertex algebra do).  ``L_0`` is not
    diagonalisable in general: the conformal weights are generalized
    eigenvalues, those of the sectors.

    EXAMPLES::

        sage: import vertex_algebras as va
        sage: from vertex_algebras.module_twists import SectorTwistedModule
        sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
        sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
        sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
        sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
        sage: isinstance(P, SectorTwistedModule), P.sectors() == (Mh, V.simple_module([0]))
        (True, True)
    """

    def _init_sectors(self, W, sectors, shifts):
        r"""
        Store ``W`` and the sectors; ``shifts`` are the coordinates of the
        grades added to the grades of the sectors (or ``None``: no
        grading).

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir); P._shifts is None
            True
        """
        from .vertex_algebra_submodule import DirectSumOfModules
        self._W, self._V = W, sectors[0].vertex_algebra()
        self._sectors = tuple(sectors)
        self._D = DirectSumOfModules(self._sectors)
        self._lift_memo, self._terms_memo = {}, {}
        self._shifts = shifts
        if shifts is not None:
            self._mgrading = sectors[0]._mgrading
        VertexAlgebraModule.__init__(self, W, self._D._indices, super=self._D._is_super_module,
                                     graded=self._D._is_graded_module)

    @staticmethod
    def _grading_shifts(W, V, modules, currents):
        r"""
        The coordinates of the grades of the ``currents`` (vectors of
        modules over ``V``) when ``W``, ``V`` and all ``modules`` have the
        same grading and every current is homogeneous; else ``None``.

        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras.module_twists import SectorTwistedModule
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4,
            ....:                horizontal_grading='lattice')
            sage: Mh = V.simple_module([1/2]); v = Mh.monomial(((), (-1/2,)))
            sage: SectorTwistedModule._grading_shifts(V, V, [Mh, V.simple_module([0])], [v])
            [(-2,)]
        """
        gr = modules[0]._mgrading
        if gr is None or any(M._mgrading is not gr for M in modules):
            return None
        if any(v.parent()._mgrading is not gr for v in currents):
            return None
        if W is not V and (W._grading is None or V._grading is None
                           or W._grading['group'] is not V._grading['group']):
            return None
        out = []
        for v in currents:
            gs = {v.parent()._grade_key(k) for k in v.support()}
            if len(gs) != 1:
                return None
            out.append(gs.pop())
        return out

    def sectors(self):
        r"""
        The sectors ``(M_0, ..., M_r)``: the ``V``-modules whose direct sum
        is the space of ``self`` (key ``(i, m)``: the key ``m`` of ``M_i``).

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir).sectors()
            (Module V_(lambda+L), lambda = (1/2), over ..., Module V_(lambda+L), lambda = (0), over ...)
        """
        return self._sectors

    def _lift_element(self, a):
        r"""
        The element ``a`` of ``W`` as an element of ``V``.

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir); P._lift_element(Vir.gen(0)) == V.conformal_vector()
            True
        """
        return a if self._W is self._V else self._W.lift(a)

    def _lift(self, a):
        r"""
        The basis key ``a`` of ``W`` as a raw dict over ``V``'s keys.

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: P._lift((((0, 0), (0, 0)), (0,)))
            {(((0, 0), (0, 0)), (0,)): 1}
        """
        d = self._lift_memo.get(a)
        if d is None:
            d = self._lift_memo[a] = dict(self._lift_element(self._W.monomial(a)).monomial_coefficients())
        return d

    def _modes(self, letters, wa):
        r"""
        The mode tuples ``(k_1, ..., k_r)`` (``k_i >= 1``, outermost letter
        first) of the chain ``letters`` (pairs ``(current, h)``, ``h`` a
        lower bound of the weights of the module of the state made by the
        letter) on states of weight at most ``wa``: the state
        ``c_(k) y`` has weight ``wt(c) + wt(y) - k - 1 >= h``.

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: P._modes((('v', -1/8),), 2)
            [(1,), (2,)]
        """
        def rec(idx, w):
            name, h = letters[idx]
            wc = self._currents[name][1]
            out = []
            for k in range(1, ZZ((wc + w - 1 - h).floor()) + 1):
                if idx == 0:
                    out.append((k,))
                else:
                    out.extend(r + (k,) for r in rec(idx - 1, wc + w - k - 1))
            return out
        return rec(len(letters) - 1, QQ(wa))

    def _state_weight(self, dV):
        r"""
        The largest conformal weight of the keys of the raw dict ``dV``
        over ``V``.

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: P._state_weight(dict(V.conformal_vector().monomial_coefficients()))
            2
        """
        V = self._V
        data = V._weight_data()
        return max(QQ(V._weight_key(b, data)) for b in dV)

    def _twisted_raw(self, dV, n, s, xd):
        r"""
        The terms of ``a_(n) x`` beyond the action of ``V``, for ``a`` the
        raw dict ``dV`` over ``V`` and ``x`` the raw dict ``xd`` over the
        sector ``s``: ``{(j, key): coeff}``.

        Each term is ``c S(w)_(n-d) x`` for a state ``w = c_1_(k_1) ...
        c_r_(k_r) a`` made by the currents (``S`` the intertwining operator
        of ``w``'s module).  The states are not formed: by the Jacobi
        identity of the intertwining operators (the iterate formula)::

            (c_(k) y)_(m) x = Σ_{t=0}^{k} (-1)^t C(k, t) (c_(k-t) y_(m+t) x
                                                    - (-1)^k y_(k+m-t) c_(t) x),

        applied letter by letter, so that only the action of ``V`` and the
        modes of the currents act, on vectors of the sectors (the vectors
        are memoized within the call).

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: P._twisted_raw(dict(V.conformal_vector().monomial_coefficients()), 1, 0, {((), (1/2,)): 1})
            {(1, ((), (0,))): 1}
        """
        if not dV or not xd:
            return {}
        memo = {}
        sectors = self._sectors
        cur, ops = self._currents, self._cur_ops

        def vec(tag):
            r = memo.get(tag)
            if r is not None:
                return r
            if not tag:
                r = (s, xd)
            elif tag[0] == 'c':
                _, name, j, sub = tag
                ss, d = vec(sub)
                if not d:
                    r = (None, {})
                else:
                    I, tt = ops[name][ss]
                    r = (tt, I._product_raw(cur[name][0], j, d))
            else:
                _, names, ks, mode, sub = tag
                ss, d = vec(sub)
                if not d:
                    r = (None, {})
                elif not names:
                    r = (ss, sectors[ss]._action_raw(dV, mode, d))
                else:
                    c, k, rn, rk = names[0], ks[0], names[1:], ks[1:]
                    acc, tt = {}, None
                    for t in range(k + 1):
                        bt = (-1) ** t * binomial(k, t)
                        for tg, sg in ((('c', c, k - t, ('a', rn, rk, mode + t, sub)), bt),
                                       (('a', rn, rk, mode + k - t, ('c', c, t, sub)), -(-1) ** k * bt)):
                            t1, d1 = vec(tg)
                            if d1:
                                tt = t1
                                _add(acc, d1, sg)
                    r = (tt, acc)
            memo[tag] = r
            return r

        wa = self._state_weight(dV)
        out = {}
        for i, j, letters, coef, dshift, sops, S in self._chains:
            if i != s:
                continue
            names = tuple(name for name, h in letters)
            for ks in self._modes(letters, wa):
                c = coef(ks)
                if not c:
                    continue
                tt, d = vec(('a', names, ks, n - dshift(ks), ()))
                if d:
                    _add(out, {(tt, k): y for k, y in d.items()}, c)
        return out

    _ITERATE_MIN = 256

    def _terms(self, b):
        r"""
        The terms of the basis key ``b`` of ``V`` by source sector: ``{i:
        [(j, c, d, w, S)]}``, ``w`` the raw dict of a state ``c_1_(k_1) ...
        c_r_(k_r) b`` (formed by the chains' operators; memoized).

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: [(i, j, c, d, w) for i, l in P._terms((((0, 0), (0, 0)), (0,))).items() for j, c, d, w, S in l]
            [(0, 1, 1, 1, {((), (-1/2,)): 4})]
        """
        out = self._terms_memo.get(b)
        if out is not None:
            return out
        out = {}
        one = self._one_R
        for i, j, letters, coef, dshift, sops, S in self._chains:
            states = [((), {b: one})]
            for (name, h), op in zip(reversed(letters), reversed(sops)):
                cd = self._currents[name][0]
                states = [((k,) + ks, w) for ks, y in states for k, w in _positive_products(op, cd, y)]
            for ks, w in states:
                c = coef(ks)
                if c and w:
                    out.setdefault(i, []).append((j, c, dshift(ks), w, S))
        self._terms_memo[b] = out
        return out

    def _sums(self):
        r"""
        The C++ memoized sums of the terms (``BilinearSums_`` of the
        compiled ``_linear_algebra_engine``) with the key ids, or ``None``
        (no compiled engine, or a base ring other than ``QQ``).

        TESTS::

            sage: import vertex_algebras as va
            sage: from vertex_algebras._keyed_spans import _frac_engine
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: (P._sums() is not None) == (_frac_engine() is not None), P._sums() is P._sums()
            (True, True)
        """
        st = self.__dict__.get('_sums_state')
        if st is None:
            from ._keyed_spans import _frac_engine
            mod = _frac_engine()
            if mod is None or self.base_ring() is not QQ:
                st = False
            else:
                # E, the key ids and keys by id, the operators by id
                st = (mod.BilinearSums_(), {}, [], {}, [])
            self._sums_state = st
        return st or None

    def _terms_raw(self, dV, n, s, xd):
        r"""
        :meth:`_twisted_raw` by the formed states of :meth:`_terms`: one
        call of the C++ sums (:meth:`_sums`; the terms of each key of
        ``V`` and the products of keys registered as they are first
        needed), else :meth:`_terms_raw_py`.

        TESTS:

        The C++ sums and Python agree, for the double screening twists of
        ``W(2,3)``'s lattice on a few vectors and modes::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[12]])).J(0)
            sage: L = va.Lattice(QQ, matrix([[12]]), conformal_vector=J.no(J)/24 + J.derivative()/12)
            sage: Vir = L.subalgebra([L.conformal_vector()])
            sage: v1 = L.simple_module([-1/3]).monomial(((), (-1/3,)))
            sage: v2 = L.simple_module([1/2]).monomial(((), (1/2,)))
            sage: P = L.simple_module([0]).double_screening_twist(v1, v2, Vir)
            sage: T = dict(L.conformal_vector().monomial_coefficients())
            sage: xs = [{k: 1} for w in range(3) for k in P.weight_space(w).basis_keys()]
            sage: all(P._terms_raw(T, k, s, {m: c for (i, m), c in x.items()}) ==
            ....:     P._terms_raw_py(T, k, s, {m: c for (i, m), c in x.items()})
            ....:     for x in xs for s in {i for (i, m) in x} for k in range(-1, 3))
            True
        """
        if self._sums() is None:
            return self._terms_raw_py(dV, n, s, xd)
        return self._terms_raw_many([(dV, n, s, xd)])[0]

    def _terms_raw_many(self, jobs):
        r"""
        :meth:`_terms_raw` for many ``(dV, n, s, xd)`` at once: the C++
        sums of all jobs in one call (in the session's threads,
        :class:`~vertex_algebras.vertex_algebra.VertexAlgebraParallelism`),
        then the missing terms and the missing products of all of them in
        one batch (per intertwining operator: one threaded engine call),
        repeated until every job is done.  Needs the C++ sums
        (:meth:`_sums`).

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[12]])).J(0)
            sage: L = va.Lattice(QQ, matrix([[12]]), conformal_vector=J.no(J)/24 + J.derivative()/12)
            sage: Vir = L.subalgebra([L.conformal_vector()])
            sage: v1 = L.simple_module([-1/3]).monomial(((), (-1/3,)))
            sage: v2 = L.simple_module([1/2]).monomial(((), (1/2,)))
            sage: P = L.simple_module([0]).double_screening_twist(v1, v2, Vir)
            sage: T = dict(L.conformal_vector().monomial_coefficients())
            sage: jobs = [(T, k, i, {m: 1}) for w in range(3) for (i, m) in P.weight_space(w).basis_keys()
            ....:         for k in range(-1, 3)]
            sage: P._sums() is None or P._terms_raw_many(jobs) == [P._terms_raw_py(*j) for j in jobs]
            True

        With two threads, the same (also the order of each dict)::

            sage: from vertex_algebras.vertex_algebra import VertexAlgebraParallelism
            sage: P2 = L.simple_module([0]).double_screening_twist(v1, v2, Vir)
            sage: P2 is P
            True
            sage: if P._sums() is not None:
            ....:     r1 = P._terms_raw_many(jobs); VertexAlgebraParallelism().set(2)
            ....:     r2 = P._terms_raw_many(jobs); VertexAlgebraParallelism().reset()
            ....:     assert r1 == r2 and all(list(x) == list(y) for x, y in zip(r1, r2))
        """
        E, ids, keyof, opid, ops = self._sums()

        def kid(k):
            i = ids.get(k)
            if i is None:
                i = ids[k] = len(keyof)
                keyof.append(k)
            return i

        def conv(d):
            out = []
            for k, c in d.items():
                c = QQ(c)
                out.append((kid(k), int(c.numerator()), int(c.denominator())))
            return out

        from .vertex_algebra import _nproc
        nthreads = _nproc()
        aid, dVs = {}, []                   # each dV converted once
        keep = []                           # the dicts behind the ids
        calls = []
        for dV, n, s, xd in jobs:
            a = aid.get(id(dV))
            if a is None:
                a = aid[id(dV)] = len(dVs)
                dVs.append(conv(dV))
                keep.append(dV)
            n = QQ(n)
            calls.append((a, int(n.numerator()), int(n.denominator()), s, conv(xd)))
        res = [None] * len(jobs)
        todo = list(range(len(jobs)))
        while todo:
            out, terms, prods = E.act_many(dVs, [calls[q] for q in todo], nthreads)
            again = []
            for q, r in zip(todo, out):
                if r is None:
                    again.append(q)
                else:
                    res[q] = r
            if again and not terms and not prods:
                raise RuntimeError('the twisted sums made no progress')
            for b, s in terms:
                ts = []
                for j, c, d, w, S in self._terms(keyof[b]).get(s, ()):
                    c = QQ(c)
                    if d not in ZZ:
                        raise ValueError('a shift {} of a term is not an integer'.format(d))
                    o = opid.get(S)
                    if o is None:
                        o = opid[S] = len(ops)
                        ops.append(S)
                    ts.append((j, int(c.numerator()), int(c.denominator()), int(d), o, conv(w)))
                E.set_terms(b, s, ts)
            byop = {}
            for t in prods:
                byop.setdefault(t[0], []).append(t)
            for o, ts in byop.items():
                out = ops[o]._product_keys_many([(keyof[w], QQ((mn, md)), keyof[u])
                                                 for _, mn, md, w, u in ts])
                for (_, mn, md, w, u), x in zip(ts, out):
                    E.set_product(o, mn, md, w, u, conv(x))
            todo = again
        return [{(j, keyof[k]): QQ((cn, cd)) for j, k, cn, cd in r} for r in res]

    def _terms_raw_py(self, dV, n, s, xd):
        r"""
        :meth:`_twisted_raw` by the formed states of :meth:`_terms`, in
        Python (the products cached by the intertwining operators).

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: T = dict(V.conformal_vector().monomial_coefficients()); x = {((), (1/2,)): 1}
            sage: P._terms_raw_py(T, 1, 0, x) == P._twisted_raw(T, 1, 0, x) == P._terms_raw(T, 1, 0, x)
            True
        """
        out = {}
        for b, cb in dV.items():
            for j, c, d, w, S in self._terms(b).get(s, ()):
                r = S._product_raw(w, n - d, xd)
                if r:
                    _add(out, {(j, k): y for k, y in r.items()}, cb * c)
        return out

    def _action_on(self, dV, n, dM):
        r"""
        ``a_(n) m`` for raw dicts ``dV`` over ``V`` and ``dM`` over
        ``self``: the action of ``V`` on each sector (whole sums at once,
        e.g. by the sectors' engines, not cached per key) plus
        :meth:`_twisted_raw`.

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: sorted(P._action_on(dict(V.conformal_vector().monomial_coefficients()), 1, {(0, ((), (1/2,))): 2}).items())
            [((1, ((), (0,))), 2)]
        """
        out = {}
        by_sector = {}
        for m, cm in dM.items():
            by_sector.setdefault(m[0], {})[m[1]] = cm
        twist = self._twisted_raw if len(dV) > self._ITERATE_MIN else self._terms_raw
        for s, xd in by_sector.items():
            _add(out, {(s, k): c for k, c in self._sectors[s]._action_raw(dV, n, xd).items()}, 1)
            _add(out, twist(dV, n, s, xd), 1)
        return out

    def _action_key(self, a, n, m):
        r"""
        ``a_(n) m`` for basis keys (see :meth:`_action_on`).

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: sorted(P._action_key((((0, 0), (0, 0)), (0,)), 1, (0, ((), (1/2,)))).items())
            [((0, ((), (1/2,))), 4), ((1, ((), (0,))), 4)]
            sage: Vir.gen(0).nproduct(P.monomial((0, ((), (1/2,)))), 1)
            [1] |0>
        """
        return self._action_on(self._lift(a), n, {m: self._one_R})

    def _action_raw(self, dA, n, dM):
        r"""
        ``A_(n) M`` for raw dicts over ``W`` and ``self``: a small element
        (its lift to ``V`` of at most ``_ITERATE_MIN`` monomials) key by key
        through the cached :meth:`_action_key`, a large one (e.g. a
        composite state of ``W``) at once, lifted to ``V`` (the iterate
        formula of :meth:`_twisted_raw` then runs once for the whole sum).
        Both give the same results (here the iterate path forced by
        ``_ITERATE_MIN = 0``).

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: from vertex_algebras.vertex_algebra_module import VertexAlgebraModule
            sage: T = Vir.gen(0); dA = dict((T.nproduct(T, -1)).monomial_coefficients())
            sage: x = {(0, ((), (1/2,))): 1}
            sage: r = VertexAlgebraModule._action_raw(P, dA, 3, x)
            sage: P._ITERATE_MIN = 0; P._action_raw(dA, 3, x) == r
            True
            sage: del P._ITERATE_MIN; P._action_raw(dA, 3, x) == r
            True
        """
        dV = {}
        for a, ca in dA.items():
            _add(dV, self._lift(a), ca)
        if len(dV) <= self._ITERATE_MIN:
            return VertexAlgebraModule._action_raw(self, dA, n, dM)
        return self._action_on(dV, n, dM)

    def _action_raw_batch(self, els, vecs, tasks):
        r"""
        ``[els[e]_(n) vecs[v] for (e, n, v) in tasks]`` (raw dicts over
        ``W`` and ``self``) at once: each element lifted to ``V`` as a
        whole, the action of ``V`` on the sectors by their batches, and
        the twisted terms by :meth:`_terms_raw_many` (the products of all
        tasks in one threaded batch); a lift of more than
        ``_ITERATE_MIN`` monomials by :meth:`_action_on`.  ``None``
        without the C++ sums.

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[12]])).J(0)
            sage: L = va.Lattice(QQ, matrix([[12]]), conformal_vector=J.no(J)/24 + J.derivative()/12)
            sage: Vir = L.subalgebra([L.conformal_vector()])
            sage: v1 = L.simple_module([-1/3]).monomial(((), (-1/3,)))
            sage: v2 = L.simple_module([1/2]).monomial(((), (1/2,)))
            sage: P = L.simple_module([0]).double_screening_twist(v1, v2, Vir)
            sage: T = Vir.gen(0); els = [dict(T.monomial_coefficients()), dict(T.nproduct(T, -1).monomial_coefficients())]
            sage: vecs = [{k: 1} for w in range(3) for k in P.weight_space(w).basis_keys()] + [{}]
            sage: tasks = [(e, n, v) for e in range(2) for n in range(-1, 4) for v in range(len(vecs))]
            sage: r = P._action_raw_batch(els, vecs, tasks)
            sage: r is None or r == [P._action_raw(els[e], n, vecs[v]) for e, n, v in tasks]
            True
        """
        if self._sums() is None:
            return None
        dVs = []
        for el in els:
            dV = {}
            for a, ca in el.items():
                _add(dV, self._lift(a), ca)
            dVs.append(dV)
        secs = {}                    # per sector: the parts and the jobs
        plan = []
        for e, n, v in tasks:
            dV = dVs[e]
            if len(dV) > self._ITERATE_MIN:
                plan.append(self._action_on(dV, n, vecs[v]))
                continue
            by_sector = {}
            for m, cm in vecs[v].items():
                by_sector.setdefault(m[0], {})[m[1]] = cm
            parts = []
            for s, xd in by_sector.items():
                sec = secs.setdefault(s, ([], []))
                parts.append((s, len(sec[0])))
                sec[0].append((e, n, xd))
            plan.append(parts)
        acted = {}
        for s, (jobs, _) in secs.items():
            S = self._sectors[s]
            r = S._action_raw_batch(dVs, [xd for _, _, xd in jobs],
                                    [(e, n, k) for k, (e, n, _) in enumerate(jobs)]) if jobs else []
            if r is None:
                r = [S._action_raw(dVs[e], n, xd) for e, n, xd in jobs]
            tw = self._terms_raw_many([(dVs[e], n, s, xd) for e, n, xd in jobs])
            acted[s] = (r, tw)
        out = []
        for x in plan:
            if isinstance(x, dict):
                out.append(x)
                continue
            o = {}
            for s, k in x:
                r, tw = acted[s]
                _add(o, {(s, key): c for key, c in r[k].items()}, 1)
                _add(o, tw[k], 1)
            out.append(o)
        return out

    def _nmax_key(self, a, m):
        r"""
        An upper bound of the ``n`` with ``a_(n) m != 0``: the weight of
        ``a_(n) m`` is at least the lowest weight of the sectors.

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: T = (((0, 0), (0, 0)), (0,))
            sage: P._nmax_key(T, (0, ((), (1/2,)))), P._nmax_key(T, (1, ((), (0,))))
            (1, 1)
        """
        w = self._state_weight(self._lift(a)) + self._D._weight_key(m) - 1 - self._lowest_weight()
        return ZZ(QQ(w).floor())

    def _parity_key(self, m):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)._parity_key((1, ((), (0,))))
            0
        """
        return self._D._parity_key(m)

    def _repr_term(self, m):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)._repr_term((1, ((), (0,))))
            '[1] |0>'
        """
        return self._D._repr_term(m)

    def _weight_key(self, m):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)._weight_key((0, ((), (-1/2,))))
            1
        """
        return self._D._weight_key(m)

    def _key_order(self, m):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: P._key_order((0, ((), (1/2,)))) < P._key_order((1, ((), (0,))))
            True
        """
        return self._D._key_order(m)

    def _l0_grading(self):
        r"""
        False: ``L_0`` has Jordan blocks in general.

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)._l0_grading()
            False
        """
        return False

    def _sector_grade(self, i, G):
        r"""
        The coordinates of the grade ``G`` (coordinates) of ``self`` in the
        sector ``i``: ``G`` minus the shift of the sector.

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4,
            ....:                horizontal_grading='lattice')
            sage: Vir = V.subalgebra([V.conformal_vector()], horizontal_grading='ambient'); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: G = P._sector_grade(0, (0,)); G, P._mgrading.B.element(G)
            ((2,), (1/2))
        """
        B = self._mgrading.B
        return B.add(G, B.coords(-B.element(self._shifts[i])))

    def _weight_bounds(self, G):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)._weight_bounds(None)
            (-1/8, 1)
        """
        if G is None or self._shifts is None:
            return self._D._weight_bounds(None)
        lbs, Ds = [], []
        for i, M in enumerate(self._sectors):
            lb, D = M._weight_bounds(self._sector_grade(i, G))
            if lb is None:
                return None, D
            lbs.append(lb)
            Ds.append(D)
        lbs = [lb for lb in lbs if lb != Infinity]
        return (min(lbs) if lbs else Infinity), int(lcm(Ds))

    def _weight_base(self):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)._weight_base()
            -1/8
        """
        return self._D._weight_base()

    def _lowest_weight(self):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)._lowest_weight()
            -1/8
        """
        return self._D._lowest_weight()

    def _grade_key(self, m):
        r"""
        The grade (coordinates) of the key ``m = (i, x)``: the grade of
        ``x`` in ``M_i`` plus the shift of the sector.

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4,
            ....:                horizontal_grading='lattice')
            sage: Vir = V.subalgebra([V.conformal_vector()], horizontal_grading='ambient'); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: P._grade_key((0, ((), (1/2,)))), P._grade_key((1, ((), (0,))))
            ((0,), (0,))
        """
        i, x = m
        return self._mgrading.B.add(self._sectors[i]._grade_key(x), self._shifts[i])

    def weight_space(self, weight, horizontal_grade=None):
        r"""
        The span of the basis vectors of conformal weight ``weight`` (a
        generalized ``L_0``-eigenvalue) and, if given, grade
        ``horizontal_grade``.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: P.weight_space(1).basis()
            [[0] e^(-1/2), [0] :J0 e^(1/2):, [1] e^(1), [1] J0]
        """
        from .weight_spaces import WeightSpace, _KeyEnumeration
        keys = []
        G = None if horizontal_grade is None else self._grade_coords(horizontal_grade)
        B = None if G is None else self._mgrading.B
        for i, M in enumerate(self._sectors):
            g = None if G is None else B.element(self._sector_grade(i, G))
            try:
                S = M.weight_space(weight, g)
            except (TypeError, ValueError):
                continue
            keys.extend((i, k) for k in S.basis_keys())
        return WeightSpace(self, weight, horizontal_grade, _KeyEnumeration(True, factory=lambda: iter(keys)))

    def some_elements(self):
        r"""
        Some vectors: those of the sectors (at most three each).

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir).some_elements()
            [[0] e^(1/2), ...]
        """
        out = []
        for i, M in enumerate(self._sectors):
            for x in M.some_elements()[:3]:
                if not x.is_zero():
                    out.append(self._from_dict({(i, k): c for k, c in x.monomial_coefficients().items()}))
        return out


class ScreeningTwistedModule(SectorTwistedModule):
    r"""
    The screening twist of a module (Adamović–Milas [AM2009]_, Theorem 2.1;
    Nagatomo–Tsuchiya [NT2011]_, §4): a module, in general logarithmic, of a
    vertex subalgebra ``W`` in the kernel of a screening operator.

    Let ``v`` be an even vector of weight 1 of a ``V``-module ``M_scr``,
    primary for the conformal vector ``T`` of ``V``, ``W ⊂ V`` a subalgebra
    with ``v_(0) a = 0`` for ``a ∈ W`` (``v_(k) a`` from the transpose of
    the action of ``V`` on ``M_scr``: the products of the extension ``V ⊕
    M_scr`` with ``M_scr · M_scr = 0``), and ``S`` an intertwining operator
    of type ``(M_tgt; M_scr, M_src)`` with integral powers of ``z``.  On
    ``M_src ⊕ M_tgt``, ``W`` acts by Li's ``Δ``-operator ([Li1997]_) ``Y(Δ(v,
    z) a, z)``, ``Δ(v, z) = exp(Σ_{k >= 1} v_(k) / (-k) (-z)^{-k})``, which
    truncates at first order since ``v`` sends ``M_tgt`` to zero::

        a_(n) m = a_(n) m + Σ_{k >= 1} (-1)^{k+1}/k S(v_(k) a)_(n-k) m   (m ∈ M_src),
        a_(n) m = a_(n) m                                              (m ∈ M_tgt).

    ``M_tgt`` is a submodule, the quotient is ``M_src`` restricted to
    ``W``, and the new ``L_0 = T_(1)`` is ``L_0 + S(v)_(0)``: not
    diagonalisable when the screening ``S(v)_(0): M_src -> M_tgt`` is
    nonzero.  The conformal weights (generalized ``L_0``-eigenvalues) are
    those of ``M_src ⊕ M_tgt``.  When ``M_src``, ``M_tgt`` and ``M_scr``
    have the same grading group and ``v`` is homogeneous of grade ``g``, the
    module is graded with the grades of ``M_src`` shifted by ``g`` (the
    screening term changes the grade of ``M_src``'s vectors by ``g``).

    INPUT:

    - ``M`` -- the ``V``-module ``M_src``
    - ``v`` -- the screening current, a vector of a ``V``-module ``M_scr``
    - ``W`` -- (default: ``V``) a vertex subalgebra of ``V`` (or ``V``
      itself) whose generators are killed by ``v_(0)``
    - ``intertwining_operator`` -- (default: ``V.intertwining_operator(
      M_scr, M_src)``, e.g. for lattice vertex algebras) the operator ``S``

    EXAMPLES:

    The projective cover of the vacuum module of the triplet algebra
    ``W(2)`` at ``c = -2`` (Gaberdiel–Kausch's ``R_0``, [GK1996]_; [AM2009]_,
    Theorem 5.1: ``P^+_{p-1}``).  ``V_L``, ``L = Zα``, ``α^2 = 4``
    (coordinates in the basis ``α``), ``W(2) = Ker e^{-α/2}_(0)`` generated
    by ``T`` and ``F = e^{-α}``, ``H = QF``, ``E = Q^2 F`` (``Q =
    e^α_(0)``); the twist of ``V_{α/2+L}`` by ``e^{-α/2}``::

        sage: import vertex_algebras as va
        sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
        sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4,
        ....:                horizontal_grading='lattice')
        sage: Q = lambda x: V.e([1]).nproduct(x, 0)
        sage: F = V.e([-1]); H = Q(F); E = Q(H)
        sage: W2 = V.subalgebra([V.conformal_vector(), E, H, F], names=['T', 'E', 'H', 'F'],
        ....:                   conformal_vector='ambient', horizontal_grading='ambient')
        sage: Mh = V.simple_module([1/2]); v = Mh.monomial(((), (-1/2,)))
        sage: P = Mh.screening_twist(v, W2); P
        Screening twist of Module V_(lambda+L), lambda = (1/2), ... by e^(-1/2) over Vertex subalgebra ...
        sage: [P.weight_space(d).dimension() for d in range(7)]
        [2, 4, 6, 12, 18, 28, 44]

    The top is a Jordan block of ``L_0``; the vacuum generates the socle
    ``W(2)``, and ``e^{α/2}`` the whole module::

        sage: T = W2.gen('T'); top = P.weight_space(0).basis(); top
        [[0] e^(1/2), [1] |0>]
        sage: [T.nproduct(u, 1) for u in top]
        [[1] |0>, 0]
        sage: soc = P.submodule([top[1]]); [soc.weight_space(d).dimension() for d in range(7)]
        [1, 0, 1, 4, 5, 8, 10]
        sage: [W2.weight_space(d).dimension() for d in range(7)]
        [1, 0, 1, 4, 5, 8, 10]
        sage: N = P.submodule([top[0]]); [N.weight_space(d).dimension() for d in range(7)]
        [2, 4, 6, 12, 18, 28, 44]
        sage: TestSuite(P).run()

    The grading: ``e^{α/2}`` and ``|0>`` (a Jordan block) have the same
    grade, the lattice charge minus that of ``e^{-α/2}`` on ``V_{α/2+L}``::

        sage: [P.horizontal_grade(u) for u in top]
        [(0), (0)]
        sage: [P.weight_space(1, horizontal_grade=(g,)).dimension() for g in (-1, 0, 1)]
        [1, 2, 1]
        sage: sum(P.character(6, horizontal_grade=(g,)) for g in range(-4, 5)) == P.character(6)
        True

    TESTS:

    The triplet algebra ``W(3)`` (``c = -7``, ``α^2 = 6``): the screening
    current ``e^{-α/3}`` lies in a module, not in ``V_L``, and the top of
    the twist of ``V_{α/2+L}`` is a Jordan block of ``L_0`` of eigenvalue
    ``-1/4`` ([AM2009]_, Theorem 5.1: ``P^+_{p-1}``), generated by
    ``e^{α/2}``::

        sage: J = va.Lattice(QQ, matrix([[6]])).J(0)
        sage: V3 = va.Lattice(QQ, matrix([[6]]), conformal_vector=J.no(J)/12 + J.derivative()/3)
        sage: Q3 = lambda x: V3.e([1]).nproduct(x, 0)
        sage: F3 = V3.e([-1]); H3 = Q3(F3); E3 = Q3(H3)
        sage: W3 = V3.subalgebra([V3.conformal_vector(), E3, H3, F3], names=['T', 'E', 'H', 'F'],
        ....:                    conformal_vector='ambient')
        sage: v3 = V3.simple_module([-1/3]).monomial(((), (-1/3,)))
        sage: P3 = V3.simple_module([1/2]).screening_twist(v3, W3)
        sage: top = P3.weight_space(-1/4).basis(); top
        [[0] e^(1/2), [1] e^(1/6)]
        sage: [W3.gen('T').nproduct(u, 1) for u in top]
        [-1/4*[0] e^(1/2) + [1] e^(1/6), -1/4*[1] e^(1/6)]
        sage: N = P3.submodule([top[0]])  # long time
        sage: [N.weight_space(-1/4 + d).dimension() for d in range(5)] == [P3.weight_space(-1/4 + d).dimension() for d in range(5)]  # long time
        True

    Refusals: a current that is not a weight-1 primary, a subalgebra not in
    the kernel of the screening, and a screening that is not integral on
    the source::

        sage: Mh.screening_twist(Mh.monomial(((), (1/2,))), W2)
        Traceback (most recent call last):
        ...
        ValueError: the screening current must be a primary vector of weight 1
        sage: Mh.screening_twist(v, V)
        Traceback (most recent call last):
        ...
        ValueError: the generator ... of V is not in the kernel of the screening v_(0)
        sage: M4 = V.simple_module([1/4]); M4.screening_twist(v, W2)
        Traceback (most recent call last):
        ...
        ValueError: the intertwining operator must have integral powers of z
    """

    def __init__(self, M, v, W=None, intertwining_operator=None):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), V.subalgebra([V.conformal_vector()]))
            sage: P.source_module() is Mh, P.target_module() is V.simple_module([0]), P.screening_current()
            (True, True, e^(-1/2))
        """
        V = M.vertex_algebra()
        Mscr = _screening_checks(V, v)
        W = _check_subalgebra(W, V)
        S = intertwining_operator
        if S is None:
            S = _integral_intertwiner(V, Mscr, M)
        M1, M2, Mtgt = S.modules()
        if M1 is not Mscr or M2 is not M:
            raise ValueError('the intertwining operator must be of type (M_tgt; M_scr, M_src)')
        if S.offset() != 0:
            raise ValueError('the intertwining operator must have integral powers of z')
        self._v = v
        self._vd = dict(v.monomial_coefficients())
        self._S = S
        R = _current_operator(Mscr)
        for name, g in zip(W.variable_names(), W.gens()):
            gd = dict((g if W is V else W.lift(g)).monomial_coefficients())
            if R._product_raw(self._vd, 0, gd):
                raise ValueError('the generator {} of {} is not in the kernel of the screening v_(0)'
                                 .format(name, 'V' if W is V else W))
        sh = self._grading_shifts(W, V, [M, Mtgt], [v])
        shifts = None if sh is None else (sh[0], tuple(0 * x for x in sh[0]))
        self._currents = {'v': (self._vd, 1)}
        self._cur_ops = {'v': {0: (S, 1)}}
        self._chains = [(0, 1, (('v', Mscr._lowest_weight()),), lambda ks: _c(ks[0]), lambda ks: ks[0],
                         (R,), S)]
        self._init_sectors(W, (M, Mtgt), shifts)

    def _repr_(self):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            Screening twist of Module V_(lambda+L), lambda = (1/2), ... by e^(-1/2) over Vertex subalgebra ...
        """
        return 'Screening twist of {} by {} over {}'.format(self._sectors[0], self._v, self._W)

    def source_module(self):
        r"""
        The module ``M_src`` twisted (the quotient by :meth:`target_module`).

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir).source_module() is Mh
            True
        """
        return self._sectors[0]

    def target_module(self):
        r"""
        The module ``M_tgt`` of the values of the screening (a submodule,
        the sector ``[1]``).

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir).target_module()
            Module V_(lambda+L), lambda = (0), over ...
        """
        return self._sectors[1]

    def screening_current(self):
        r"""
        The screening current ``v``.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir).screening_current()
            e^(-1/2)
        """
        return self._v

    def intertwining_operator(self):
        r"""
        The intertwining operator ``S`` of type ``(M_tgt; M_scr, M_src)``.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[4]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[4]]), conformal_vector=J.no(J)/8 + J.derivative()/4)
            sage: Vir = V.subalgebra([V.conformal_vector()]); Mh = V.simple_module([1/2])
            sage: P = Mh.screening_twist(Mh.monomial(((), (-1/2,))), Vir)
            sage: P.intertwining_operator() is V.intertwining_operator(Mh, Mh)
            True
        """
        return self._S


class DoubleScreeningTwistedModule(SectorTwistedModule):
    r"""
    The double screening twist of a module (Adamović–Milas [AM2012]_,
    Theorem 6.4): a module, in general with Jordan blocks of ``L_0`` of
    rank 3, of a vertex subalgebra ``W`` in the kernel of two screening
    operators.

    Let ``v1 ∈ M_1`` and ``v2 ∈ M_2`` be even primary vectors of weight 1
    of ``V``-modules (the screening currents), ``W ⊂ V`` with ``v1_(0) a =
    v2_(0) a = 0`` for ``a ∈ W``, and ``M`` a ``V``-module.  The space is
    the sum of the four sectors ``M ⊕ M_β ⊕ M_γ ⊕ M_{β+γ}``, ``M_β`` the
    target of the intertwining operator of ``v1`` on ``M``, ``M_γ`` that of
    ``v2``, ``M_{β+γ}`` that of both (``V.intertwining_operator``; all with
    integral powers of ``z``).  First ``W`` acts by the screening twist of
    ``v1`` (:class:`ScreeningTwistedModule`) on ``M ⊕ M_β`` and on ``M_γ ⊕
    M_{β+γ}``, which gives fields ``Y~(a, z)``; then by Li's ``Δ``-operator
    of the field ``H(z) = Y(v2, z) + ν z^{-1} Y(u, z)``, ``u = v2_(N) v1``
    the most singular term of the product of the currents ([AM2012]_,
    §5)::

        Y(a, z) = Y~(a, z) + Σ_{k >= 1} (-1)^{k+1}/k z^{-k} (H_(k) Y~(a))(z),

    the products of fields ``H_(k) Y~(a)`` expanded into fields of states
    ``v2_(k) a``, ``v2_(k) v1_(i) a`` and ``u_(p) a``.  The number ``ν`` is
    determined by ``H_(0) Y~(T) = 0`` for the conformal vector ``T`` of
    ``V`` (``ν = p/(p - p')`` for ``W_{p,p'}``), and the code checks ``H_(0)
    Y~(g) = 0`` for the generators ``g`` of ``W`` ([AM2012]_, Lemma 6.3).
    The new ``L_0`` is ``L_0 + v1_(0) + v2_(0) + ν u_(-1)``, with Jordan
    blocks of rank up to 3.  The result is checked by ``TestSuite``; it
    needs the intertwining operators to satisfy the Jacobi identity among
    themselves (as those of a generalized lattice vertex algebra do).
    Grades: the lattice charge minus that of the currents, as for
    :class:`ScreeningTwistedModule`.

    INPUT:

    - ``M`` -- a ``V``-module (the sector ``[0]``)
    - ``v1``, ``v2`` -- the screening currents, vectors of ``V``-modules
    - ``W`` -- (default: ``V``) a vertex subalgebra of ``V`` in the kernel
      of both screenings
    - ``nu`` -- (default: determined as above) the number ``ν``

    EXAMPLES:

    The Virasoro algebra at ``c = 0`` in ``V_L``, ``L = Zα``, ``α^2 = 12``
    (``W_{3,2}``'s lattice; [AM2012]_, Theorem 6.5): the double twist of
    ``V_L`` by ``e^{-α/3}`` and ``e^{α/2}`` is ``V(3, 2) = V_L ⊕ V_{L-α/3}
    ⊕ V_{L+α/2} ⊕ V_{L+α/6}``, with a Jordan block of rank 3 at weight 1::

        sage: import vertex_algebras as va
        sage: J = va.Lattice(QQ, matrix([[12]])).J(0)
        sage: V = va.Lattice(QQ, matrix([[12]]), conformal_vector=J.no(J)/24 + J.derivative()/12)
        sage: Vir = V.subalgebra([V.conformal_vector()], conformal_vector='ambient')
        sage: v1 = V.simple_module([-1/3]).monomial(((), (-1/3,)))
        sage: v2 = V.simple_module([1/2]).monomial(((), (1/2,)))
        sage: P = V.simple_module([0]).double_screening_twist(v1, v2, Vir); P
        Double screening twist of Module V_(lambda+L), lambda = (0), ... by e^(-1/3) and e^(1/2) over ...
        sage: P.nu()
        3
        sage: T = Vir.gen(0); N = lambda x: T.nproduct(x, 1) - x
        sage: x = P.monomial((0, (((0, 0),), (0,)))); x, N(x), N(N(x))
        ([0] J0,
         4*[1] e^(-1/3) - 6*[2] e^(1/2) + 2/3*[3] :J0 e^(1/6):,
         4*[3] :J0 e^(1/6):)
        sage: N(N(N(x)))
        0
        sage: TestSuite(P).run()

    ([AM2012]_ find ``(L_0 - 1)^2 α(-1) = -4 α(-1) e^{α/p' - α/p}``: the sign
    depends on the normalisation of the intertwining operators.)
    """

    def __init__(self, M, v1, v2, W=None, nu=None):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[12]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[12]]), conformal_vector=J.no(J)/24 + J.derivative()/12)
            sage: Vir = V.subalgebra([V.conformal_vector()])
            sage: v1 = V.simple_module([-1/3]).monomial(((), (-1/3,)))
            sage: v2 = V.simple_module([1/2]).monomial(((), (1/2,)))
            sage: P = V.simple_module([0]).double_screening_twist(v1, v2, Vir)
            sage: P.screening_currents(), P.auxiliary_current()
            ((e^(-1/3), e^(1/2)), e^(1/6))
            sage: V.simple_module([0]).double_screening_twist(v1, v2, Vir, nu=1)
            Traceback (most recent call last):
            ...
            ValueError: H(z)_(0) does not vanish on the generator ... (wrong nu?)
            sage: V.simple_module([0]).double_screening_twist(v1, v2, V)
            Traceback (most recent call last):
            ...
            ValueError: the generator ... of V is not in the kernel of the screening v1_(0)

        The action agrees with the direct formula, the states ``v1_(i) a``,
        ``v2_(k) a``, ``v2_(k) v1_(i) a`` and ``u_(p) a`` formed and acting by
        their intertwining operators (all sectors, states of ``V`` of weight
        at most 4)::

            sage: from vertex_algebras.module_twists import _positive_products, _c, _add
            sage: from vertex_algebras.vertex_algebra_module import VertexAlgebraModule
            sage: ops = P._cur_ops; one = QQ.one()
            sage: def direct(b, n, i, x):
            ....:     bd, out = {b: one}, {}
            ....:     _add(out, P._D._action_mono(b, n, (i, x)), 1)
            ....:     terms = []
            ....:     v1b = _positive_products(P._R1, P._v1d, bd)
            ....:     terms += [(src, ops['v1'][src], _c(k), k, w) for k, w in v1b for src in (0, 2)]
            ....:     terms += [(src, ops['v2'][src], _c(k), k, w)
            ....:               for k, w in _positive_products(P._R2, P._v2d, bd) for src in (0, 1)]
            ....:     terms += [(0, ops['u'][0], _c(k) * _c(j), k + j, y) for j, w in v1b
            ....:               for k, y in _positive_products(P._Igb, P._v2d, w)]
            ....:     terms += [(0, ops['u'][0], P.nu() * (-1) ** (p + 1) * sum(one / k for k in range(1, p + 1)), p + 1, w)
            ....:               for p, w in _positive_products(P._Ru, P._ud, bd)]
            ....:     for src, (S, tgt), c, d, w in terms:
            ....:         if src == i:
            ....:             _add(out, {(tgt, k): y for k, y in S._product_raw(w, n - d, {x: one}).items()}, c)
            ....:     return out
            sage: xs = [(i, k) for i, M in enumerate(P.sectors()) for h in range(3) for k in M.weight_space(h).basis_keys()]
            sage: bs = [b for h in range(5) for b in V.weight_space(h).basis_keys()]
            sage: all(P._action_on({b: one}, n, {(i, x): one}) == direct(b, n, i, x)  # long time
            ....:     for b in bs for (i, x) in xs for n in range(-1, 5))
            True

        The same by the iterate formula (the path of large elements)::

            sage: P._ITERATE_MIN = -1
            sage: all(P._action_on({b: one}, n, {(i, x): one}) == direct(b, n, i, x)  # long time
            ....:     for b in bs for (i, x) in xs for n in range(-1, 5))
            True
            sage: del P._ITERATE_MIN
        """
        V = M.vertex_algebra()
        Mb = _screening_checks(V, v1, 'screening current v1')
        Mg = _screening_checks(V, v2, 'screening current v2')
        W = _check_subalgebra(W, V)
        Ib0 = _integral_intertwiner(V, Mb, M)
        M1 = Ib0.modules()[2]
        Ig0 = _integral_intertwiner(V, Mg, M)
        M2 = Ig0.modules()[2]
        Ib2 = _integral_intertwiner(V, Mb, M2)
        Ig1 = _integral_intertwiner(V, Mg, M1)
        M3 = Ig1.modules()[2]
        if Ib2.modules()[2] is not M3:
            raise ValueError('the two screenings lead to different modules')
        Igb = _integral_intertwiner(V, Mg, Mb)
        Mu = Igb.modules()[2]
        Iu0 = _integral_intertwiner(V, Mu, M)
        if Iu0.modules()[2] is not M3:
            raise ValueError('the product of the currents does not act into {}'.format(M3))
        self._v1, self._v2 = v1, v2
        self._v1d, self._v2d = dict(v1.monomial_coefficients()), dict(v2.monomial_coefficients())
        self._R1 = _current_operator(Mb)
        self._R2 = _current_operator(Mg)
        self._Ru = _current_operator(Mu)
        self._Igb = Igb
        # u = v2_(N) v1 for the largest N with a nonzero product (below
        # the bound of the operator; 64 steps at most)
        top = ZZ(max(Igb._nmax_key(a, b) for a in self._v2d for b in self._v1d))
        u = {}
        for N in range(top, top - 64, -1):
            u = Igb._product_raw(self._v2d, N, self._v1d)
            if u:
                break
        if not u:
            raise ValueError('the screening currents have zero product')
        self._ud = u
        self._u = Mu._from_dict(u)
        # nu from H_(0) Y~(T) = 0
        Td = dict(V.conformal_vector().monomial_coefficients())
        A, B = self._h0_parts(Td)
        if nu is None:
            nu = None
            for d, b in B.items():
                k = next(iter(b))
                nu = -A.get(d, {}).get(k, 0) / b[k]
                break
            if nu is None:
                nu = 0
        self._nu = V.base_ring()(nu)
        for name, g in [('T', V.conformal_vector())] + list(zip(W.variable_names(), W.gens())):
            gd = dict((g if (W is V or name == 'T') else W.lift(g)).monomial_coefficients())
            if self._R1._product_raw(self._v1d, 0, gd):
                raise ValueError('the generator {} of {} is not in the kernel of the screening v1_(0)'
                                 .format(name, 'V' if W is V else W))
            A, B = self._h0_parts(gd)
            for d in set(A) | set(B):
                r = dict(A.get(d, {}))
                _add(r, B.get(d, {}), self._nu)
                if r:
                    raise ValueError('H(z)_(0) does not vanish on the generator {} of {} (wrong nu?)'
                                     .format(name, 'V' if W is V else W))
        sh = self._grading_shifts(W, V, [M, M1, M2, M3, Mu], [v1, v2])
        shifts = None
        if sh is not None:
            Bg = M._mgrading.B
            shifts = (Bg.add(sh[0], sh[1]), sh[1], sh[0], tuple(0 * x for x in sh[0]))
        hb, hg, hu = Mb._lowest_weight(), Mg._lowest_weight(), Mu._lowest_weight()
        wu = max(QQ(Mu._weight_key(k)) for k in u)
        self._currents = {'v1': (self._v1d, 1), 'v2': (self._v2d, 1), 'u': (u, wu)}
        self._cur_ops = {'v1': {0: (Ib0, 1), 2: (Ib2, 3)}, 'v2': {0: (Ig0, 2), 1: (Ig1, 3)},
                         'u': {0: (Iu0, 3)}}
        one = lambda ks: _c(ks[0])
        first = lambda ks: ks[0]
        R1, R2 = self._R1, self._R2
        self._chains = [(0, 1, (('v1', hb),), one, first, (R1,), Ib0),
                        (2, 3, (('v1', hb),), one, first, (R1,), Ib2),
                        (0, 2, (('v2', hg),), one, first, (R2,), Ig0),
                        (1, 3, (('v2', hg),), one, first, (R2,), Ig1),
                        (0, 3, (('v2', hu), ('v1', hb)), lambda ks: _c(ks[0]) * _c(ks[1]), sum, (Igb, R1), Iu0)]
        if self._nu:
            nu = self._nu
            self._chains.append((0, 3, (('u', hu),),
                                 lambda ks: nu * (-1) ** (ks[0] + 1) * sum(QQ.one() / k for k in range(1, ks[0] + 1)),
                                 lambda ks: ks[0] + 1, (self._Ru,), Iu0))
        self._init_sectors(W, (M, M1, M2, M3), shifts)

    def _h0_parts(self, gd):
        r"""
        The field ``H_(0) Y~(g)`` of the raw dict ``g`` over ``V``, as
        ``(A, B)``: ``{d: state}`` for the fields ``z^{-d} Y(state)``,
        ``A`` from ``Y(v2)``, ``B`` from ``z^{-1} Y(u)`` (to be multiplied
        by ``ν``).

        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[12]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[12]]), conformal_vector=J.no(J)/24 + J.derivative()/12)
            sage: Vir = V.subalgebra([V.conformal_vector()])
            sage: v1 = V.simple_module([-1/3]).monomial(((), (-1/3,)))
            sage: v2 = V.simple_module([1/2]).monomial(((), (1/2,)))
            sage: P = V.simple_module([0]).double_screening_twist(v1, v2, Vir)
            sage: P._h0_parts(dict(V.conformal_vector().monomial_coefficients()))
            ({1: {(((0, 0),), (1/6,)): 1/2}}, {1: {(((0, 0),), (1/6,)): -1/6}})
        """
        A, B = {}, {}
        r = self._R2._product_raw(self._v2d, 0, gd)
        if r:
            A[0] = r
        for i, w in _positive_products(self._R1, self._v1d, gd):
            r = self._Igb._product_raw(self._v2d, 0, w)
            if r:
                _add(A.setdefault(i, {}), r, _c(i))
        for p, w in _positive_products(self._Ru, self._ud, gd, kmin=0):
            _add(B.setdefault(p + 1, {}), w, (-1) ** p)
        return ({d: x for d, x in A.items() if x}, {d: x for d, x in B.items() if x})

    def _repr_(self):
        r"""
        TESTS::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[12]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[12]]), conformal_vector=J.no(J)/24 + J.derivative()/12)
            sage: Vir = V.subalgebra([V.conformal_vector()])
            sage: v1 = V.simple_module([-1/3]).monomial(((), (-1/3,)))
            sage: v2 = V.simple_module([1/2]).monomial(((), (1/2,)))
            sage: V.simple_module([0]).double_screening_twist(v1, v2, Vir)
            Double screening twist of Module V_(lambda+L), lambda = (0), ... by e^(-1/3) and e^(1/2) over ...
        """
        return 'Double screening twist of {} by {} and {} over {}'.format(
            self._sectors[0], self._v1, self._v2, self._W)

    def screening_currents(self):
        r"""
        The screening currents ``(v1, v2)``.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[12]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[12]]), conformal_vector=J.no(J)/24 + J.derivative()/12)
            sage: Vir = V.subalgebra([V.conformal_vector()])
            sage: v1 = V.simple_module([-1/3]).monomial(((), (-1/3,)))
            sage: v2 = V.simple_module([1/2]).monomial(((), (1/2,)))
            sage: V.simple_module([0]).double_screening_twist(v1, v2, Vir).screening_currents()
            (e^(-1/3), e^(1/2))
        """
        return (self._v1, self._v2)

    def auxiliary_current(self):
        r"""
        The vector ``u = v2_(N) v1`` of the field ``H(z) = Y(v2, z) + ν
        z^{-1} Y(u, z)`` (``N`` the largest ``n`` with ``v2_(n) v1 != 0``).

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[12]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[12]]), conformal_vector=J.no(J)/24 + J.derivative()/12)
            sage: Vir = V.subalgebra([V.conformal_vector()])
            sage: v1 = V.simple_module([-1/3]).monomial(((), (-1/3,)))
            sage: v2 = V.simple_module([1/2]).monomial(((), (1/2,)))
            sage: V.simple_module([0]).double_screening_twist(v1, v2, Vir).auxiliary_current()
            e^(1/6)
        """
        return self._u

    def nu(self):
        r"""
        The number ``ν`` of the field ``H(z) = Y(v2, z) + ν z^{-1} Y(u, z)``.

        EXAMPLES::

            sage: import vertex_algebras as va
            sage: J = va.Lattice(QQ, matrix([[12]])).J(0)
            sage: V = va.Lattice(QQ, matrix([[12]]), conformal_vector=J.no(J)/24 + J.derivative()/12)
            sage: Vir = V.subalgebra([V.conformal_vector()])
            sage: v1 = V.simple_module([-1/3]).monomial(((), (-1/3,)))
            sage: v2 = V.simple_module([1/2]).monomial(((), (1/2,)))
            sage: V.simple_module([0]).double_screening_twist(v1, v2, Vir).nu()
            3
        """
        return self._nu


def _c(k):
    r"""
    ``(-1)^{k+1}/k``, the coefficients of ``log(1 + x)``.

    TESTS::

        sage: from vertex_algebras.module_twists import _c
        sage: [_c(k) for k in range(1, 5)]
        [1, -1/2, 1/3, -1/4]
    """
    return QQ((-1) ** (k + 1)) / k


def _check_subalgebra(W, V):
    r"""
    ``W`` (``V`` if ``None``), refused unless it is ``V`` or a vertex
    subalgebra of ``V``.

    TESTS::

        sage: import vertex_algebras as va
        sage: from vertex_algebras.module_twists import _check_subalgebra
        sage: V = va.Lattice(QQ, matrix([[4]])); _check_subalgebra(None, V) is V
        True
        sage: _check_subalgebra(va.Lattice(QQ, matrix([[2]])), V)
        Traceback (most recent call last):
        ...
        ValueError: Lattice vertex algebra ... is not a vertex subalgebra of ...
    """
    if W is None:
        return V
    if W is not V and getattr(W, 'ambient', lambda: None)() is not V:
        raise ValueError('{} is not a vertex subalgebra of {}'.format(W, V))
    return W


def _add(out, d, c):
    r"""
    ``out += c * d`` for raw dicts, dropping zeros.

    TESTS::

        sage: from vertex_algebras.module_twists import _add
        sage: out = {'a': 1}; _add(out, {'a': -1, 'b': 2}, 1); out
        {'b': 2}
    """
    for k, x in d.items():
        y = out.get(k, 0) + c * x
        if y:
            out[k] = y
        else:
            out.pop(k, None)
