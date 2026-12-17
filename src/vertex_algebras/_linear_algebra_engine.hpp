// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) Cardiff University 2026
// Sparse linear algebra over fields in C++, without Python or Sage
// arithmetic in the loops: the reduced row echelon form of a growing span
// (SparseRREF), the algorithm of the Python _Block of _keyed_spans.py
// (so the same labels, pivots and rows).  Keys are integer ids; their order
// (for the pivot choice) integer ranks set by the caller (default: the id).
// Fields:
//   QFrac  QQ(x_1, ..., x_n), FLINT fmpz_mpoly_q (canonical fractions of
//          integer polynomials); input as a fraction (numerator,
//          denominator: polynomials over QQ) or as a polynomial in
//          x_1..x_n, u_1..u_m with u_j standing for 1/p_j (the lifted ring of
//          a C++ engine, universal_vertex_algebra._LiftedKernel);
//   NFld   a number field QQ[t]/(m(t)), FLINT nf_elem; input as a polynomial
//          in t (the power-basis coordinates of the engines' 'nf' kind);
//   QFld   QQ (FLINT fmpq), ModFld GF(p), p a word-size prime (FLINT nmod):
//          the sparse phase of _Block (FieldEchelon, data num / den).
// Coefficient data are engine terms (exponents, num, den)
// (_engine_base.hpp); output fractions have integer coefficients.
#pragma once
#include "_engine_base.hpp"
#include <flint/fmpz_mpoly.h>
#include <flint/fmpz_mpoly_q.h>
#include <flint/nf.h>
#include <flint/nf_elem.h>
#include <flint/nmod.h>
#include <flint/nmod_mat.h>
#include <flint/nmod_vec.h>
#include <flint/fmpz.h>
#include <flint/ulong_extras.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace vae {

// QQ(x_1, ..., x_n), n >= 1; optional substitution u_j = 1/p_j (lifted input)
struct QFrac {
    fmpz_mpoly_ctx_t ctx;
    slong n;
    // p_j = subst[j] / subst_den[j] (integer polynomial / positive integer)
    std::vector<fmpz_mpoly_struct> subst;
    std::deque<Z> subst_den;                  // a deque: Z cannot be moved
    explicit QFrac(slong nv) : n(nv) {
        if (nv < 1) throw std::invalid_argument("a rational function field needs a variable");
        fmpz_mpoly_ctx_init(ctx, nv, ORD_LEX);
    }
    ~QFrac() {
        for (auto &p : subst) fmpz_mpoly_clear(&p, ctx);
        fmpz_mpoly_ctx_clear(ctx);
    }
    QFrac(const QFrac &) = delete;
    QFrac &operator=(const QFrac &) = delete;
    struct E {
        fmpz_mpoly_q_t v;
        const fmpz_mpoly_ctx_struct *c;
        explicit E(const QFrac &F) : c(F.ctx) { fmpz_mpoly_q_init(v, c); }
        E(const E &o) : c(o.c) { fmpz_mpoly_q_init(v, c); fmpz_mpoly_q_set(v, o.v, c); }
        E(E &&o) noexcept : c(o.c) { fmpz_mpoly_q_init(v, c); fmpz_mpoly_q_swap(v, o.v, c); }
        E &operator=(const E &o) { if (this != &o) fmpz_mpoly_q_set(v, o.v, c); return *this; }
        E &operator=(E &&o) noexcept { fmpz_mpoly_q_swap(v, o.v, c); return *this; }
        ~E() { fmpz_mpoly_q_clear(v, c); }
    };
    bool is_zero(const E &a) const { return fmpz_mpoly_q_is_zero(a.v, ctx); }
    void add(E &a, const E &b) const { fmpz_mpoly_q_add(a.v, a.v, b.v, ctx); }
    void mul(E &r, const E &a, const E &b) const { fmpz_mpoly_q_mul(r.v, a.v, b.v, ctx); }
    void neg(E &r, const E &a) const { fmpz_mpoly_q_neg(r.v, a.v, ctx); }
    void inv(E &r, const E &a) const { fmpz_mpoly_q_inv(r.v, a.v, ctx); }
    void set_si(E &a, slong s) const { fmpz_mpoly_q_set_si(a.v, s, ctx); }

    // the terms of d over the first nv variables (others must be 0 unless
    // rest is given: then rest receives them) as an integer polynomial,
    // times the common denominator den
    void poly_in(fmpz_mpoly_t p, fmpz_t den, const CoefData &d, slong nv) const {
        fmpz_mpoly_zero(p, ctx);
        fmpz_one(den);
        Z zn, m, g;
        for (const Term &t : d) {
            num_get(m.v, t.den);
            fmpz_lcm(den, den, m.v);
        }
        std::vector<ulong> e((size_t)n);
        fmpz_mpoly_t term;
        fmpz_mpoly_init(term, ctx);
        for (const Term &t : d) {
            if ((slong)t.exps.size() != nv) {
                fmpz_mpoly_clear(term, ctx);
                throw std::invalid_argument("bad exponent vector");
            }
            for (slong j = 0; j < n; j++) {
                if (t.exps[(size_t)j] < 0) {
                    fmpz_mpoly_clear(term, ctx);
                    throw std::invalid_argument("negative exponent");
                }
                e[(size_t)j] = (ulong)t.exps[(size_t)j];
            }
            num_get(zn.v, t.num);
            num_get(m.v, t.den);
            fmpz_divexact(g.v, den, m.v);
            fmpz_mul(g.v, g.v, zn.v);
            fmpz_mpoly_zero(term, ctx);
            fmpz_mpoly_set_coeff_fmpz_ui(term, g.v, e.data(), ctx);
            fmpz_mpoly_add(p, p, term, ctx);
        }
        fmpz_mpoly_clear(term, ctx);
    }
    void set_subst(const std::vector<CoefData> &ps) {
        for (auto &p : subst) fmpz_mpoly_clear(&p, ctx);
        subst.clear();
        subst_den.clear();
        for (const CoefData &d : ps) {
            subst.emplace_back();
            subst_den.emplace_back();
            fmpz_mpoly_init(&subst.back(), ctx);
            poly_in(&subst.back(), subst_den.back().v, d, n);   // p = poly / den
            if (fmpz_mpoly_is_zero(&subst.back(), ctx)) throw std::invalid_argument("zero substitution");
        }
    }
    // num / den, both polynomials over QQ in x_1..x_n
    void from_frac(E &a, const CoefData &num, const CoefData &den) const {
        Z dn, dd;
        fmpz_mpoly_t p, q;
        fmpz_mpoly_init(p, ctx);
        fmpz_mpoly_init(q, ctx);
        try {
            poly_in(p, dn.v, num, n);
            poly_in(q, dd.v, den, n);
        } catch (...) {
            fmpz_mpoly_clear(p, ctx);
            fmpz_mpoly_clear(q, ctx);
            throw;
        }
        bool bad = fmpz_mpoly_is_zero(q, ctx);
        if (!bad) {
            fmpz_mpoly_scalar_mul_fmpz(p, p, dd.v, ctx);       // (p/dn)/(q/dd) = (p dd)/(q dn)
            fmpz_mpoly_scalar_mul_fmpz(q, q, dn.v, ctx);
            fmpz_mpoly_swap(fmpz_mpoly_q_numref(a.v), p, ctx);
            fmpz_mpoly_swap(fmpz_mpoly_q_denref(a.v), q, ctx);
            fmpz_mpoly_q_canonicalise(a.v, ctx);
        }
        fmpz_mpoly_clear(p, ctx);
        fmpz_mpoly_clear(q, ctx);
        if (bad) throw std::invalid_argument("zero denominator");
    }
    // a polynomial in x_1..x_n, u_1..u_m with u_j = 1/p_j: the terms grouped
    // by their u exponents k, each group P_k / prod p_j^k_j
    void from_lifted(E &a, const CoefData &d) const {
        slong m = (slong)subst.size();
        std::map<std::vector<long>, CoefData> groups;
        for (const Term &t : d) {
            if ((slong)t.exps.size() != n + m) throw std::invalid_argument("bad lifted exponent vector");
            std::vector<long> k(t.exps.begin() + n, t.exps.end());
            Term x;
            x.exps.assign(t.exps.begin(), t.exps.begin() + n);
            x.num = t.num;
            x.den = t.den;
            groups[k].push_back(std::move(x));
        }
        fmpz_mpoly_q_set_si(a.v, 0, ctx);
        E g(*this);
        Z den;
        fmpz_mpoly_t pw;
        fmpz_mpoly_init(pw, ctx);
        for (const auto &kv : groups) {
            poly_in(fmpz_mpoly_q_numref(g.v), den.v, kv.second, n);
            fmpz_mpoly_set_fmpz(fmpz_mpoly_q_denref(g.v), den.v, ctx);
            for (slong j = 0; j < m; j++) {
                long e = kv.first[(size_t)j];
                if (e < 0) {
                    fmpz_mpoly_clear(pw, ctx);
                    throw std::invalid_argument("negative exponent");
                }
                if (!e) continue;
                // u_j^e = (den_j / poly_j)^e
                fmpz_mpoly_pow_ui(pw, &subst[(size_t)j], (ulong)e, ctx);
                fmpz_mpoly_mul(fmpz_mpoly_q_denref(g.v), fmpz_mpoly_q_denref(g.v), pw, ctx);
                Z de;
                fmpz_pow_ui(de.v, subst_den[(size_t)j].v, (ulong)e);
                fmpz_mpoly_scalar_mul_fmpz(fmpz_mpoly_q_numref(g.v), fmpz_mpoly_q_numref(g.v), de.v, ctx);
            }
            fmpz_mpoly_q_canonicalise(g.v, ctx);
            fmpz_mpoly_q_add(a.v, a.v, g.v, ctx);
        }
        fmpz_mpoly_clear(pw, ctx);
    }
    CoefData poly_out(const fmpz_mpoly_t p) const {
        CoefData d;
        Z c;
        std::vector<ulong> e((size_t)n);
        for (slong i = 0; i < fmpz_mpoly_length(p, ctx); i++) {
            fmpz_mpoly_get_term_coeff_fmpz(c.v, p, i, ctx);
            fmpz_mpoly_get_term_exp_ui(e.data(), p, i, ctx);
            Term t;
            t.exps.assign(e.begin(), e.end());
            t.num = num_of(c.v);
            t.den.small = 1;
            d.push_back(std::move(t));
        }
        return d;
    }
    std::pair<CoefData, CoefData> out(const E &a) const {
        return {poly_out(fmpz_mpoly_q_numref(a.v)), poly_out(fmpz_mpoly_q_denref(a.v))};
    }
};

// the number field QQ[t]/(m(t)), m irreducible over QQ (any leading coefficient)
struct NFld {
    nf_t nf;
    explicit NFld(const CoefData &mp) {
        fmpq_poly_t p;
        fmpq_poly_init(p);
        try {
            qpoly_from_data(p, mp);
        } catch (...) {
            fmpq_poly_clear(p);
            throw;
        }
        if (fmpq_poly_degree(p) < 1) {
            fmpq_poly_clear(p);
            throw std::invalid_argument("number field: defining polynomial of degree < 1");
        }
        nf_init(nf, p);
        fmpq_poly_clear(p);
    }
    ~NFld() { nf_clear(nf); }
    NFld(const NFld &) = delete;
    NFld &operator=(const NFld &) = delete;
    struct E {
        nf_elem_t v;
        const nf_struct *k;
        explicit E(const NFld &F) : k(F.nf) { nf_elem_init(v, k); }
        E(const E &o) : k(o.k) { nf_elem_init(v, k); nf_elem_set(v, o.v, k); }
        E(E &&o) noexcept : k(o.k) { nf_elem_init(v, k); nf_elem_swap(v, o.v, k); }
        E &operator=(const E &o) { if (this != &o) nf_elem_set(v, o.v, k); return *this; }
        E &operator=(E &&o) noexcept { nf_elem_swap(v, o.v, k); return *this; }
        ~E() { nf_elem_clear(v, k); }
    };
    bool is_zero(const E &a) const { return nf_elem_is_zero(a.v, nf); }
    void add(E &a, const E &b) const { nf_elem_add(a.v, a.v, b.v, nf); }
    void mul(E &r, const E &a, const E &b) const {
        if (&r == &a || &r == &b) {
            E t(*this);
            nf_elem_mul(t.v, a.v, b.v, nf);
            nf_elem_swap(r.v, t.v, nf);
        } else {
            nf_elem_mul(r.v, a.v, b.v, nf);
        }
    }
    void neg(E &r, const E &a) const { nf_elem_neg(r.v, a.v, nf); }
    void inv(E &r, const E &a) const { nf_elem_inv(r.v, a.v, nf); }
    void set_si(E &a, slong s) const { nf_elem_set_si(a.v, s, nf); }
    void from_poly(E &a, const CoefData &d) const {
        fmpq_poly_t p;
        fmpq_poly_init(p);
        try {
            qpoly_from_data(p, d);
        } catch (...) {
            fmpq_poly_clear(p);
            throw;
        }
        nf_elem_set_fmpq_poly(a.v, p, nf);
        fmpq_poly_clear(p);
    }
    CoefData out(const E &a) const {
        fmpq_poly_t p;
        fmpq_poly_init(p);
        nf_elem_get_fmpq_poly(p, a.v, nf);
        CoefData d = qpoly_to_data(p);
        fmpq_poly_clear(p);
        return d;
    }
};

// The reduced row echelon form of a span over a field F: rows {pivot:
// (row, combo)}, combos (rows as combinations of the inserted vectors, by
// label index) kept only if track_combos; the pivot of a new row is its
// key of largest rank.
template <class F>
class SparseRREF {
  public:
    using E = typename F::E;
    using Vec = std::unordered_map<uint32_t, E>;
    F &R;
    bool combos;
    std::vector<int64_t> rank;              // by key id
    std::unordered_map<uint32_t, std::pair<Vec, Vec>> rows;
    std::vector<uint32_t> pivot_order;      // pivots in insertion order
    uint32_t nlabels = 0;
    PollFn poll = nullptr;
    unsigned long ops = 0;

    SparseRREF(F &field, bool track_combos) : R(field), combos(track_combos) {}

    void set_rank(uint32_t key, int64_t r) {
        if (key >= rank.size()) {
            size_t old = rank.size();
            rank.resize((size_t)key + 1);
            for (size_t i = old; i < rank.size(); i++) rank[i] = (int64_t)i;
        }
        rank[key] = r;
    }
    int64_t rank_of(uint32_t key) const { return key < rank.size() ? rank[key] : (int64_t)key; }
    void tick() {
        if (poll && (++ops % 4096) == 0 && poll()) throw Interrupted();
    }
    // dst += c src (zeros dropped); poll = false: no interruption point
    void addmul(Vec &dst, const Vec &src, const E &c, bool poll_ok = true) {
        E t(R);
        for (const auto &kv : src) {
            if (poll_ok) tick();
            R.mul(t, kv.second, c);
            auto it = dst.find(kv.first);
            if (it == dst.end()) dst.emplace(kv.first, t);
            else {
                R.add(it->second, t);
                if (R.is_zero(it->second)) dst.erase(it);
            }
        }
    }
    // r reduced by the rows (no pivot keys left), t = the multipliers
    void reduce_vec(Vec &r, Vec &t) {
        std::vector<uint32_t> ps;
        for (const auto &kv : r)
            if (rows.count(kv.first)) ps.push_back(kv.first);
        E m(R);
        for (uint32_t p : ps) {
            auto it = r.find(p);
            if (it == r.end()) continue;
            E c = it->second;
            R.neg(m, c);
            addmul(r, rows.at(p).first, m);
            t.emplace(p, std::move(c));
        }
    }
    Vec combo_of(const Vec &t) {
        Vec out;
        for (const auto &kv : t) addmul(out, rows.at(kv.first).second, kv.second);
        return out;
    }
    // atomic: the new row and combo are computed first (polling may
    // interrupt), then the back-substitution updates the other rows in place
    // without interruption points (copying each updated row so that an
    // interrupt could drop the copies took 40% of the time: fusion spans)
    bool insert(Vec r) {
        Vec t;
        reduce_vec(r, t);
        return finish(std::move(r), t, nullptr);
    }
    // r reduced by the FROZEN rows (no state changed: several threads may
    // call it at once): t = the multipliers, cpart = sum t_p combo_p (with
    // combos); stop is checked now and then
    void reduce_frozen(Vec &r, Vec &cpart, const std::atomic<bool> &stop) const {
        std::vector<uint32_t> ps;
        for (const auto &kv : r)
            if (rows.count(kv.first)) ps.push_back(kv.first);
        E m(R), t(R);
        size_t n = 0;
        for (uint32_t p : ps) {
            auto it = r.find(p);
            if (it == r.end()) continue;
            if ((++n & 63) == 0 && stop.load(std::memory_order_relaxed)) throw Interrupted();
            E c = it->second;
            R.neg(m, c);
            const auto &rc = rows.at(p);
            for (const auto &kv : rc.first) {
                R.mul(t, kv.second, m);
                auto jt = r.find(kv.first);
                if (jt == r.end()) r.emplace(kv.first, t);
                else {
                    R.add(jt->second, t);
                    if (R.is_zero(jt->second)) r.erase(jt);
                }
            }
            if (combos)
                for (const auto &kv : rc.second) {
                    R.mul(t, kv.second, c);
                    auto jt = cpart.find(kv.first);
                    if (jt == cpart.end()) cpart.emplace(kv.first, t);
                    else {
                        R.add(jt->second, t);
                        if (R.is_zero(jt->second)) cpart.erase(jt);
                    }
                }
        }
    }
    // a vector reduced by the frozen rows (reduce_frozen, giving cpart): its
    // insert, as insert() of the original vector would do it now
    bool insert_reduced(Vec r, const Vec &cpart) {
        Vec t;
        reduce_vec(r, t);                 // by the rows added since
        return finish(std::move(r), t, &cpart);
    }
    // r reduced by all rows (multipliers t; cpart: the combo part of an
    // earlier reduction): record the new row, or false if r = 0
    bool finish(Vec r, const Vec &t, const Vec *cpart) {
        if (r.empty()) return false;
        uint32_t idx = nlabels;
        Vec combo;
        E one(R), m(R);
        R.set_si(one, 1);
        if (combos) {
            R.set_si(m, -1);
            addmul(combo, combo_of(t), m);
            if (cpart) addmul(combo, *cpart, m);
            auto it = combo.find(idx);
            if (it == combo.end()) combo.emplace(idx, one);
            else R.add(it->second, one);
        }
        uint32_t p = 0;
        bool first = true;
        for (const auto &kv : r)
            if (first || rank_of(kv.first) > rank_of(p)) {
                p = kv.first;
                first = false;
            }
        E inv(R);
        R.inv(inv, r.at(p));
        for (auto &kv : r) R.mul(kv.second, kv.second, inv);
        for (auto &kv : combo) R.mul(kv.second, kv.second, inv);
        for (auto &row : rows) {          // commit: no interruption points
            auto it = row.second.first.find(p);
            if (it == row.second.first.end()) continue;
            R.neg(m, it->second);
            addmul(row.second.first, r, m, false);
            if (combos) addmul(row.second.second, combo, m, false);
        }
        rows.emplace(p, std::make_pair(std::move(r), std::move(combo)));
        pivot_order.push_back(p);
        nlabels++;
        return true;
    }
    // coefficients by label index of v (reduced in place), ok = v in the span
    Vec coordinates(Vec r, bool &ok) {
        if (!combos) throw std::logic_error("coordinates need the combos");
        Vec t;
        reduce_vec(r, t);
        ok = r.empty();
        return ok ? combo_of(t) : Vec();
    }
    bool contains(Vec r) {
        Vec t;
        reduce_vec(r, t);
        return r.empty();
    }
    Vec reduce(Vec r) {
        Vec t;
        reduce_vec(r, t);
        return r;
    }
};

// the boundary: one class per field and input form, data in, data out
using FracData = std::vector<std::pair<uint32_t, std::pair<CoefData, CoefData>>>;  // (key, (num, den))
using PolyData = std::vector<std::pair<uint32_t, CoefData>>;                       // (key, lifted / t-poly)

class FracEchelon {
  public:
    QFrac F;
    SparseRREF<QFrac> S;
    std::vector<bool> done;     // flags of the last batch (also when interrupted)
    FracEchelon(slong nvars, bool combos) : F(nvars), S(F, combos) {}
    void set_subst(const std::vector<CoefData> &ps) { F.set_subst(ps); }
    void set_rank(uint32_t k, int64_t r) { S.set_rank(k, r); }
    using Vec = SparseRREF<QFrac>::Vec;
    void put(Vec &v, uint32_t k, QFrac::E &c) const {
        if (F.is_zero(c)) return;
        auto it = v.find(k);
        if (it == v.end()) v.emplace(k, std::move(c));
        else {
            F.add(it->second, c);
            if (F.is_zero(it->second)) v.erase(it);
        }
    }
    Vec in_frac(const FracData &d) const {
        Vec v;
        for (const auto &t : d) {
            QFrac::E c(F);
            F.from_frac(c, t.second.first, t.second.second);
            put(v, t.first, c);
        }
        return v;
    }
    Vec in_lifted(const PolyData &d) const {
        Vec v;
        for (const auto &t : d) {
            QFrac::E c(F);
            F.from_lifted(c, t.second);
            put(v, t.first, c);
        }
        return v;
    }
    FracData out(const Vec &v) const {
        std::vector<uint32_t> ks;
        for (const auto &kv : v) ks.push_back(kv.first);
        std::sort(ks.begin(), ks.end());
        FracData d;
        for (uint32_t k : ks) d.emplace_back(k, F.out(v.at(k)));
        return d;
    }
    std::vector<bool> insert_frac(const std::vector<FracData> &vs, PollFn pl) {
        S.poll = pl;
        done.clear();
        try {
            for (const FracData &d : vs) done.push_back(S.insert(in_frac(d)));
        } catch (...) {
            S.poll = nullptr;
            throw;              // done: the inserts committed before
        }
        S.poll = nullptr;
        return done;
    }
    std::vector<bool> insert_lifted(const std::vector<PolyData> &vs, PollFn pl) {
        S.poll = pl;
        done.clear();
        try {
            for (const PolyData &d : vs) done.push_back(S.insert(in_lifted(d)));
        } catch (...) {
            S.poll = nullptr;
            throw;              // done: the inserts committed before
        }
        S.poll = nullptr;
        return done;
    }
    bool contains_frac(const FracData &d, PollFn pl) {
        S.poll = pl;
        bool r = S.contains(in_frac(d));
        S.poll = nullptr;
        return r;
    }
    bool contains_lifted(const PolyData &d, PollFn pl) {
        S.poll = pl;
        bool r = S.contains(in_lifted(d));
        S.poll = nullptr;
        return r;
    }
    FracData reduce_frac(const FracData &d, PollFn pl) {
        S.poll = pl;
        FracData r = out(S.reduce(in_frac(d)));
        S.poll = nullptr;
        return r;
    }
    FracData coordinates_frac(const FracData &d, bool &ok, PollFn pl) {
        S.poll = pl;
        FracData r = out(S.coordinates(in_frac(d), ok));
        S.poll = nullptr;
        return r;
    }
    FracData coordinates_lifted(const PolyData &d, bool &ok, PollFn pl) {
        S.poll = pl;
        FracData r = out(S.coordinates(in_lifted(d), ok));
        S.poll = nullptr;
        return r;
    }
    std::vector<uint32_t> pivots() const { return S.pivot_order; }
    FracData row(uint32_t p) const { return out(S.rows.at(p).first); }
};

class NFEchelon {
  public:
    NFld F;
    SparseRREF<NFld> S;
    std::vector<bool> done;     // flags of the last batch (also when interrupted)
    NFEchelon(const CoefData &minpoly, bool combos) : F(minpoly), S(F, combos) {}
    void set_rank(uint32_t k, int64_t r) { S.set_rank(k, r); }
    using Vec = SparseRREF<NFld>::Vec;
    Vec in(const PolyData &d) const {
        Vec v;
        for (const auto &t : d) {
            NFld::E c(F);
            F.from_poly(c, t.second);
            if (F.is_zero(c)) continue;
            auto it = v.find(t.first);
            if (it == v.end()) v.emplace(t.first, std::move(c));
            else {
                F.add(it->second, c);
                if (F.is_zero(it->second)) v.erase(it);
            }
        }
        return v;
    }
    PolyData out(const Vec &v) const {
        std::vector<uint32_t> ks;
        for (const auto &kv : v) ks.push_back(kv.first);
        std::sort(ks.begin(), ks.end());
        PolyData d;
        for (uint32_t k : ks) d.emplace_back(k, F.out(v.at(k)));
        return d;
    }
    std::vector<bool> insert_many(const std::vector<PolyData> &vs, PollFn pl) {
        S.poll = pl;
        done.clear();
        try {
            for (const PolyData &d : vs) done.push_back(S.insert(in(d)));
        } catch (...) {
            S.poll = nullptr;
            throw;              // done: the inserts committed before
        }
        S.poll = nullptr;
        return done;
    }
    bool contains(const PolyData &d, PollFn pl) {
        S.poll = pl;
        bool r = S.contains(in(d));
        S.poll = nullptr;
        return r;
    }
    PolyData reduce(const PolyData &d, PollFn pl) {
        S.poll = pl;
        PolyData r = out(S.reduce(in(d)));
        S.poll = nullptr;
        return r;
    }
    PolyData coordinates(const PolyData &d, bool &ok, PollFn pl) {
        S.poll = pl;
        PolyData r = out(S.coordinates(in(d), ok));
        S.poll = nullptr;
        return r;
    }
    std::vector<uint32_t> pivots() const { return S.pivot_order; }
    PolyData row(uint32_t p) const { return out(S.rows.at(p).first); }
};

// ------------------------------------------------------------------------ //
//  QQ (FLINT fmpq) and GF(p) (FLINT nmod): the sparse phase of              //
//  _keyed_spans._Block over these fields                                    //
// ------------------------------------------------------------------------ //
struct QFld {
    explicit QFld(uint64_t = 0) {}
    struct E {
        fmpq_t v;
        explicit E(const QFld &) { fmpq_init(v); }
        E(const E &o) { fmpq_init(v); fmpq_set(v, o.v); }
        E(E &&o) noexcept { fmpq_init(v); fmpq_swap(v, o.v); }
        E &operator=(const E &o) { if (this != &o) fmpq_set(v, o.v); return *this; }
        E &operator=(E &&o) noexcept { fmpq_swap(v, o.v); return *this; }
        ~E() { fmpq_clear(v); }
    };
    bool is_zero(const E &a) const { return fmpq_is_zero(a.v); }
    void add(E &a, const E &b) const { fmpq_add(a.v, a.v, b.v); }
    void mul(E &r, const E &a, const E &b) const { fmpq_mul(r.v, a.v, b.v); }
    void neg(E &r, const E &a) const { fmpq_neg(r.v, a.v); }
    void inv(E &r, const E &a) const { fmpq_inv(r.v, a.v); }
    void set_si(E &a, slong s) const { fmpq_set_si(a.v, s, 1); }
    // n / m (m != 0)
    void set_frac(E &a, const fmpz_t n, const fmpz_t m) const { fmpq_set_fmpz_frac(a.v, n, m); }
    // n / m for word-size n, m != 0
    void set_small(E &a, slong n, slong m) const {
        if (m > 0) fmpq_set_si(a.v, n, (ulong)m);
        else {
            Z x(n), y(m);
            fmpq_set_fmpz_frac(a.v, x.v, y.v);
        }
    }
    Num num(const E &a) const { return num_of(fmpq_numref(a.v)); }
    Num den(const E &a) const { return num_of(fmpq_denref(a.v)); }
};

// GF(p), p a prime < 2^63 (the caller checks primality)
struct ModFld {
    nmod_t mod;
    explicit ModFld(uint64_t p) {
        if (p < 2 || p >= (UWORD(1) << 63)) throw std::invalid_argument("ModFld: modulus out of range");
        nmod_init(&mod, p);
    }
    struct E {
        ulong v = 0;
        explicit E(const ModFld &) {}
    };
    bool is_zero(const E &a) const { return a.v == 0; }
    void add(E &a, const E &b) const { a.v = nmod_add(a.v, b.v, mod); }
    void mul(E &r, const E &a, const E &b) const { r.v = nmod_mul(a.v, b.v, mod); }
    void neg(E &r, const E &a) const { r.v = nmod_neg(a.v, mod); }
    void inv(E &r, const E &a) const { r.v = n_invmod(a.v, mod.n); }
    void set_si(E &a, slong s) const {
        ulong u = (ulong)(s < 0 ? -(s + 1) : s) % mod.n;    // no overflow at WORD_MIN
        a.v = s < 0 ? nmod_neg(nmod_add(u, 1, mod), mod) : u;
    }
    void set_frac(E &a, const fmpz_t n, const fmpz_t m) const {
        ulong d = fmpz_fdiv_ui(m, mod.n);
        if (!d) throw std::invalid_argument("denominator divisible by the modulus");
        a.v = nmod_mul(fmpz_fdiv_ui(n, mod.n), n_invmod(d, mod.n), mod);
    }
    void set_small(E &a, slong n, slong m) const {
        E d(*this);
        set_si(a, n);
        if (m == 1) return;
        set_si(d, m);
        if (!d.v) throw std::invalid_argument("denominator divisible by the modulus");
        a.v = nmod_mul(a.v, n_invmod(d.v, mod.n), mod);
    }
    Num num(const E &a) const { Num x; x.small = (slong)a.v; return x; }
    Num den(const E &) const { Num x; x.small = 1; return x; }
};

// (key id or label index, (numerator, denominator))
using QData = std::vector<std::pair<uint32_t, std::pair<Num, Num>>>;

template <class F>
class FieldEchelon {
  public:
    F Fl;
    SparseRREF<F> S;
    std::vector<bool> done;     // flags of the last batch (also when interrupted)
    explicit FieldEchelon(bool combos, uint64_t p = 0) : Fl(p), S(Fl, combos) {}
    using Vec = typename SparseRREF<F>::Vec;
    void set_rank(uint32_t k, int64_t r) { S.set_rank(k, r); }
    void set_nlabels(uint32_t n) { S.nlabels = n; }
    Vec in(const QData &d) const {
        Vec v;
        Z n, m;
        for (const auto &t : d) {
            typename F::E c(Fl);
            if (t.second.first.hex.empty() && t.second.second.hex.empty()) {
                if (t.second.second.small == 0) throw std::invalid_argument("zero denominator");
                Fl.set_small(c, t.second.first.small, t.second.second.small);
            } else {
                num_get(n.v, t.second.first);
                num_get(m.v, t.second.second);
                if (fmpz_is_zero(m.v)) throw std::invalid_argument("zero denominator");
                Fl.set_frac(c, n.v, m.v);
            }
            if (Fl.is_zero(c)) continue;
            auto it = v.find(t.first);
            if (it == v.end()) v.emplace(t.first, std::move(c));
            else {
                Fl.add(it->second, c);
                if (Fl.is_zero(it->second)) v.erase(it);
            }
        }
        return v;
    }
    QData out(const Vec &v) const {
        std::vector<uint32_t> ks;
        for (const auto &kv : v) ks.push_back(kv.first);
        std::sort(ks.begin(), ks.end());
        QData d;
        for (uint32_t k : ks) {
            const typename F::E &c = v.at(k);
            d.emplace_back(k, std::make_pair(Fl.num(c), Fl.den(c)));
        }
        return d;
    }
    // an existing row (pivot, row, combo), e.g. of a Python block
    void load_row(uint32_t p, const QData &row, const QData &combo) {
        if (S.rows.count(p)) throw std::invalid_argument("pivot already loaded");
        S.rows.emplace(p, std::make_pair(in(row), in(combo)));
        S.pivot_order.push_back(p);
    }
    // nthreads > 1: the vectors are first reduced by the rows of the start
    // of the batch in nthreads threads (most of the work: most vectors of a
    // large batch are dependent), then inserted in order, each reduced by
    // the rows added since: the same flags, pivots, rows and combos as
    // inserting them one by one (the remainder modulo a span in reduced
    // echelon form does not depend on the order of the reduction).  The
    // caller holds a MaybeGmpMalloc for fields with GMP numbers.
    std::vector<bool> insert_many(const std::vector<QData> &vs, PollFn pl, int nthreads = 1) {
        S.poll = pl;
        done.clear();
        try {
            if (nthreads <= 1 || vs.size() < 2 || S.rows.empty()) {
                for (const QData &d : vs) done.push_back(S.insert(in(d)));
            } else {
                MaybeGmpMalloc guard(nthreads);
                size_t N = vs.size();
                std::vector<Vec> red(N), cp(N);
                for (size_t i = 0; i < N; i++) red[i] = in(vs[i]);
                std::atomic<bool> stop{false};
                std::atomic<size_t> next{0};
                std::exception_ptr err;
                std::mutex m;
                std::condition_variable cv;
                int finished = 0;
                auto work = [&]() {
                    try {
                        for (;;) {
                            if (stop.load(std::memory_order_relaxed)) break;
                            size_t i = next.fetch_add(1);
                            if (i >= N) break;
                            S.reduce_frozen(red[i], cp[i], stop);
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> g(m);
                        if (!err) err = std::current_exception();
                        stop.store(true);
                    }
                    flint_cleanup();
                    {
                        std::lock_guard<std::mutex> g(m);
                        finished++;
                    }
                    cv.notify_one();
                };
                int T = (int)std::min((size_t)nthreads, N);
                std::vector<std::thread> th;
                int started = 0;
                try {
                    for (; started < T; started++) th.emplace_back(work);
                } catch (...) {
                    std::lock_guard<std::mutex> g(m);
                    if (!err) err = std::current_exception();
                    stop.store(true);
                }
                {
                    // the calling thread polls (Ctrl-C) while the workers run
                    std::unique_lock<std::mutex> lk(m);
                    while (finished < started) {
                        cv.wait_for(lk, std::chrono::milliseconds(POLL_MS));
                        if (finished < started && pl && !stop.load()) {
                            lk.unlock();
                            if (pl()) stop.store(true);
                            lk.lock();
                        }
                    }
                }
                for (auto &t : th) t.join();
                if (err) std::rethrow_exception(err);
                if (stop.load()) throw Interrupted();
                for (size_t i = 0; i < N; i++) done.push_back(S.insert_reduced(std::move(red[i]), cp[i]));
            }
        } catch (...) {
            S.poll = nullptr;
            throw;              // done: the inserts committed before
        }
        S.poll = nullptr;
        return done;
    }
    // the fill of _Block._fill: (entries of rows and combos) / (r (ncols + r))
    double fill(int64_t ncols) const {
        size_t r = S.rows.size();
        if (!r) return 0.0;
        size_t n = 0;
        for (const auto &kv : S.rows) n += kv.second.first.size() + kv.second.second.size();
        return (double)n / ((double)r * (double)(ncols + (int64_t)r));
    }
    // the keys of the rows (sorted)
    std::vector<uint32_t> keys() const {
        std::vector<uint32_t> o;
        for (const auto &kv : S.rows)
            for (const auto &e : kv.second.first) o.push_back(e.first);
        std::sort(o.begin(), o.end());
        o.erase(std::unique(o.begin(), o.end()), o.end());
        return o;
    }
    // the pivots in insertion order
    std::vector<uint32_t> pivots() const { return S.pivot_order; }
    // the rows without their combos: (pivot, row), pivots in insertion order
    std::vector<std::pair<uint32_t, QData>> row_list() const {
        std::vector<std::pair<uint32_t, QData>> o;
        for (uint32_t p : S.pivot_order) o.emplace_back(p, out(S.rows.at(p).first));
        return o;
    }
    // all rows: (pivot, row, combo), pivots in insertion order
    std::vector<std::pair<uint32_t, std::pair<QData, QData>>> rows() const {
        std::vector<std::pair<uint32_t, std::pair<QData, QData>>> o;
        for (uint32_t p : S.pivot_order) {
            const auto &rc = S.rows.at(p);
            o.emplace_back(p, std::make_pair(out(rc.first), out(rc.second)));
        }
        return o;
    }
};
using QEchelon = FieldEchelon<QFld>;
using ModEchelon = FieldEchelon<ModFld>;

// ------------------------------------------------------------------------ //
//  Memoized sums of a bilinear map over QQ: the terms of a sector-twisted  //
//  module (module_twists.SectorTwistedModule._terms_raw)                    //
// ------------------------------------------------------------------------ //
// For basis keys b (of V) and a sector s the caller registers the TERMS
// (j, c, d, op, w): w a sparse vector of keys; the products op(w')_(m) u
// of keys w', u (op an index, m a rational mode) are memoized as sparse
// vectors.  act(dV, n, s, x) is the sum over b in dV, the terms (j, c, d,
// op, w) of (b, s), w' in w and u in x of
//     dV[b] c w[w'] x[u] op(w')_(n - d) u        (in sector j),
// or, when terms or products are missing, the lists of what is missing
// (the caller computes and registers them, then calls again).  Keys are
// integer ids given by the caller; d is an integer, n = num / den.
struct ProdKey {
    uint32_t op, w, u;
    int64_t num, den;
    bool operator==(const ProdKey &o) const {
        return op == o.op && w == o.w && u == o.u && num == o.num && den == o.den;
    }
};
struct ProdKeyHash {
    size_t operator()(const ProdKey &k) const {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&h](uint64_t x) { h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        mix(k.op); mix(k.w); mix(k.u); mix((uint64_t)k.num); mix((uint64_t)k.den);
        return (size_t)h;
    }
};

// (sector j, key id, (numerator, denominator))
using SumData = std::vector<std::pair<std::pair<uint32_t, uint32_t>, std::pair<Num, Num>>>;
// terms ((j, op), d), ((cnum, cden), w)
using TermData = std::vector<std::pair<std::pair<std::pair<uint32_t, uint32_t>, int64_t>,
                                       std::pair<std::pair<Num, Num>, QData>>>;

class BilinearSums {
  public:
    using QE = QFld::E;
    using SVec = std::vector<std::pair<uint32_t, QE>>;
    // a copyable fmpz
    struct ZE {
        fmpz_t v;
        ZE() { fmpz_init(v); }
        ZE(const ZE &o) { fmpz_init_set(v, o.v); }
        ZE(ZE &&o) noexcept { fmpz_init(v); fmpz_swap(v, o.v); }
        ZE &operator=(const ZE &o) { if (this != &o) fmpz_set(v, o.v); return *this; }
        ZE &operator=(ZE &&o) noexcept { fmpz_swap(v, o.v); return *this; }
        ~ZE() { fmpz_clear(v); }
    };
    // a product: integer numerators over one positive denominator
    struct PVal {
        ZE den;
        std::vector<std::pair<uint32_t, ZE>> nums;
    };
    struct TTerm {
        uint32_t j, op;
        int64_t d;
        QE c;
        SVec w;
    };
    QFld F;
    std::unordered_map<uint64_t, std::vector<TTerm>> terms;     // (b, s) -> terms
    std::unordered_map<ProdKey, PVal, ProdKeyHash> memo;
    std::vector<uint32_t> missing_terms;                        // of the last act
    std::vector<ProdKey> missing_products;
    PollFn poll = nullptr;
    unsigned long ops = 0;

    static uint64_t tkey(uint32_t b, uint32_t s) { return ((uint64_t)b << 32) | s; }
    void tick() {
        if (poll && (++ops % 4096) == 0 && poll()) throw Interrupted();
    }
    QE frac(const Num &n, const Num &m) const {
        Z a, b;
        num_get(a.v, n);
        num_get(b.v, m);
        if (fmpz_is_zero(b.v)) throw std::invalid_argument("zero denominator");
        QE c(F);
        fmpq_set_fmpz_frac(c.v, a.v, b.v);
        return c;
    }
    SVec svec(const QData &d) const {
        SVec v;
        for (const auto &t : d) {
            QE c = frac(t.second.first, t.second.second);
            if (!F.is_zero(c)) v.emplace_back(t.first, std::move(c));
        }
        return v;
    }
    bool has_terms(uint32_t b, uint32_t s) const { return terms.count(tkey(b, s)) != 0; }
    // the terms of (b, s): (j, c, d, op, w); replaces earlier ones
    void set_terms(uint32_t b, uint32_t s, const TermData &ts) {
        std::vector<TTerm> v;
        for (const auto &t : ts) {
            QE c = frac(t.second.first.first, t.second.first.second);
            if (F.is_zero(c)) continue;
            v.push_back(TTerm{t.first.first.first, t.first.first.second, t.first.second, std::move(c),
                              svec(t.second.second)});
        }
        terms[tkey(b, s)] = std::move(v);
    }
    void set_product(uint32_t op, int64_t num, int64_t den, uint32_t w, uint32_t u, const QData &val) {
        if (den <= 0) throw std::invalid_argument("the denominator must be positive");
        SVec v = svec(val);
        PVal pv;
        fmpz_one(pv.den.v);
        for (const auto &kv : v) fmpz_lcm(pv.den.v, pv.den.v, fmpq_denref(kv.second.v));
        Z q;
        for (const auto &kv : v) {
            ZE x;
            fmpz_divexact(q.v, pv.den.v, fmpq_denref(kv.second.v));
            fmpz_mul(x.v, fmpq_numref(kv.second.v), q.v);
            pv.nums.emplace_back(kv.first, std::move(x));
        }
        memo[ProdKey{op, w, u, num, den}] = std::move(pv);
    }
    size_t memo_size() const { return memo.size(); }
    // 0: done (the sum in out); 1: terms missing (missing_terms);
    // 2: products missing (missing_products, each once).
    int act(const QData &dV, int64_t num, int64_t den, uint32_t s, const QData &x, SumData &out, PollFn pl) {
        if (den <= 0) throw std::invalid_argument("the denominator must be positive");
        poll = pl;
        missing_terms.clear();
        missing_products.clear();
        out.clear();
        int r;
        try {
            SVec dv = svec(dV), xv = svec(x);
            r = sum(dv, num, den, s, xv, out, missing_terms, missing_products, [this] { tick(); });
        } catch (...) {
            poll = nullptr;
            throw;
        }
        poll = nullptr;
        return r;
    }
    // act for many jobs (dVs[a], num, den, s, x): status[k] (0, 1, 2 as
    // act) and outs[k]; the missing terms (b, s) and products of all jobs,
    // each once, in the order of the jobs (missing_terms_many,
    // missing_products).  nthreads > 1: the jobs in nthreads threads (the
    // memo and terms are only read; each job fills its own slot, so the
    // results do not depend on nthreads) while the calling thread polls.
    struct Job {
        uint32_t a, s;
        int64_t num, den;
        QData x;
    };
    std::vector<std::pair<uint32_t, uint32_t>> missing_terms_many;
    void act_many(const std::vector<QData> &dVs, const std::vector<Job> &jobs, int nthreads, PollFn pl,
                  std::vector<int> &status, std::vector<SumData> &outs) {
        MaybeGmpMalloc guard(nthreads);
        missing_terms_many.clear();
        missing_products.clear();
        size_t N = jobs.size();
        for (const Job &J : jobs) {
            if (J.den <= 0) throw std::invalid_argument("the denominator must be positive");
            if (J.a >= dVs.size()) throw std::out_of_range("a job refers to an unknown element");
        }
        std::vector<SVec> dv(dVs.size());
        for (size_t a = 0; a < dVs.size(); a++) dv[a] = svec(dVs[a]);
        status.assign(N, 0);
        outs.assign(N, SumData());
        std::vector<std::vector<uint32_t>> mt(N);
        std::vector<std::vector<ProdKey>> mp(N);
        std::atomic<bool> stop{false};
        auto run = [&](size_t k, unsigned long &cnt) {
            const Job &J = jobs[k];
            SVec xv = svec(J.x);
            status[k] = sum(dv[J.a], J.num, J.den, J.s, xv, outs[k], mt[k], mp[k], [&] {
                if ((++cnt & 4095) == 0 && stop.load(std::memory_order_relaxed)) throw Interrupted();
            });
        };
        if (nthreads <= 1 || N <= 1) {
            poll = pl;
            try {
                for (size_t k = 0; k < N; k++)
                    status[k] = sum(dv[jobs[k].a], jobs[k].num, jobs[k].den, jobs[k].s, svec(jobs[k].x),
                                    outs[k], mt[k], mp[k], [this] { tick(); });
            } catch (...) {
                poll = nullptr;
                throw;
            }
            poll = nullptr;
        } else {
            std::atomic<size_t> next{0};
            std::exception_ptr err;
            std::mutex m;
            std::condition_variable cv;
            int finished = 0;
            auto work = [&]() {
                try {
                    unsigned long cnt = 0;
                    for (;;) {
                        if (stop.load(std::memory_order_relaxed)) break;
                        size_t k = next.fetch_add(1);
                        if (k >= N) break;
                        run(k, cnt);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> g(m);
                    if (!err) err = std::current_exception();
                    stop.store(true);
                }
                flint_cleanup();
                {
                    std::lock_guard<std::mutex> g(m);
                    finished++;
                }
                cv.notify_one();
            };
            int T = (int)std::min((size_t)nthreads, N);
            std::vector<std::thread> th;
            int started = 0;
            try {
                for (; started < T; started++) th.emplace_back(work);
            } catch (...) {
                std::lock_guard<std::mutex> g(m);
                if (!err) err = std::current_exception();
                stop.store(true);
            }
            {
                std::unique_lock<std::mutex> lk(m);
                while (finished < started) {
                    cv.wait_for(lk, std::chrono::milliseconds(POLL_MS));
                    if (finished < started && pl && !stop.load()) {
                        lk.unlock();
                        if (pl()) stop.store(true);
                        lk.lock();
                    }
                }
            }
            for (auto &t : th) t.join();
            if (err) std::rethrow_exception(err);
            if (stop.load()) throw Interrupted();
        }
        std::unordered_set<uint64_t> st;
        std::unordered_set<ProdKey, ProdKeyHash> sp;
        for (size_t k = 0; k < N; k++) {
            for (uint32_t b : mt[k])
                if (st.insert(tkey(b, jobs[k].s)).second) missing_terms_many.emplace_back(b, jobs[k].s);
            for (const ProdKey &pk : mp[k])
                if (sp.insert(pk).second) missing_products.push_back(pk);
        }
    }
    // the sum of act for converted dv, xv (const: threads may run it at
    // once); missing terms and products (each once) into mt, mp.  The sum
    // is accumulated as integers over a common denominator L (raised to a
    // multiple when a contribution needs it): no gcd per entry.
    template <class Tick>
    int sum(const SVec &dv, int64_t num, int64_t den, uint32_t s, const SVec &xv, SumData &out,
            std::vector<uint32_t> &mt, std::vector<ProdKey> &mp, Tick &&tk) const {
        std::vector<const std::vector<TTerm> *> tl;
        for (const auto &bc : dv) {
            auto it = terms.find(tkey(bc.first, s));
            if (it == terms.end()) mt.push_back(bc.first);
            else tl.push_back(&it->second);
        }
        if (!mt.empty()) return 1;
        std::unordered_map<uint64_t, size_t> pos;       // (j, key) -> index in acc
        std::vector<std::pair<uint64_t, ZE>> acc;
        std::unordered_set<ProdKey, ProdKeyHash> seen;
        QE cbc(F), cw(F), cwu(F), sc(F);
        Z L(1), f, mult;
        bool missing = false;
        for (size_t bi = 0; bi < dv.size(); bi++) {
            for (const TTerm &T : *tl[bi]) {
                F.mul(cbc, dv[bi].second, T.c);
                int64_t m = num - T.d * den;
                for (const auto &wc : T.w) {
                    F.mul(cw, cbc, wc.second);
                    for (const auto &uc : xv) {
                        tk();
                        ProdKey pk{T.op, wc.first, uc.first, m, den};
                        auto it = memo.find(pk);
                        if (it == memo.end()) {
                            if (seen.insert(pk).second) mp.push_back(pk);
                            missing = true;
                            continue;
                        }
                        const PVal &pv = it->second;
                        if (missing || pv.nums.empty()) continue;
                        // sc = cw cu / den = a / b; the contributions a (L / b) nums / L
                        if (fmpq_is_one(uc.second.v)) fmpq_div_fmpz(sc.v, cw.v, pv.den.v);
                        else {
                            F.mul(cwu, cw, uc.second);
                            fmpq_div_fmpz(sc.v, cwu.v, pv.den.v);
                        }
                        const fmpz *b = fmpq_denref(sc.v);
                        if (!fmpz_divisible(L.v, b)) {
                            fmpz_lcm(f.v, L.v, b);
                            fmpz_divexact(f.v, f.v, L.v);
                            for (auto &e : acc) fmpz_mul(e.second.v, e.second.v, f.v);
                            fmpz_mul(L.v, L.v, f.v);
                        }
                        fmpz_divexact(mult.v, L.v, b);
                        fmpz_mul(mult.v, mult.v, fmpq_numref(sc.v));
                        for (const auto &kv : pv.nums) {
                            uint64_t key = ((uint64_t)T.j << 32) | kv.first;
                            auto p = pos.find(key);
                            if (p == pos.end()) {
                                pos.emplace(key, acc.size());
                                acc.emplace_back(key, ZE());
                                fmpz_mul(acc.back().second.v, mult.v, kv.second.v);
                            } else {
                                fmpz_addmul(acc[p->second].second.v, mult.v, kv.second.v);
                            }
                        }
                    }
                }
            }
        }
        if (missing) return 2;
        QE c(F);
        for (const auto &kv : acc) {
            if (fmpz_is_zero(kv.second.v)) continue;
            fmpq_set_fmpz_frac(c.v, kv.second.v, L.v);
            out.emplace_back(std::make_pair((uint32_t)(kv.first >> 32), (uint32_t)(kv.first & 0xffffffffu)),
                             std::make_pair(num_of(fmpq_numref(c.v)), num_of(fmpq_denref(c.v))));
        }
        return 0;
    }
};

// The right kernel modulo p (a word-size prime) of the nrows x ncols matrix
// whose entries are the sums of the triplets (rows[t], cols[t], vals[t])
// (vals reduced mod p): by one dense reduced echelon form (FLINT
// nmod_mat_rref, in nthreads threads).  Returns one kernel vector per
// non-pivot column f: (f, [(pivot column, value)]), the vector being 1 at f,
// the values at the pivot columns and 0 elsewhere (the reduced echelon
// basis of the kernel for the non-pivot columns: canonical, so kernels
// modulo different primes with the same pivots can be combined by CRT).
using NmodKernel = std::vector<std::pair<int64_t, std::vector<std::pair<int64_t, uint64_t>>>>;

inline NmodKernel nmod_kernel(int64_t nrows, int64_t ncols, uint64_t p,
                              const int64_t *rows, const int64_t *cols,
                              const uint64_t *vals, size_t n, int nthreads) {
    if (nrows < 0 || ncols < 0 || p < 2)
        throw std::invalid_argument("nmod_kernel: bad dimensions or modulus");
    nmod_mat_t A;
    nmod_mat_init(A, nrows, ncols, p);
    for (size_t t = 0; t < n; ++t) {
        if (rows[t] < 0 || rows[t] >= nrows || cols[t] < 0 || cols[t] >= ncols) {
            nmod_mat_clear(A);
            throw std::invalid_argument("nmod_kernel: index out of range");
        }
        ulong *e = nmod_mat_entry_ptr(A, rows[t], cols[t]);
        *e = nmod_add(*e, vals[t] % p, A->mod);
    }
    int old = flint_get_num_threads();
    flint_set_num_threads(nthreads > 0 ? nthreads : 1);
    slong rank = nmod_mat_rref(A);
    flint_set_num_threads(old);
    std::vector<int64_t> piv;                  // pivot column of each row
    std::vector<char> is_piv(ncols, 0);
    for (slong i = 0, j = 0; i < rank; ++i) {
        while (j < ncols && nmod_mat_entry(A, i, j) == 0) ++j;
        piv.push_back(j);
        is_piv[j] = 1;
        ++j;
    }
    NmodKernel out;
    for (int64_t f = 0; f < ncols; ++f) {
        if (is_piv[f]) continue;
        std::vector<std::pair<int64_t, uint64_t>> v;
        for (slong i = 0; i < rank; ++i) {
            if (piv[i] > f) break;
            ulong a = nmod_mat_entry(A, i, f);
            if (a) v.emplace_back(piv[i], nmod_neg(a, A->mod));
        }
        out.emplace_back(f, std::move(v));
    }
    nmod_mat_clear(A);
    return out;
}

// ------------------------------------------------------------------------ //
//  Ext^1 by definition: the f-parts modulo p                               //
// ------------------------------------------------------------------------ //
// The equations of module_ext_by_definition._Ext1Equations after the
// reduction modulo a word-size prime p, as its Python methods compute them
// (_F_compute, F, F_el, F_vec, act_N_sym, f, _N_matrix, _comm_eq, _rel_eq):
// the same terms, so the same equations, dropped ones (a term beyond the
// cap) included.  An f-part is a list of blocks (weight of N, matrix: one
// row per basis key of N of that weight, one column per parameter) in
// insertion order, never all zero.  The actions on M and N and the brackets
// of U come from the caller through callbacks: exact supports (which terms
// exist decides which further terms are computed, hence which equations
// reach beyond the cap), coefficients mod p; memoized here.  Weights are
// integers (scaled by a common denominator L; a mode n lowers the weight by
// (n + 1) L).  Keys are ids given by the caller.  Coefficients: FLINT nmod;
// exact integers (binomials, falling factorials) FLINT fmpz.
using SparseMod = std::vector<std::pair<uint32_t, uint64_t>>;
// callbacks: 0 done (out), 1 beyond the cap, -1 failed (the caller keeps
// the reason: here CallbackFailed unwinds)
using ActCB = int (*)(void *ctx, int side, uint32_t key, int64_t mode, uint32_t k, SparseMod &out);
using BracketCB = int (*)(void *ctx, uint32_t B, uint32_t A, std::vector<SparseMod> &out);

struct CallbackFailed : std::runtime_error {
    CallbackFailed() : std::runtime_error("a callback of the engine failed") {}
};

class Ext1Parts {
  public:
    struct Beyond {};                                   // a term beyond the cap
    struct Block {
        int64_t w;
        uint32_t nr;
        std::vector<ulong> a;                           // nr x r, row major
    };
    using FPart = std::vector<Block>;
    struct UKey {
        uint32_t len = 0;
        int64_t i = 0, a = 0, hk = 0;
        uint32_t suffix = 0, single = 0;                // key[1:], key[:1]
        bool set = false;
    };
    struct K4 {
        uint64_t a, b, c, d;
        bool operator==(const K4 &o) const { return a == o.a && b == o.b && c == o.c && d == o.d; }
    };
    struct K4Hash {
        size_t operator()(const K4 &k) const {
            uint64_t h = 1469598103934665603ULL;
            auto mix = [&h](uint64_t x) { h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
            mix(k.a); mix(k.b); mix(k.c); mix(k.d);
            return (size_t)h;
        }
    };
    struct FEntry {
        bool beyond;
        FPart part;
    };
    struct AEntry {
        bool beyond;
        SparseMod v;
    };
    struct NEntry {
        int state;                                      // 0 zero, 1 matrix, 2 beyond
        int64_t w2;
        uint32_t nr2, nc;
        std::vector<ulong> A;                           // nr2 x nc
    };
    // an equation: kind 0 commutator (m, i, j, p, q), 1 relation (m, ri = i, n = j)
    struct Job {
        int kind;
        uint32_t m;
        int64_t i, j, p, q;
    };

    nmod_t mod;
    size_t r;
    int64_t L, wmin, cap;
    bool rewrite;
    std::vector<int64_t> h;
    std::vector<UKey> ukeys;
    std::vector<int64_t> wM, wN;
    std::vector<uint32_t> npos;                         // N key -> row in its block
    std::unordered_map<int64_t, std::vector<uint32_t>> nblock;
    std::vector<uint32_t> gen_keys;                     // the key of ((i, 0),)
    std::unordered_map<K4, uint32_t, K4Hash> var_row;
    std::vector<ulong> rows;
    std::vector<std::vector<SparseMod>> opes;           // i * ngens + j, over k
    std::vector<SparseMod> relations;
    void *ctx = nullptr;
    ActCB act_cb = nullptr;
    BracketCB bracket_cb = nullptr;
    PollFn poll = nullptr;
    unsigned long ops = 0;
    std::unordered_map<K4, FEntry, K4Hash> fmemo;
    std::unordered_map<K4, AEntry, K4Hash> amemo;
    std::unordered_map<K4, NEntry, K4Hash> nmemo;
    std::unordered_map<uint64_t, std::vector<SparseMod>> brmemo;
    std::unordered_map<K4, std::pair<bool, ulong>, K4Hash> binmemo;

    Ext1Parts(uint64_t p, size_t r_, int64_t L_, int64_t wmin_, int64_t cap_, bool rewrite_,
              const std::vector<int64_t> &h_)
        : r(r_), L(L_), wmin(wmin_), cap(cap_), rewrite(rewrite_), h(h_) {
        if (p < 2) throw std::invalid_argument("Ext1Parts: the modulus must be at least 2");
        if (L_ < 1) throw std::invalid_argument("Ext1Parts: the scale must be positive");
        nmod_init(&mod, p);
        opes.resize(h.size() * h.size());
    }

    // ---- data from the caller
    void set_ukey(uint32_t id, uint32_t len, int64_t i, int64_t a, int64_t hk, uint32_t suffix, uint32_t single) {
        if (id >= ukeys.size()) ukeys.resize(id + 1);
        UKey &u = ukeys[id];
        u.len = len; u.i = i; u.a = a; u.hk = hk; u.suffix = suffix; u.single = single; u.set = true;
    }
    void set_weights(const std::vector<int64_t> &wm, const std::vector<int64_t> &wn) {
        wM = wm;
        wN = wn;
        npos.assign(wn.size(), 0);
    }
    void set_nblock(int64_t w, const std::vector<uint32_t> &keys) {
        for (size_t t = 0; t < keys.size(); ++t) {
            if (keys[t] >= npos.size()) throw std::invalid_argument("Ext1Parts: unknown key of N");
            npos[keys[t]] = (uint32_t)t;
        }
        nblock[w] = keys;
    }
    void set_gen_keys(const std::vector<uint32_t> &g) { gen_keys = g; }
    void set_rows(const uint64_t *data, size_t nrows) {
        rows.resize(nrows * r);
        for (size_t t = 0; t < nrows * r; ++t) rows[t] = (ulong)(data[t] % mod.n);
    }
    void set_var(int64_t i, int64_t p, uint32_t m, uint32_t k, uint32_t row) {
        if ((size_t)row * r > rows.size()) throw std::invalid_argument("Ext1Parts: row out of range");
        var_row[K4{(uint64_t)i, (uint64_t)p, m, k}] = row;
    }
    void set_ope(uint32_t i, uint32_t j, const std::vector<SparseMod> &x) {
        if ((size_t)i * h.size() + j >= opes.size()) throw std::invalid_argument("Ext1Parts: no such generators");
        opes[(size_t)i * h.size() + j] = x;
    }
    void set_relations(const std::vector<SparseMod> &x) { relations = x; }
    void set_callbacks(void *c, ActCB a, BracketCB b) {
        ctx = c;
        act_cb = a;
        bracket_cb = b;
    }
    size_t memo_size() const { return fmemo.size(); }
    // sizes: f-parts memoized, their blocks, rows, zero rows, entries;
    // actions memoized and their terms; matrices of N; brackets
    std::vector<uint64_t> memo_stats() const {
        std::vector<uint64_t> v(9, 0);
        v[0] = fmemo.size();
        for (const auto &kv : fmemo)
            for (const Block &b : kv.second.part) {
                v[1] += 1;
                v[2] += b.nr;
                for (uint32_t t = 0; t < b.nr; ++t)
                    if (_nmod_vec_is_zero(b.a.data() + (size_t)t * r, (slong)r)) v[3] += 1;
                v[4] += b.a.size();
            }
        v[5] = amemo.size();
        for (const auto &kv : amemo) v[6] += kv.second.v.size();
        v[7] = nmemo.size();
        v[8] = brmemo.size();
        return v;
    }

    // ---- the equations: status 0 dropped (beyond the cap), 1 zero, 2 rows
    // (keys[k]: the keys of N of the nonzero rows, rows[k]: those rows)
    void equations(const std::vector<Job> &jobs, PollFn pl, std::vector<int> &status,
                   std::vector<std::vector<uint32_t>> &keys, std::vector<std::vector<uint64_t>> &out) {
        poll = pl;
        status.assign(jobs.size(), 0);
        keys.assign(jobs.size(), {});
        out.assign(jobs.size(), {});
        try {
            for (size_t n = 0; n < jobs.size(); ++n) {
                FPart e;
                try {
                    e = jobs[n].kind == 0 ? comm(jobs[n]) : F_el(relations.at(jobs[n].i), jobs[n].j, jobs[n].m);
                } catch (const Beyond &) {
                    status[n] = 0;
                    continue;
                }
                if (e.empty()) {
                    status[n] = 1;
                    continue;
                }
                status[n] = 2;
                for (const Block &b : e) {
                    const std::vector<uint32_t> &ks = nblock.at(b.w);
                    for (uint32_t t = 0; t < b.nr; ++t) {
                        const ulong *row = b.a.data() + (size_t)t * r;
                        if (_nmod_vec_is_zero(row, r)) continue;
                        keys[n].push_back(ks[t]);
                        for (size_t c = 0; c < r; ++c) out[n].push_back((uint64_t)row[c]);
                    }
                }
            }
        } catch (...) {
            poll = nullptr;
            throw;
        }
        poll = nullptr;
    }

  private:
    void tick() {
        if (poll && (++ops % 4096) == 0 && poll()) throw Interrupted();
    }
    // out += c s (blocks emptied are removed; new ones appended)
    void adds(FPart &out, const FPart &s, ulong c) {
        if (s.empty() || c == 0) return;
        for (const Block &b : s) {
            tick();
            size_t n = (size_t)b.nr * r;
            auto it = out.begin();
            while (it != out.end() && it->w != b.w) ++it;
            if (it == out.end()) {
                Block nb{b.w, b.nr, std::vector<ulong>(n)};
                _nmod_vec_scalar_mul_nmod(nb.a.data(), b.a.data(), (slong)n, c, mod);
                if (!_nmod_vec_is_zero(nb.a.data(), (slong)n)) out.push_back(std::move(nb));
            } else {
                _nmod_vec_scalar_addmul_nmod(it->a.data(), b.a.data(), (slong)n, c, mod);
                if (_nmod_vec_is_zero(it->a.data(), (slong)n)) out.erase(it);
            }
        }
    }
    FPart scale(const FPart &s, ulong c) {
        FPart out;
        if (c == 0) return out;
        for (const Block &b : s) {
            Block nb{b.w, b.nr, std::vector<ulong>(b.a.size())};
            _nmod_vec_scalar_mul_nmod(nb.a.data(), b.a.data(), (slong)b.a.size(), c, mod);
            out.push_back(std::move(nb));
        }
        return out;
    }
    // binomial(rr, k) (Sage's, rr any integer): false when it is 0, else its value mod p
    bool binom(int64_t rr, int64_t k, ulong &c) {
        if (k < 0 || (rr >= 0 && rr < k)) return false;
        K4 t{(uint64_t)rr, (uint64_t)k, 0, 0};
        auto it = binmemo.find(t);
        if (it == binmemo.end()) {
            fmpz_t b;
            fmpz_init(b);
            if (rr >= 0) {
                fmpz_bin_uiui(b, (ulong)rr, (ulong)k);
            } else {
                fmpz_bin_uiui(b, (ulong)(k - rr - 1), (ulong)k);
                if (k & 1) fmpz_neg(b, b);
            }
            ulong v = fmpz_fdiv_ui(b, mod.n);
            fmpz_clear(b);
            it = binmemo.emplace(t, std::make_pair(true, v)).first;
        }
        c = it->second.second;
        return true;
    }
    // (-1)^a n (n - 1) ... (n - a + 1): false when it is 0, else its value mod p
    bool signed_falling(int64_t n, int64_t a, ulong &c) {
        if (n >= 0 && n < a) return false;
        fmpz_t x;
        fmpz_init(x);
        fmpz_one(x);
        for (int64_t t = 0; t < a; ++t) fmpz_mul_si(x, x, (slong)(n - t));
        if (a & 1) fmpz_neg(x, x);
        c = fmpz_fdiv_ui(x, mod.n);
        fmpz_clear(x);
        return true;
    }
    const UKey &ukey(uint32_t id) const {
        if (id >= ukeys.size() || !ukeys[id].set) throw std::invalid_argument("Ext1Parts: unknown key of U");
        return ukeys[id];
    }
    // key_(mode) k on M (side 0) or N (side 1)
    const SparseMod &act(int side, uint32_t key, int64_t mode, uint32_t k) {
        K4 t{(uint64_t)side, key, (uint64_t)mode, k};
        auto it = amemo.find(t);
        if (it == amemo.end()) {
            AEntry e{false, {}};
            int st = act_cb ? act_cb(ctx, side, key, mode, k, e.v) : -1;
            if (st < 0) throw CallbackFailed();
            e.beyond = st == 1;
            for (auto &kv : e.v) kv.second %= mod.n;
            it = amemo.emplace(t, std::move(e)).first;
        }
        if (it->second.beyond) throw Beyond();
        return it->second.v;
    }
    const std::vector<SparseMod> &bracket(uint32_t B, uint32_t A) {
        uint64_t t = ((uint64_t)B << 32) | A;
        auto it = brmemo.find(t);
        if (it == brmemo.end()) {
            std::vector<SparseMod> v;
            if (!bracket_cb || bracket_cb(ctx, B, A, v) != 0) throw CallbackFailed();
            for (auto &x : v)
                for (auto &kv : x) kv.second %= mod.n;
            it = brmemo.emplace(t, std::move(v)).first;
        }
        return it->second;
    }
    // f_i(p) m: the parameter rows of the unknowns (i, p, m, k), k of N
    FPart f(int64_t i, int64_t p, uint32_t m) {
        int64_t tw = wM.at(m) + h.at(i) - (p + 1) * L;
        if (tw > cap) throw Beyond();
        FPart out;
        auto it = nblock.find(tw);
        if (it == nblock.end()) return out;
        const std::vector<uint32_t> &ks = it->second;
        std::vector<int64_t> rid(ks.size(), -1);
        bool any = false;
        for (size_t t = 0; t < ks.size(); ++t) {
            auto jt = var_row.find(K4{(uint64_t)i, (uint64_t)p, m, ks[t]});
            if (jt != var_row.end()) {
                rid[t] = jt->second;
                any = true;
            }
        }
        if (!any) return out;
        Block b{tw, (uint32_t)ks.size(), std::vector<ulong>(ks.size() * r, 0)};
        for (size_t t = 0; t < ks.size(); ++t)
            if (rid[t] >= 0)
                std::copy(rows.begin() + rid[t] * r, rows.begin() + (rid[t] + 1) * r, b.a.begin() + t * r);
        out.push_back(std::move(b));
        return out;
    }
    const FPart &F(uint32_t key, int64_t n, uint32_t m) {
        K4 t{key, (uint64_t)n, m, 0};
        auto it = fmemo.find(t);
        if (it != fmemo.end()) {
            if (it->second.beyond) throw Beyond();
            return it->second.part;
        }
        FPart res;
        try {
            res = F_compute(key, n, m);
        } catch (const Beyond &) {
            fmemo.emplace(t, FEntry{true, {}});
            throw;
        }
        return fmemo.emplace(t, FEntry{false, std::move(res)}).first->second.part;
    }
    FPart F_vec(uint32_t key, int64_t n, const SparseMod &vec) {
        FPart out;
        for (const auto &kv : vec) adds(out, F(key, n, kv.first), kv.second);
        return out;
    }
    FPart F_el(const SparseMod &x, int64_t n, uint32_t m) {
        FPart out;
        for (const auto &kv : x) {
            const FPart &s = F(kv.first, n, m);
            if (!s.empty()) adds(out, s, kv.second);
        }
        return out;
    }
    // key_(mode) on the weight w of N, on the bases of the blocks
    const NEntry &nmat(uint32_t key, int64_t mode, int64_t w) {
        K4 t{key, (uint64_t)mode, (uint64_t)w, 0};
        auto it = nmemo.find(t);
        if (it == nmemo.end()) {
            NEntry e{0, 0, 0, 0, {}};
            try {
                const std::vector<uint32_t> ks = nblock.at(w);
                int64_t w2 = w + ukey(key).hk - (mode + 1) * L;
                std::vector<SparseMod> cols;
                for (uint32_t k : ks) cols.push_back(act(1, key, mode, k));
                auto jt = nblock.find(w2);
                if (jt != nblock.end()) {
                    e.w2 = w2;
                    e.nr2 = (uint32_t)jt->second.size();
                    e.nc = (uint32_t)ks.size();
                    e.A.assign((size_t)e.nr2 * e.nc, 0);
                    bool any = false;
                    for (size_t j = 0; j < cols.size(); ++j)
                        for (const auto &kv : cols[j]) {
                            e.A[(size_t)npos.at(kv.first) * e.nc + j] = (ulong)kv.second;
                            any = any || kv.second != 0;
                        }
                    e.state = any ? 1 : 0;
                }
            } catch (const Beyond &) {
                e.state = 2;
            }
            it = nmemo.emplace(t, std::move(e)).first;
        }
        if (it->second.state == 2) throw Beyond();
        return it->second;
    }
    FPart act_N_sym(uint32_t key, int64_t mode, const FPart &sym) {
        FPart out;
        for (const Block &b : sym) {
            const NEntry &e = nmat(key, mode, b.w);
            if (e.state == 0) continue;
            FPart x(1);
            x[0] = Block{e.w2, e.nr2, std::vector<ulong>((size_t)e.nr2 * r, 0)};
            for (uint32_t i2 = 0; i2 < e.nr2; ++i2)
                for (uint32_t j = 0; j < e.nc; ++j) {
                    ulong a = e.A[(size_t)i2 * e.nc + j];
                    if (a) _nmod_vec_scalar_addmul_nmod(x[0].a.data() + (size_t)i2 * r, b.a.data() + (size_t)j * r,
                                                        (slong)r, a, mod);
                }
            tick();
            adds(out, x, 1);
        }
        return out;
    }
    FPart F_compute(uint32_t key, int64_t n, uint32_t m) {
        const UKey u = ukey(key);
        FPart out;
        if (u.len == 0) return out;
        int64_t w = wM.at(m);
        if (w + u.hk - (n + 1) * L < wmin) return out;
        if (u.len == 1) {
            ulong c = 1;
            if (u.a && !signed_falling(n, u.a, c)) return out;
            return scale(f(u.i, n - u.a, m), c);
        }
        uint32_t A = u.single, B = u.suffix;
        int64_t hA = h.at(u.i) + u.a * L, hB = ukey(B).hk;
        for (int64_t j = 0; w + hB - (n + j + 1) * L >= wmin; ++j) {        // A_(-j-1) B_(n+j)
            int64_t q = n + j;
            adds(out, act_N_sym(A, -j - 1, F(B, q, m)), 1);
            adds(out, F_vec(A, -j - 1, act(0, B, q, m)), 1);
        }
        // the brackets' terms C(rr, k) (B_(k) A)_(rr+j-k): rr + j - k = n - 1 - k
        // for every j, so one F_el per k with the binomials summed over j
        const std::vector<SparseMod> *br = nullptr;
        std::vector<ulong> bc;
        std::vector<char> bany;
        for (int64_t j = 0; w + hA - (j + 1) * L >= wmin; ++j) {            // B_(n-j-1) A_(j)
            int64_t rr = n - j - 1;
            if (rewrite && w + hA - (j + 1) * L > cap) {
                adds(out, act_N_sym(A, j, F(B, rr, m)), 1);
                adds(out, F_vec(A, j, act(0, B, rr, m)), 1);
                if (!br) {
                    br = &bracket(B, A);
                    bc.assign(br->size(), 0);
                    bany.assign(br->size(), 0);
                }
                for (size_t k = 0; k < br->size(); ++k) {
                    ulong c;
                    if ((*br)[k].empty() || !binom(rr, (int64_t)k, c)) continue;
                    bc[k] = nmod_add(bc[k], c, mod);
                    bany[k] = 1;
                }
            } else {
                adds(out, act_N_sym(B, rr, F(A, j, m)), 1);
                adds(out, F_vec(B, rr, act(0, A, j, m)), 1);
            }
        }
        if (br)
            for (size_t k = 0; k < br->size(); ++k)
                if (bany[k]) adds(out, F_el((*br)[k], n - 1 - (int64_t)k, m), bc[k]);
        return out;
    }
    FPart comm(const Job &J) {
        uint32_t m = J.m;
        int64_t i = J.i, j = J.j, p = J.p, q = J.q;
        uint32_t Gi = gen_keys.at(i), Gj = gen_keys.at(j);
        ulong minus = nmod_neg(1, mod);
        FPart e;
        adds(e, act_N_sym(Gi, p, f(j, q, m)), 1);
        adds(e, F_vec(Gi, p, act(0, Gj, q, m)), 1);
        adds(e, act_N_sym(Gj, q, f(i, p, m)), minus);
        adds(e, F_vec(Gj, q, act(0, Gi, p, m)), minus);
        const std::vector<SparseMod> &op = opes.at((size_t)i * h.size() + j);
        for (size_t k = 0; k < op.size(); ++k) {
            if (op[k].empty()) continue;
            ulong c = 0;
            if (binom(p, (int64_t)k, c)) c = nmod_neg(c, mod);
            adds(e, F_el(op[k], p + q - (int64_t)k, m), c);
        }
        return e;
    }
};

}  // namespace vae
