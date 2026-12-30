"""Phase 2C Strict Oracle Tests: Reduced Gröbner Bases & `reduced(f, G)` over QQ.

A reduced monic Gröbner basis is mathematically UNIQUE for a given ideal and monomial
ordering. Every test asserts EXACT element-by-element equality against
`sympy.groebner(..., order=..., domain='QQ')`.
"""

from __future__ import annotations

import os
import pytest
import rsym
import sympy as sp
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


def _assert_groebner_exact_eq(r_gb, sp_gb, gens, order: str):
    r_exprs = [g.as_expr() if hasattr(g, "as_expr") else g for g in r_gb]
    assert len(r_exprs) == len(sp_gb.polys), (
        f"Gröbner basis length mismatch ({order}): rsym={len(r_exprs)} vs sympy={len(sp_gb.polys)}\n"
        f"  rsym:  {r_exprs}\n"
        f"  sympy: {[p.as_expr() for p in sp_gb.polys]}"
    )
    for i, (re, sp_p) in enumerate(zip(r_exprs, sp_gb.polys)):
        rp = sp.Poly(re.to_sympy(evaluate=True), *gens, domain="QQ")
        sp_cmp = sp.Poly(sp_p.as_expr(), *gens, domain="QQ")
        assert rp == sp_cmp, (
            f"Gröbner element #{i} mismatch ({order}):\n"
            f"  rsym:  {rp}\n"
            f"  sympy: {sp_cmp}"
        )


def _assert_reduced_valid(f_sp, g_sp_list, q_r_list, r_r, gens, order: str):
    assert len(q_r_list) == len(g_sp_list)
    q_sp = [q.to_sympy(evaluate=True) for q in q_r_list]
    r_sp = r_r.to_sympy(evaluate=True)
    rebuilt = sum(qi * gi for qi, gi in zip(q_sp, g_sp_list)) + r_sp
    assert sp.expand(f_sp - rebuilt) == 0, f"reduced identity failed: {f_sp} != {rebuilt}"

    # Verify no term of r is divisible by any LM(g_i).
    if sp.expand(r_sp) != 0:
        r_poly = sp.Poly(r_sp, *gens, domain="QQ")
        lms = [sp.Poly(g, *gens, domain="QQ").LM(order=order) for g in g_sp_list]
        for monom, _ in r_poly.terms(order=order):
            for lm in lms:
                assert not all(a >= b for a, b in zip(monom, lm)), (
                    f"remainder term {monom} is divisible by LM {lm} in {r_poly}"
                )


def _katsura(n: int):
    xs = sp.symbols(f"x0:{n+1}")
    eqs = [xs[0] + 2 * sum(xs[1:]) - 1]
    for i in range(n):
        s = sum(xs[abs(j)] * xs[abs(i - j)] for j in range(-n, n + 1) if abs(i - j) <= n)
        eqs.append(sp.expand(s - xs[i]))
    return eqs, xs


def _cyclic(n: int):
    xs = sp.symbols(f"x0:{n}")
    eqs = [
        sp.expand(sum(sp.Mul(*[xs[(i + j) % n] for j in range(k)]) for i in range(n)))
        for k in range(1, n)
    ]
    eqs.append(sp.Mul(*xs) - 1)
    return eqs, xs


def _trinks1():
    b, s, t, z, p, w = sp.symbols("b s t z p w")
    eqs = [
        45 * p + 35 * s - 165 * b - 36,
        35 * p + 40 * z + 25 * t - 27 * s,
        15 * w + 25 * p * s + 30 * z - 18 * t - 165 * b**2,
        -9 * w + 15 * p * t + 20 * z * s,
        w * p + 2 * z * t - 11 * b**3,
        99 * w - 11 * s * b + 3 * b**2,
    ]
    return eqs, (w, p, z, t, s, b)


def _trinks2():
    b, s, t, z, p, w = sp.symbols("b s t z p w")
    eqs = [
        45 * p + 35 * s - 165 * b - 36,
        35 * p + 40 * z + 25 * t - 27 * s,
        15 * w + 25 * p * s + 30 * z - 18 * t - 165 * b**2,
        -9 * w + 15 * p * t + 20 * z * s,
        w * p + 2 * z * t - 11 * b**3,
        99 * w - 11 * s * b + 3 * b**2,
        b**2 + 33 * s * b + 50 * t - 18 * w,
    ]
    return eqs, (w, p, z, t, s, b)


def _noon3():
    x, y, z = sp.symbols("x y z")
    eqs = [
        x * y**2 + x * z**2 - sp.Rational(11, 10) * x + 1,
        y * x**2 + y * z**2 - sp.Rational(11, 10) * y + 1,
        z * x**2 + z * y**2 - sp.Rational(11, 10) * z + 1,
    ]
    return eqs, (x, y, z)


@pytest.mark.parametrize(
    "name,builder,order",
    [
        ("Katsura-3", lambda: _katsura(3), "grevlex"),
        ("Katsura-4", lambda: _katsura(4), "grevlex"),
        ("Katsura-5", lambda: _katsura(5), "grevlex"),
        ("Cyclic-4-grevlex", lambda: _cyclic(4), "grevlex"),
        ("Cyclic-4-lex", lambda: _cyclic(4), "lex"),
        ("Cyclic-5-grevlex", lambda: _cyclic(5), "grevlex"),
        ("Trinks-1-grevlex", _trinks1, "grevlex"),
        ("Trinks-1-lex", _trinks1, "lex"),
        ("Trinks-2-grevlex", _trinks2, "grevlex"),
        ("Trinks-2-lex", _trinks2, "lex"),
        ("Noon-3-grevlex", _noon3, "grevlex"),
    ],
)
def test_classic_posso_systems(name, builder, order):
    eqs, vs = builder()
    ctx = rsym.Context()
    r_vs = [ctx.from_sympy(v) for v in vs]
    r_eqs = [ctx.from_sympy(e) for e in eqs]

    r_gb = ctx.groebner(r_eqs, r_vs, order=order)
    sp_gb = sp.groebner(eqs, *vs, order=order, domain="QQ")
    _assert_groebner_exact_eq(r_gb, sp_gb, vs, order)


def test_linear_zero_unit_poly_and_budget():
    sx, sy, sz = sp.symbols("x y z")
    ctx = rsym.Context()
    rx, ry, rz = ctx.symbol("x"), ctx.symbol("y"), ctx.symbol("z")

    # Linear system (RREF)
    lin_sp = [2 * sx + sy - sz - 8, -3 * sx - sy + 2 * sz + 11, -2 * sx + sy + 2 * sz + 3]
    lin_r = [ctx.from_sympy(e) for e in lin_sp]
    _assert_groebner_exact_eq(
        ctx.groebner(lin_r, rx, ry, rz, order="lex"),
        sp.groebner(lin_sp, sx, sy, sz, order="lex", domain="QQ"),
        (sx, sy, sz),
        "lex",
    )

    # Inconsistent ideal [x - 1, x - 2] -> [1]
    unit_gb = ctx.groebner([rx - 1, rx - 2], rx, ry, order="grevlex")
    _assert_groebner_exact_eq(
        unit_gb,
        sp.groebner([sx - 1, sx - 2], sx, sy, order="grevlex", domain="QQ"),
        (sx, sy),
        "grevlex",
    )

    # Zero ideal [0] -> [] (matches SymPy 1.14)
    zero_gb = ctx.groebner([ctx.int(0)], rx, ry, order="grevlex")
    sp_zero = sp.groebner([0], sx, sy, order="grevlex", domain="QQ")
    assert len(zero_gb) == 0 and len(sp_zero.polys) == 0

    # Poly-level API + Poly.reduced()
    p1 = ctx.poly(rx**2 + ry - 1, [rx, ry], domain="QQ", order="grevlex")
    p2 = ctx.poly(ry**2 - rx, [rx, ry], domain="QQ", order="grevlex")
    p_gb = rsym.groebner([p1, p2])
    assert all(hasattr(g, "as_expr") for g in p_gb)
    sp_gb = sp.groebner([sx**2 + sy - 1, sy**2 - sx], sx, sy, order="grevlex", domain="QQ")
    _assert_groebner_exact_eq(p_gb, sp_gb, (sx, sy), "grevlex")

    pf = ctx.poly(rx**3 + ry**3, [rx, ry], domain="QQ", order="grevlex")
    pq, pr = pf.reduced(p_gb)
    _assert_reduced_valid(
        sx**3 + sy**3,
        [g.as_expr().to_sympy(evaluate=True) for g in p_gb],
        [q.as_expr() for q in pq],
        pr.as_expr(),
        (sx, sy),
        "grevlex",
    )

    # DoS budget: max_steps and max_basis raise MemoryError
    c4_sp, c4_vs = _cyclic(4)
    c4_r = [ctx.from_sympy(e) for e in c4_sp]
    c4_rvs = [ctx.from_sympy(v) for v in c4_vs]
    with pytest.raises(MemoryError):
        ctx.groebner(c4_r, c4_rvs, order="grevlex", max_steps=3)
    with pytest.raises(MemoryError):
        ctx.groebner(c4_r, c4_rvs, order="grevlex", max_basis=3)


def test_m128_and_flat_packing_via_python():
    # 10 variables (> 8 lanes -> M128 for grevlex)
    n = 10
    vs_sp = sp.symbols(f"v0:{n}")
    ctx = rsym.Context()
    vs_r = [ctx.from_sympy(v) for v in vs_sp]
    eqs_sp = [vs_sp[i] + vs_sp[(i + 1) % n] - (i + 1) if i < n - 1 else vs_sp[0] - 1 for i in range(n)]
    eqs_r = [ctx.from_sympy(e) for e in eqs_sp]
    _assert_groebner_exact_eq(
        ctx.groebner(eqs_r, vs_r, order="grevlex"),
        sp.groebner(eqs_sp, *vs_sp, order="grevlex", domain="QQ"),
        vs_sp,
        "grevlex",
    )

    # High degree (> 127 -> MFlat)
    sx, sy = sp.symbols("x y")
    rx, ry = ctx.symbol("x"), ctx.symbol("y")
    hi_sp = [sx**140 - sy, sy - 1]
    hi_r = [rx**140 - ry, ry - 1]
    _assert_groebner_exact_eq(
        ctx.groebner(hi_r, rx, ry, order="grevlex"),
        sp.groebner(hi_sp, sx, sy, order="grevlex", domain="QQ"),
        (sx, sy),
        "grevlex",
    )


def test_reduced_ideal_membership_and_zero_divisor():
    sx, sy, sz = sp.symbols("x y z")
    ctx = rsym.Context()
    rx, ry, rz = ctx.symbol("x"), ctx.symbol("y"), ctx.symbol("z")

    gens_sp = [sx**2 + sy - 1, sy**2 + sz - 1, sz**2 - 1]
    gens_r = [ctx.from_sympy(e) for e in gens_sp]
    gb_r = ctx.groebner(gens_r, rx, ry, rz, order="grevlex")
    gb_sp = [g.to_sympy(evaluate=True) for g in gb_r]

    # Member of ideal -> remainder == 0
    f_mem = (rx + ry) * gens_r[0] + (rz - 2) * gens_r[1]
    qs, rem = ctx.reduced(f_mem, gb_r, rx, ry, rz, order="grevlex")
    assert rem.to_sympy(evaluate=True) == 0
    _assert_reduced_valid(f_mem.to_sympy(evaluate=True), gb_sp, qs, rem, (sx, sy, sz), "grevlex")

    # Non-member -> remainder != 0 and irreducible mod LM(G)
    f_non = rx**3 + ry**3 + rz**3
    qs2, rem2 = ctx.reduced(f_non, gb_r, rx, ry, rz, order="grevlex")
    assert rem2.to_sympy(evaluate=True) != 0
    _assert_reduced_valid(f_non.to_sympy(evaluate=True), gb_sp, qs2, rem2, (sx, sy, sz), "grevlex")

    # Zero divisor raises ZeroDivisionError
    with pytest.raises(ZeroDivisionError):
        ctx.reduced(rx + 1, [ctx.int(0)], rx, ry, order="grevlex")


_term_2v = st.tuples(st.integers(-3, 3), st.integers(0, 2), st.integers(0, 2))
_poly_2v = st.lists(_term_2v, min_size=1, max_size=3)
_term_3v = st.tuples(st.integers(-2, 2), st.integers(0, 1), st.integers(0, 1), st.integers(0, 1))
_poly_3v = st.lists(_term_3v, min_size=1, max_size=3)


_ENV_FUZZ_2C = os.environ.get("RSYM_FUZZ_EXAMPLES")
_FUZZ_2C_2V = max(120, int(_ENV_FUZZ_2C) // 4) if _ENV_FUZZ_2C else 15
_FUZZ_2C_3V = max(90, int(_ENV_FUZZ_2C) // 5) if _ENV_FUZZ_2C else 10


@settings(max_examples=_FUZZ_2C_2V, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    p1=_poly_2v,
    p2=_poly_2v,
    order=st.sampled_from(["lex", "grlex", "grevlex"]),
)
def test_fuzz_groebner_2var(p1, p2, order):
    sx, sy = sp.symbols("x y")
    ctx = rsym.Context()
    rx, ry = ctx.symbol("x"), ctx.symbol("y")

    def build(terms):
        re, se = ctx.int(0), sp.Integer(0)
        for c, ex, ey in terms:
            if c == 0:
                continue
            re = re + ctx.int(c) * (rx**ex) * (ry**ey)
            se = se + sp.Integer(c) * (sx**ex) * (sy**ey)
        return re.expand(), sp.expand(se)

    r1, s1 = build(p1)
    r2, s2 = build(p2)
    r_gb = ctx.groebner([r1, r2], rx, ry, order=order)
    sp_gb = sp.groebner([s1, s2], sx, sy, order=order, domain="QQ")
    _assert_groebner_exact_eq(r_gb, sp_gb, (sx, sy), order)

    if len(r_gb) > 0:
        f_r = (rx**2 + ry + 1).expand()
        qs, rem = ctx.reduced(f_r, r_gb, rx, ry, order=order)
        _assert_reduced_valid(
            sx**2 + sy + 1,
            [g.to_sympy(evaluate=True) for g in r_gb],
            qs,
            rem,
            (sx, sy),
            order,
        )


@settings(max_examples=_FUZZ_2C_3V, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    p1=_poly_3v,
    p2=_poly_3v,
    p3=_poly_3v,
    order=st.sampled_from(["lex", "grlex", "grevlex"]),
)
def test_fuzz_groebner_3var(p1, p2, p3, order):
    sx, sy, sz = sp.symbols("x y z")
    ctx = rsym.Context()
    rx, ry, rz = ctx.symbol("x"), ctx.symbol("y"), ctx.symbol("z")

    def build(terms):
        re, se = ctx.int(0), sp.Integer(0)
        for c, ex, ey, ez in terms:
            if c == 0:
                continue
            re = re + ctx.int(c) * (rx**ex) * (ry**ey) * (rz**ez)
            se = se + sp.Integer(c) * (sx**ex) * (sy**ey) * (sz**ez)
        return re.expand(), sp.expand(se)

    r_eqs, s_eqs = zip(*(build(p) for p in (p1, p2, p3)))
    r_gb = ctx.groebner(list(r_eqs), rx, ry, rz, order=order)
    sp_gb = sp.groebner(list(s_eqs), sx, sy, sz, order=order, domain="QQ")
    _assert_groebner_exact_eq(r_gb, sp_gb, (sx, sy, sz), order)
