"""Phase 2A Strict Oracle Tests: Univariate `Dup` Engine (`ZZ[x]`/`QQ[x]` GCD, `sqf_list`, `factor`).

Verifies EXACT irreducible multiset equality against `sympy.factor_list`, `sympy.sqf_list`,
and `sympy.gcd` — never merely `expand(res) == p`!
"""

from __future__ import annotations

from collections import Counter
import os

import pytest
import rsym
import sympy as sp
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


def _assert_factor_list_eq(r_expr: rsym.Expr, sp_expr, sx: sp.Symbol, kind: str = "factor"):
    if kind == "factor":
        rc, rlist = r_expr.factor_list()
        sc, slist = sp.factor_list(sp_expr, sx)
        r_factored = r_expr.factor()
        assert sp.expand(r_factored.to_sympy(evaluate=False) - sp_expr) == 0
    else:
        rc, rlist = r_expr.sqf_list()
        sc, slist = sp.sqf_list(sp_expr, sx)

    assert rc.to_sympy(evaluate=False) == sc, f"{kind} coeff mismatch: {rc} vs {sc} for {sp_expr}"
    r_counter = Counter(
        (tuple(sp.Poly(f.to_sympy(evaluate=False), sx, domain="ZZ").all_coeffs()), m)
        for f, m in rlist
    )
    s_counter = Counter(
        (tuple(sp.Poly(f, sx, domain="ZZ").all_coeffs()), m)
        for f, m in slist
    )
    assert r_counter == s_counter, f"{kind} multiset mismatch for {sp_expr}:\n  rsym:  {r_counter}\n  sympy: {s_counter}"


def _build_dup_zz_in_ctx(ctx: rsym.Context, rx: rsym.Expr, coeffs: list[int]) -> rsym.Expr:
    acc = ctx.int(0)
    for deg, c in enumerate(coeffs):
        if c != 0:
            acc = acc + ctx.int(c) * (rx**deg if deg > 0 else 1)
    return acc


def _build_dup_zz_in_sp(sx: sp.Symbol, coeffs: list[int]):
    acc = sp.Integer(0)
    for deg, c in enumerate(coeffs):
        if c != 0:
            acc += sp.Integer(c) * (sx**deg if deg > 0 else 1)
    return acc


def test_swinnerton_dyer_killer_tests():
    sx = sp.Symbol("x")
    ctx = rsym.Context()
    rx = ctx.symbol("x")

    for k in (3, 4, 5):
        sd_sp = sp.swinnerton_dyer_poly(k, sx)
        sd_r = ctx.from_sympy(sd_sp)
        _assert_factor_list_eq(sd_r, sd_sp, sx, "factor")
        _assert_factor_list_eq(sd_r, sd_sp, sx, "sqf")

    # Composite containing Swinnerton-Dyer S_3 + non-monic repeated factors
    s3_sp = sp.swinnerton_dyer_poly(3, sx)
    combo_sp = sp.expand(-6 * s3_sp * (2 * sx - 3) ** 2 * (sx**2 + 1))
    combo_r = ctx.from_sympy(combo_sp)
    _assert_factor_list_eq(combo_r, combo_sp, sx, "factor")
    _assert_factor_list_eq(combo_r, combo_sp, sx, "sqf")


@pytest.mark.parametrize("n", [6, 8, 12, 15, 18, 24, 30, 36, 48])
def test_cyclotomic_factor_list(n: int):
    sx = sp.Symbol("x")
    sp_expr = sx**n - 1
    ctx = rsym.Context()
    r_expr = ctx.symbol("x") ** n - 1
    _assert_factor_list_eq(r_expr, sp_expr, sx, "factor")


def test_high_multiplicity_qq_and_big_coeffs():
    sx = sp.Symbol("x")
    ctx = rsym.Context()
    rx = ctx.symbol("x")

    cases = [
        sp.Integer(0),
        sp.Integer(6),
        sp.Integer(-6),
        sp.Rational(-2, 3),
        sp.expand((sx - 1) ** 5 * (sx**2 + 1) ** 3 * (2 * sx + 3) ** 4),
        sp.expand(-6 * (sx**2 - 1) ** 3),
        sp.expand(sp.Rational(-2, 3) * sx**3 + sp.Rational(4, 3) * sx**2 - sp.Rational(2, 3) * sx),
        sp.expand(sp.Rational(1, 6) * (2 * sx + 1) ** 2 * (3 * sx - 2)),
        sp.expand((10**25 * sx + 7) * (3 * sx**2 - 10**25 + 1)),
        sp.expand(sx**4 * (sx**2 - 2) * (sx**2 + 3)),
    ]
    for sp_e in cases:
        r_e = ctx.from_sympy(sp_e)
        _assert_factor_list_eq(r_e, sp_e, sx, "factor")
        _assert_factor_list_eq(r_e, sp_e, sx, "sqf")


def test_gcd_edge_cases_and_errors():
    sx, sy = sp.symbols("x y")
    ctx = rsym.Context()
    rx, ry = ctx.symbol("x"), ctx.symbol("y")

    pairs = [
        (sp.Integer(0), sp.Integer(0)),
        (sp.Integer(0), -3 * sx - 3),
        (-6 * sx - 6, -9 * sx - 9),
        (6 * sx**2 - 6, 9 * sx**2 - 18 * sx + 9),
        (sp.Rational(1, 2) * (2 * sx + 1) * (sx - 1), sp.Rational(1, 3) * (2 * sx + 1)),
        (sp.Rational(1, 2) * sx + sp.Rational(1, 4), sp.Rational(1, 3) * sx + sp.Rational(1, 6)),
        (sp.Integer(12), sp.Integer(18)),
        (sp.Rational(1, 2), sp.Rational(1, 3)),
    ]
    for a_sp, b_sp in pairs:
        a_r, b_r = ctx.from_sympy(a_sp), ctx.from_sympy(b_sp)
        g_r = ctx.gcd(a_r, b_r)
        g_sp = sp.gcd(a_sp, b_sp)
        assert sp.expand(g_r.to_sympy(evaluate=False) - g_sp) == 0, f"gcd mismatch for ({a_sp}, {b_sp}): {g_r} vs {g_sp}"

    # Phase 2B supports multivariate GCD/factor; non-commutative is still rejected cleanly
    assert sp.expand((rx + ry).factor().to_sympy(evaluate=True) - (sx + sy)) == 0
    assert sp.expand(ctx.gcd(rx + ry, rx).to_sympy(evaluate=True) - sp.Integer(1)) == 0
    rA = ctx.symbol("A", commutative=False)
    with pytest.raises(ValueError):
        (rA + rx).factor()
    with pytest.raises(ValueError):
        ctx.gcd(rA + rx, rx)


_poly_zz = st.lists(st.integers(min_value=-6, max_value=6), min_size=1, max_size=5).filter(lambda cs: any(c != 0 for c in cs))
_mult = st.integers(min_value=1, max_value=3)


_ENV_FUZZ_2A = os.environ.get("RSYM_FUZZ_EXAMPLES")
_FUZZ_2A_ZZ = max(250, int(_ENV_FUZZ_2A) // 2) if _ENV_FUZZ_2A else 25
_FUZZ_2A_QQ = max(150, int(_ENV_FUZZ_2A) // 3) if _ENV_FUZZ_2A else 15


@settings(max_examples=_FUZZ_2A_ZZ, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(factors=st.lists(st.tuples(_poly_zz, _mult), min_size=1, max_size=4))
def test_fuzz_factor_and_sqf_zz(factors):
    sx = sp.Symbol("x")
    ctx = rsym.Context()
    rx = ctx.symbol("x")

    sp_e = sp.Integer(1)
    r_e = ctx.int(1)
    for cs, m in factors:
        sp_e *= _build_dup_zz_in_sp(sx, cs) ** m
        r_e = r_e * _build_dup_zz_in_ctx(ctx, rx, cs) ** m
    sp_e = sp.expand(sp_e)
    r_e = r_e.expand()
    if sp.Poly(sp_e, sx).degree() > 14:
        return
    _assert_factor_list_eq(r_e, sp_e, sx, "sqf")
    _assert_factor_list_eq(r_e, sp_e, sx, "factor")


@settings(max_examples=_FUZZ_2A_QQ, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    factors=st.lists(st.tuples(_poly_zz, _mult), min_size=1, max_size=3),
    num=st.integers(min_value=-7, max_value=7).filter(lambda v: v != 0),
    den=st.integers(min_value=1, max_value=7),
)
def test_fuzz_factor_qq(factors, num, den):
    sx = sp.Symbol("x")
    ctx = rsym.Context()
    rx = ctx.symbol("x")

    sp_e = sp.Rational(num, den)
    r_e = ctx.rat(num, den)
    for cs, m in factors:
        sp_e *= _build_dup_zz_in_sp(sx, cs) ** m
        r_e = r_e * _build_dup_zz_in_ctx(ctx, rx, cs) ** m
    sp_e = sp.expand(sp_e)
    r_e = r_e.expand()
    _assert_factor_list_eq(r_e, sp_e, sx, "sqf")
    _assert_factor_list_eq(r_e, sp_e, sx, "factor")


@settings(max_examples=_FUZZ_2A_QQ, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(common=_poly_zz, a=_poly_zz, b=_poly_zz, use_qq=st.booleans())
def test_fuzz_gcd_zz_qq(common, a, b, use_qq):
    sx = sp.Symbol("x")
    ctx = rsym.Context()
    rx = ctx.symbol("x")

    c_sp, a_sp, b_sp = (_build_dup_zz_in_sp(sx, p) for p in (common, a, b))
    c_r, a_r, b_r = (_build_dup_zz_in_ctx(ctx, rx, p) for p in (common, a, b))

    f_sp, g_sp = sp.expand(c_sp * a_sp), sp.expand(c_sp * b_sp)
    f_r, g_r = (c_r * a_r).expand(), (c_r * b_r).expand()
    if use_qq:
        f_sp, g_sp = sp.expand(f_sp * sp.Rational(1, 3)), sp.expand(g_sp * sp.Rational(1, 5))
        f_r, g_r = (f_r * ctx.rat(1, 3)).expand(), (g_r * ctx.rat(1, 5)).expand()

    got = ctx.gcd(f_r, g_r).to_sympy(evaluate=False)
    ref = sp.gcd(f_sp, g_sp)
    assert sp.expand(got - ref) == 0, f"gcd mismatch: {got} vs {ref}"
