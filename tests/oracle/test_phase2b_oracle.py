"""Phase 2B Strict Oracle Tests: Multivariate GCD, Wang `factor`, `lcm`, `cancel`, `together`, `apart`,
and transcendental generators (`sin(x)^2 - 1`, `exp(2*x) - 1`).

Verifies EXACT irreducible multiset equality against `sympy.factor_list` using
`sp.Poly(..., *gens, domain='ZZ').terms()` — never merely `expand(res) == p`!
"""

from __future__ import annotations

from collections import Counter
import os

import pytest
import rsym
import sympy as sp
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


def _poly_sig(expr, gens):
    p = sp.Poly(sp.expand(expr), *gens, domain="ZZ")
    return tuple(sorted(p.terms()))


def _assert_multi_factor_list_eq(r_expr: rsym.Expr, sp_expr, gens, kind: str = "factor"):
    if kind == "factor":
        rc, rlist = r_expr.factor_list()
        sc, slist = sp.factor_list(sp_expr, *gens)
        r_fac = r_expr.factor()
        assert sp.expand(r_fac.to_sympy(evaluate=True) - sp_expr) == 0
    else:
        rc, rlist = r_expr.sqf_list()
        sc, slist = sp.sqf_list(sp_expr, *gens)

    assert rc.to_sympy(evaluate=True) == sc, f"{kind} coeff mismatch for {sp_expr}: {rc} vs {sc}"
    r_counter = Counter((_poly_sig(f.to_sympy(evaluate=True), gens), m) for f, m in rlist)
    s_counter = Counter((_poly_sig(f, gens), m) for f, m in slist)
    assert r_counter == s_counter, f"{kind} multiset mismatch for {sp_expr}:\n  rsym:  {r_counter}\n  sympy: {s_counter}"


def test_wang_non_monic_lc_killer_tests():
    sx, sy, sz = sp.symbols("x y z")
    ctx = rsym.Context()

    cases = [
        sp.expand((sx * sy + 1) * (sx * sz + sy) * (sy * sz + sx)),
        sp.expand((sx**2 * sy + sz) * (sy**2 * sz + sx) * (sz**2 * sx + sy)),
        sp.expand((sx + sy + sz) ** 3 - (sx**3 + sy**3 + sz**3)),
        sp.expand((sx * sy + 1) * (sx * sy + 2) * (sx + sy)),
        sp.expand(-6 * (sx * sy + 1) ** 2 * (sx * sz - sy) ** 2),
        sp.expand(sp.Rational(1, 6) * (2 * sx + sy) * (3 * sx - 2 * sy) * (sx + sy + sz)),
    ]
    for sp_e in cases:
        r_e = ctx.from_sympy(sp_e)
        _assert_multi_factor_list_eq(r_e, sp_e, (sx, sy, sz), "factor")
        _assert_multi_factor_list_eq(r_e, sp_e, (sx, sy, sz), "sqf")


def test_transcendental_generators():
    sx = sp.Symbol("x")
    ctx = rsym.Context()
    rx = ctx.symbol("x")

    # factor(sin(x)^2 - 1) -> (sin(x) - 1)*(sin(x) + 1)
    f_sin = (ctx.sin(rx) ** 2 - 1).factor()
    assert sp.expand(f_sin.to_sympy(evaluate=True) - (sp.sin(sx) ** 2 - 1)) == 0
    assert "sin(x) - 1" in str(f_sin) and "sin(x) + 1" in str(f_sin)

    # factor(exp(2*x) - 1) -> (exp(x) - 1)*(exp(x) + 1)
    f_exp = (ctx.exp(2 * rx) - 1).factor()
    assert sp.simplify(f_exp.to_sympy(evaluate=True) - (sp.exp(2 * sx) - 1)) == 0
    assert "exp(x) - 1" in str(f_exp) and "exp(x) + 1" in str(f_exp)

    # factor(sin(x)^2 - cos(x)^2) -> (sin(x) - cos(x))*(sin(x) + cos(x))
    f_sc = (ctx.sin(rx) ** 2 - ctx.cos(rx) ** 2).factor()
    assert sp.expand(f_sc.to_sympy(evaluate=True) - (sp.sin(sx) ** 2 - sp.cos(sx) ** 2)) == 0
    assert len((ctx.sin(rx) ** 2 - ctx.cos(rx) ** 2).factor_list()[1]) == 2

    # cancel((sin(x)^2 - 1) / (sin(x) - 1)) -> sin(x) + 1
    c_sin = ((ctx.sin(rx) ** 2 - 1) / (ctx.sin(rx) - 1)).cancel()
    assert sp.expand(c_sin.to_sympy(evaluate=True) - (sp.sin(sx) + 1)) == 0


def test_multivariate_gcd_lcm_cancel_together_apart():
    sx, sy, sz = sp.symbols("x y z")
    ctx = rsym.Context()
    rx, ry, rz = ctx.symbol("x"), ctx.symbol("y"), ctx.symbol("z")

    # GCD & LCM
    a_sp = sp.expand(-6 * (sx * sy + sz) * (sx + sy))
    b_sp = sp.expand(9 * (sx * sy + sz) * (sx - sy))
    a_r, b_r = ctx.from_sympy(a_sp), ctx.from_sympy(b_sp)
    assert sp.expand(ctx.gcd(a_r, b_r).to_sympy(evaluate=True) - sp.gcd(a_sp, b_sp)) == 0
    got_lcm = sp.expand(ctx.lcm(a_r, b_r).to_sympy(evaluate=True))
    ref_lcm = sp.expand(sp.lcm(a_sp, b_sp))
    assert got_lcm == ref_lcm or got_lcm == -ref_lcm
    assert sp.expand(ctx.lcm(-6 * rx, 9 * rx**2).to_sympy(evaluate=True) - sp.lcm(-6 * sx, 9 * sx**2)) == 0
    # Non-common variable GCD edge cases (previously triggered modular GCD loop bug)
    assert sp.expand(ctx.gcd(rx * ry + 1, rx + 1).to_sympy(evaluate=True) - sp.Integer(1)) == 0
    assert sp.expand(ctx.gcd((rx + 1) * ry + rx + 1, rx**2 - 1).to_sympy(evaluate=True) - (sx + 1)) == 0

    # cancel & together
    cancel_cases = [
        (rx**2 - ry**2) / (rx**3 - ry**3),
        (rx + 1) / (-rx**2 + 1),
        (1 / (rx - 1) - 1 / (rx + 1)) / (1 / (rx**2 - 1)),
        ((rx + ry) ** 2 - rz**2) / (rx + ry + rz),
        (1 / rx + 1 / ry) ** 2,
        (rx**(-1) + ry**(-1)) / (rx**(-2) - ry**(-2)),
    ]
    for rc in cancel_cases:
        sp_e = rc.to_sympy(evaluate=True)
        got_c = rc.cancel().to_sympy(evaluate=True)
        ref_c = sp.cancel(sp_e)
        assert sp.simplify(got_c - ref_c) == 0, f"cancel mismatch: {got_c} vs {ref_c}"

    tog = (1 / rx + 1 / (rx + 1)).together().to_sympy(evaluate=True)
    assert sp.simplify(tog - sp.together(1 / sx + 1 / (sx + 1))) == 0

    # apart
    apart_cases = [
        1 / (rx**2 - 1),
        (rx**4 + 1) / (rx * (rx - 1) ** 2 * (rx**2 + 1)),
        (3 * rx**2 + 2 * rx + 1) / ((rx - 2) * (rx + 3) ** 2),
        (rx**2 + 1) / (rx**2 - 1),
        1 / ((rx**2 + 1) ** 2 * (rx - 1)),
        1 / (rx**3 + 1),
        1 / (rx**4 + 1),
    ]
    for ra in apart_cases:
        sp_e = ra.to_sympy(evaluate=True)
        got_a = ra.apart(rx).to_sympy(evaluate=True)
        ref_a = sp.apart(sp_e, sx)
        assert sp.cancel(got_a - ref_a) == 0, f"apart mismatch: {got_a} vs {ref_a}"


def _build_mv_poly(ctx, vars_r, vars_s, terms):
    rs = ctx.int(0)
    ss = sp.Integer(0)
    for c, exps in terms:
        if c == 0:
            continue
        tr = ctx.int(c)
        ts = sp.Integer(c)
        for vi, e in enumerate(exps):
            if e > 0:
                tr = tr * (vars_r[vi] ** e)
                ts = ts * (vars_s[vi] ** e)
        rs = rs + tr
        ss = ss + ts
    return rs.expand(), sp.expand(ss)


_mv_term_2 = st.tuples(st.integers(-3, 3), st.lists(st.integers(0, 2), min_size=2, max_size=2))
_mv_poly_2 = st.lists(_mv_term_2, min_size=1, max_size=4)


_ENV_FUZZ_2B = os.environ.get("RSYM_FUZZ_EXAMPLES")
_FUZZ_2B_MAIN = max(120, int(_ENV_FUZZ_2B) // 4) if _ENV_FUZZ_2B else 15
_FUZZ_2B_RAT = max(80, int(_ENV_FUZZ_2B) // 5) if _ENV_FUZZ_2B else 10


@settings(max_examples=_FUZZ_2B_MAIN, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(f1=_mv_poly_2, f2=_mv_poly_2, f3=_mv_poly_2)
def test_fuzz_mv_gcd_and_lcm(f1, f2, f3):
    sx, sy = sp.symbols("x y")
    ctx = rsym.Context()
    rx, ry = ctx.symbol("x"), ctx.symbol("y")
    rc, sc = _build_mv_poly(ctx, (rx, ry), (sx, sy), f1)
    ra, sa = _build_mv_poly(ctx, (rx, ry), (sx, sy), f2)
    rb, sb = _build_mv_poly(ctx, (rx, ry), (sx, sy), f3)
    rf, sf = (rc * ra).expand(), sp.expand(sc * sa)
    rg, sg = (rc * rb).expand(), sp.expand(sc * sb)
    assert sp.expand(ctx.gcd(rf, rg).to_sympy(evaluate=True) - sp.gcd(sf, sg)) == 0
    got_l = sp.expand(ctx.lcm(rf, rg).to_sympy(evaluate=True))
    ref_l = sp.expand(sp.lcm(sf, sg))
    assert got_l == ref_l or got_l == -ref_l


@settings(max_examples=_FUZZ_2B_MAIN, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(f1=_mv_poly_2, f2=_mv_poly_2)
def test_fuzz_mv_factor_list(f1, f2):
    sx, sy = sp.symbols("x y")
    ctx = rsym.Context()
    rx, ry = ctx.symbol("x"), ctx.symbol("y")
    r1, s1 = _build_mv_poly(ctx, (rx, ry), (sx, sy), f1)
    r2, s2 = _build_mv_poly(ctx, (rx, ry), (sx, sy), f2)
    rp, sp_e = (r1 * r2).expand(), sp.expand(s1 * s2)
    if sp_e == 0:
        return
    _assert_multi_factor_list_eq(rp, sp_e, (sx, sy), "factor")


@settings(max_examples=_FUZZ_2B_RAT, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    roots=st.lists(st.integers(-4, 4), min_size=1, max_size=4),
    num_c=st.lists(st.integers(-3, 3), min_size=1, max_size=4),
)
def test_fuzz_cancel_and_apart(roots, num_c):
    sx = sp.Symbol("x")
    ctx = rsym.Context()
    rx = ctx.symbol("x")

    den_r, den_s = ctx.int(1), sp.Integer(1)
    for r in roots:
        den_r = den_r * (rx - r)
        den_s = den_s * (sx - r)
    num_r, num_s = ctx.int(0), sp.Integer(0)
    for d, c in enumerate(num_c):
        num_r = num_r + ctx.int(c) * (rx**d)
        num_s = num_s + sp.Integer(c) * (sx**d)

    got_c = (num_r / den_r).cancel().to_sympy(evaluate=True)
    ref_c = sp.cancel(num_s / den_s)
    assert sp.cancel(got_c - ref_c) == 0

    got_a = (num_r / den_r).apart(rx).to_sympy(evaluate=True)
    ref_a = sp.apart(num_s / den_s, sx)
    assert sp.cancel(got_a - ref_a) == 0
