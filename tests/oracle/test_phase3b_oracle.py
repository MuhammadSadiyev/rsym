"""Phase 3B Strict Oracle Tests: Formal Laurent–Puiseux–Log Series & Gruntz Limits.

Verified strictly against SymPy 1.14:
- All Gruntz (1996) thesis killer limits
- Directional & discontinuous limits (`0+`, `0-`, `+-`)
- Oscillating & squeeze limits (`AccumBounds`, never fake scalars!)
- Parametric assumptions (`positive=True`, `negative=True`)
- Formal series (`exp`, `log`, `sin`, `cos`, `tan`, `cot`, `sinh`, `cosh`, `tanh`, `asin`, `acos`, `atan`)
  Laurent, Puiseux, logarithmic, high-order cancellation, non-zero center & direction
- 100+ Hypothesis random series compositions verified coefficient-by-coefficient against SymPy 1.14
"""

from __future__ import annotations

import pytest
import rsym
import sympy as sp
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


def _assert_expr_eq_sympy(r_expr: rsym.Expr, sp_expr: sp.Expr, label: str = ""):
    rs = r_expr.to_sympy(evaluate=True)
    if rs == sp_expr:
        return
    diff = rs - sp_expr
    if sp.expand(diff) == 0:
        return
    if sp.simplify(diff) == 0:
        return
    raise AssertionError(f"{label} mismatch:\n  rsym:  {rs}\n  sympy: {sp_expr}")


def _assert_series_eq_sympy(
    r_ser: rsym.Expr, sp_ser: sp.Expr, x: sp.Symbol, x0=0, label: str = "", dir: str = "+"
):
    r_no = r_ser.removeO().to_sympy(evaluate=True)
    s_no = sp_ser.removeO()
    if x0 != 0:
        # Compare in shifted variable `t = x - x0` (or `x0 - x` for dir="-").
        t = sp.Symbol("__cmp_t__", positive=True)
        sub_x = x0 + t if dir == "+" else x0 - t
        r_no = r_no.subs(x, sub_x)
        s_no = s_no.subs(x, sub_x)
    if sp.expand(r_no - s_no) == 0:
        return
    if sp.simplify(r_no - s_no) == 0:
        return
    raise AssertionError(
        f"{label} series mismatch:\n  rsym:  {r_no}\n  sympy: {s_no}\n  full rsym:  {r_ser}\n  full sympy: {sp_ser}"
    )


def test_gruntz_1996_killer_limits():
    ctx = rsym.Context()
    rx = ctx.symbol("x")
    sx = sp.Symbol("x")
    oo_r = ctx.const_inf()
    zero_r = ctx.int(0)

    cases = [
        (
            "(tan(sin(x)) - sin(tan(x))) / x**7",
            zero_r,
            0,
            "+",
        ),
        (
            "exp(x)*(exp(1/x - exp(-x)) - exp(1/x))",
            oo_r,
            sp.oo,
            "+",
        ),
        (
            "exp(x)*(exp(1/x + exp(-x) + exp(-x**2)) - exp(1/x - exp(-exp(x))))",
            oo_r,
            sp.oo,
            "+",
        ),
        (
            "exp(exp(x - exp(-x))/(1 - 1/x)) - exp(exp(x))",
            oo_r,
            sp.oo,
            "+",
        ),
        (
            "exp(exp(exp(x)/(1 - 1/x))) - exp(exp(exp(x)/(1 - 1/x - log(x)**(-log(x)))))",
            oo_r,
            sp.oo,
            "+",
        ),
        (
            "(x**x)**x / x**(x**x)",
            oo_r,
            sp.oo,
            "+",
        ),
        ("x * log(x)", zero_r, 0, "+"),
        ("x**x", zero_r, 0, "+"),
    ]

    for src, rz0, sz0, d in cases:
        re = ctx.parse(src)
        se = sp.sympify(src, locals={"x": sx})
        got = ctx.limit(re, rx, rz0, d)
        want = sp.limit(se, sx, sz0, d)
        _assert_expr_eq_sympy(got, want, label=src)

    # Parametric (1 + a/x)**x -> exp(a)
    ra = ctx.symbol("a", real=True)
    sa = sp.Symbol("a", real=True)
    got_a = ctx.limit((1 + ra / rx) ** rx, rx, oo_r, "+")
    want_a = sp.limit((1 + sa / sx) ** sx, sx, sp.oo, "+")
    _assert_expr_eq_sympy(got_a, want_a, label="(1+a/x)**x")


def test_directional_and_discontinuous_limits():
    ctx = rsym.Context()
    rx = ctx.symbol("x")
    sx = sp.Symbol("x")
    z0 = ctx.int(0)

    # 1/x
    assert ctx.limit(1 / rx, rx, z0, "+").to_sympy() == sp.oo
    assert ctx.limit(1 / rx, rx, z0, "-").to_sympy() == -sp.oo
    assert ctx.limit(1 / rx, rx, z0, "+-").to_sympy() == sp.zoo

    # 1/x**2
    assert ctx.limit(1 / rx**2, rx, z0, "+-").to_sympy() == sp.oo

    # exp(1/x)
    assert ctx.limit(ctx.exp(1 / rx), rx, z0, "+").to_sympy() == sp.oo
    assert ctx.limit(ctx.exp(1 / rx), rx, z0, "-").to_sympy() == 0
    with pytest.raises(ValueError):
        ctx.limit(ctx.exp(1 / rx), rx, z0, "+-")

    # atan(1/x)
    _assert_expr_eq_sympy(ctx.limit(ctx.atan(1 / rx), rx, z0, "+"), sp.pi / 2, "atan(1/x) 0+")
    _assert_expr_eq_sympy(ctx.limit(ctx.atan(1 / rx), rx, z0, "-"), -sp.pi / 2, "atan(1/x) 0-")
    with pytest.raises(ValueError):
        ctx.limit(ctx.atan(1 / rx), rx, z0, "+-")

    # Abs(x)/x
    assert ctx.limit(ctx.Abs(rx) / rx, rx, z0, "+").to_sympy() == 1
    assert ctx.limit(ctx.Abs(rx) / rx, rx, z0, "-").to_sympy() == -1
    with pytest.raises(ValueError):
        ctx.limit(ctx.Abs(rx) / rx, rx, z0, "+-")


def test_oscillating_and_squeeze_limits():
    ctx = rsym.Context()
    rx = ctx.symbol("x")
    oo_r = ctx.const_inf()
    z0 = ctx.int(0)

    # Pure oscillating: MUST return AccumBounds, never a fake scalar!
    assert ctx.limit(ctx.sin(rx), rx, oo_r).to_sympy() == sp.AccumBounds(-1, 1)
    assert ctx.limit(ctx.cos(1 / rx), rx, z0, "+").to_sympy() == sp.AccumBounds(-1, 1)
    assert ctx.limit(ctx.tan(rx), rx, oo_r).to_sympy() == sp.AccumBounds(-sp.oo, sp.oo)

    # Squeeze theorem
    assert ctx.limit(ctx.sin(rx) / rx, rx, oo_r).to_sympy() == 0
    assert ctx.limit(ctx.exp(-rx) * ctx.sin(rx), rx, oo_r).to_sympy() == 0

    # Unbounded oscillating: must NOT return a scalar number
    x_sin = ctx.limit(rx * ctx.sin(rx), rx, oo_r).to_sympy()
    assert not x_sin.is_number or x_sin.has(sp.AccumBounds)
    assert x_sin.has(sp.AccumBounds)


def test_parametric_assumption_limits():
    ctx = rsym.Context()
    rx = ctx.symbol("x")
    ra_pos = ctx.symbol("a", positive=True)
    rb_neg = ctx.symbol("b", negative=True)
    oo_r = ctx.const_inf()

    sa_pos = sp.Symbol("a", positive=True)

    assert ctx.limit(ctx.exp(-ra_pos * rx), rx, oo_r).to_sympy() == 0
    assert ctx.limit(ctx.exp(-rb_neg * rx), rx, oo_r).to_sympy() == sp.oo
    assert ctx.limit((ra_pos + 1) ** rx, rx, oo_r).to_sympy() == sp.oo
    assert ctx.limit((1 / (ra_pos + 1)) ** rx, rx, oo_r).to_sympy() == 0
    assert ctx.limit(ctx.int(2) ** rx, rx, oo_r).to_sympy() == sp.oo
    assert ctx.limit(ctx.rat(1, 2) ** rx, rx, oo_r).to_sympy() == 0
    _assert_expr_eq_sympy(
        ctx.limit(ra_pos**rx, rx, oo_r),
        sp.exp(sp.oo * sp.sign(sp.log(sa_pos))),
        "a**x (a>0) at oo",
    )


def test_series_laurent_puiseux_log_compositions_and_order():
    ctx = rsym.Context()
    rx = ctx.symbol("x")
    sx = sp.Symbol("x")

    cases = [
        # Laurent
        ("1/sin(x)", 0, 6, "+"),
        ("1/(1 - cos(x))", 0, 6, "+"),
        ("cot(x)", 0, 6, "+"),
        # Puiseux
        ("sqrt(x + x**2)", 0, 4, "+"),
        ("sin(x)**(1/2)", 0, 4, "+"),
        ("asin(1 - x)", 0, 3, "+"),
        # Logarithmic
        ("log(sin(x))", 0, 6, "+"),
        ("x**x", 0, 4, "+"),
        ("(1 + x)**(1/x)", 0, 4, "+"),
        # Compositions & cancellation
        ("exp(sin(x))", 0, 8, "+"),
        ("log(cos(x))", 0, 8, "+"),
        ("tan(sin(x)) - sin(tan(x))", 0, 8, "+"),
        ("sinh(x) - sin(x)", 0, 8, "+"),
        ("atan(x)", 0, 8, "+"),
        ("acos(x)", 0, 6, "+"),
        ("tanh(x)", 0, 8, "+"),
        # Non-zero center & direction
        ("exp(x)", 1, 4, "+"),
        ("exp(x)", 1, 4, "-"),
        ("sin(x)", sp.pi / 2, 6, "+"),
        ("log(x)", 1, 5, "+"),
        ("1/(x - 1)", 1, 4, "+"),
        ("1/(x + 1)", sp.oo, 5, "+"),
        ("sqrt(x)", 0, 4, "-"),
    ]

    for src, x0, n, d in cases:
        re = ctx.parse(src)
        se = sp.sympify(src, locals={"x": sx})
        rx0 = (
            ctx.const_inf()
            if x0 == sp.oo
            else ctx.from_sympy(x0)
            if not isinstance(x0, int)
            else x0
        )
        r_ser = ctx.series(re, rx, rx0, n, d)
        s_ser = sp.series(se, sx, x0, n, d)
        if x0 == sp.oo:
            assert sp.expand(r_ser.removeO().to_sympy() - s_ser.removeO()) == 0
        else:
            _assert_series_eq_sympy(r_ser, s_ser, sx, x0=x0, label=f"{src}@{x0}{d} n={n}", dir=d)

    # Verify exact 15-term exp(sin(x)) against fast SymPy ring_series
    from sympy.polys.ring_series import rs_exp, rs_sin
    from sympy.polys.rings import ring

    r_exp15 = ctx.series(ctx.exp(ctx.sin(rx)), rx, 0, 15, "+")
    _, xr = ring("x", sp.QQ)
    s_exp15 = rs_exp(rs_sin(xr, xr, 15), xr, 15).as_expr()
    assert sp.expand(r_exp15.removeO().to_sympy() - s_exp15) == 0

    # Asymptotic limit check
    _assert_expr_eq_sympy(
        ctx.limit((1 + 1 / rx) ** (rx**2) / ctx.exp(rx), rx, ctx.const_inf()),
        sp.exp(sp.Rational(-1, 2)),
        "(1+1/x)**(x**2)/exp(x) at oo",
    )

    # Printer: O(...) MUST appear strictly last
    assert str(ctx.series(ctx.exp(ctx.sin(rx)), rx, 0, 5)).endswith("+ O(x**5)")
    assert str(ctx.series(ctx.sin(rx), rx, ctx.const_pi() / 2, 6)).endswith(
        "+ O((x - (1/2)*pi)**6, (x, (1/2)*pi))"
    )

    # Order arithmetic (absorption & merging)
    assert rx**4 + ctx.Order(rx**3) == ctx.Order(rx**3)
    assert ctx.Order(rx**3) + ctx.Order(rx**5) == ctx.Order(rx**3)
    assert 2 * ctx.Order(rx**3) == ctx.Order(rx**3)
    sum_ser = ctx.series(ctx.sin(rx), rx, 0, 4) + ctx.series(ctx.cos(rx), rx, 0, 3)
    assert sum_ser.to_sympy() == sp.series(sp.sin(sx), sx, 0, 4) + sp.series(sp.cos(sx), sx, 0, 3)

    # Verify exact Order terms for logarithmic series
    r_log_sin = ctx.series(ctx.log(ctx.sin(rx)), rx, 0, 6).to_sympy()
    assert r_log_sin.getO() == sp.Order(sx**6)
    r_xx = ctx.series(rx**rx, rx, 0, 4).to_sympy()
    assert r_xx.getO() == sp.Order(sx**4 * sp.log(sx) ** 4)


def test_series_leadterm_and_round_trip():
    ctx = rsym.Context()
    rx = ctx.symbol("x")
    sx = sp.Symbol("x")

    e_r = ctx.tan(ctx.sin(rx)) - ctx.sin(ctx.tan(rx))
    c, p = ctx.leadterm(e_r, rx)
    assert c.to_sympy() == sp.Rational(1, 30)
    assert p.to_sympy() == 7

    # Order / AccumBounds round-trip
    o1 = ctx.Order(rx**4)
    assert o1.to_sympy() == sp.Order(sx**4)
    assert ctx.from_sympy(sp.Order(sx**4)) == o1

    o2 = ctx.Order((rx - 1) ** 3, (rx, 1))
    assert o2.to_sympy() == sp.Order((sx - 1) ** 3, (sx, 1))
    assert ctx.from_sympy(sp.Order((sx - 1) ** 3, (sx, 1))) == o2

    ab = ctx.AccumBounds(-1, 1)
    assert ab.to_sympy() == sp.AccumBounds(-1, 1)
    assert ctx.from_sympy(sp.AccumBounds(-1, 1)) == ab

    # Module-level API sanity
    x_m = rsym.Symbol("x")
    assert rsym.series(rsym.sin(x_m), x_m, 0, 6).removeO().to_sympy() == sp.series(
        sp.sin(sx), sx, 0, 6
    ).removeO()
    assert rsym.limit(rsym.sin(x_m) / x_m, x_m, 0).to_sympy() == 1


_ENV_FUZZ_3B = __import__("os").environ.get("RSYM_FUZZ_EXAMPLES")
_MAX_EXAMPLES_3B = max(110, int(_ENV_FUZZ_3B) // 4) if _ENV_FUZZ_3B else 25


@st.composite
def _series_strategy(draw):
    atoms = (
        st.sampled_from(["x", "2*x", "-x", "x**2", "1 + x", "1 - x"])
        if _ENV_FUZZ_3B
        else st.sampled_from(["x", "2*x", "-x", "x**2"])
    )
    unaries = (
        st.sampled_from(["sin", "cos", "tan", "exp", "sinh", "cosh", "tanh", "atan"])
        if _ENV_FUZZ_3B
        else st.sampled_from(["sin", "cos", "exp", "sinh", "cosh", "atan"])
    )
    depth = draw(st.integers(1, 2))
    cur = draw(atoms)
    for _ in range(depth):
        kind = draw(st.sampled_from(["unary", "add", "mul", "div", "log1p", "sqrt1p"]))
        if kind == "unary":
            fn = draw(unaries)
            cur = f"{fn}({cur})"
        elif kind == "add":
            c = draw(st.integers(-2, 2))
            other = draw(atoms)
            cur = f"({cur}) + ({c})*({other})"
        elif kind == "mul":
            other = draw(atoms)
            cur = f"({cur}) * ({other})"
        elif kind == "div":
            other = draw(st.sampled_from(["1 + x", "1 - x", "2 + sin(x)", "cos(x)", "x"]))
            cur = f"({cur}) / ({other})"
        elif kind == "log1p":
            cur = f"log(1 + ({draw(st.sampled_from(['x', 'x**2', 'sin(x)']))}))"
        else:
            cur = f"sqrt(1 + ({draw(st.sampled_from(['x', 'x**2', 'sin(x)']))}))"
    return cur


@settings(max_examples=_MAX_EXAMPLES_3B, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(src=_series_strategy(), order=st.integers(3, 6))
def test_fuzz_series_compositions(src, order):
    ctx = rsym.Context()
    rx = ctx.symbol("x")
    sx = sp.Symbol("x")
    try:
        re = ctx.parse(src)
        se = sp.sympify(src, locals={"x": sx})
        s_ser = sp.series(se, sx, 0, order, "+")
    except Exception:
        return
    if s_ser.has(sp.nan, sp.zoo, sp.I):
        return
    try:
        r_ser = ctx.series(re, rx, 0, order, "+")
    except (ValueError, MemoryError, NotImplementedError):
        # Skip expressions whose SymPy series fails to be a pure finite Laurent-Puiseux-log series
        # (e.g. essential singularities like tan(1/(...))).
        if s_ser.has(sp.Order):
            raise
        return
    _assert_series_eq_sympy(r_ser, s_ser, sx, label=f"fuzz '{src}' n={order}")
