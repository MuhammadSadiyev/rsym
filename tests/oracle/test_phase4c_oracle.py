"""Phase 4C Strict Oracle Tests: `Function`, `Subs`, `doit`, `dsolve`, `checkodesol` vs SymPy 1.14.

Tests BOTH soundness (`rsym.checkodesol` AND `sp.checkodesol[0] == True`) AND
completeness (independent integration constants `C1..Cn` count == ODE order for
general solutions, exact IC/BVP satisfaction when `ics` is supplied):
1. `Function("y")`, `y(x)`, `Derivative(y(x), x, 2)`, chain rule, `Subs`, `doit`, SymPy round-trip, GC.
2. All 5 first-order ODE families (separable, linear, Bernoulli, homogeneous, exact + IF `mu(x)`).
3. Higher-order constant-coefficient linear ODEs (resonance, damped resonance, variation of
   parameters, 3rd-order triple resonance, 4th-order double complex pair & forcing).
4. Cauchy–Euler ODEs & Initial/Boundary Value Problems (`ics`).
5. 50+ Hypothesis random ODEs (scaling with `RSYM_FUZZ_EXAMPLES`).
"""

from __future__ import annotations

import os
import re
import pytest
import rsym
import sympy as sp
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

_ENV_FUZZ = os.environ.get("RSYM_FUZZ_EXAMPLES")
_FUZZ_4C = max(60, int(_ENV_FUZZ) // 4) if _ENV_FUZZ else 50


def _count_consts(expr_sp: sp.Expr) -> int:
    names = {s.name for s in expr_sp.free_symbols if re.fullmatch(r"C\d+", s.name)}
    return len(names)


def _assert_ode_verified(ctx, ode, sol, yx, expected_consts: int, label: str, *, allow_sympy_skip: bool = False):
    assert ctx.checkodesol(ode, sol, yx) is True, f"rsym.checkodesol failed for {label}: sol={sol}"
    sol_sp = sol.to_sympy()
    assert _count_consts(sol_sp) == expected_consts, (
        f"wrong const count for {label}: got {_count_consts(sol_sp)}, want {expected_consts}, sol={sol_sp}"
    )
    if not allow_sympy_skip:
        ode_sp = ode.to_sympy() if hasattr(ode, "to_sympy") else ode
        chk = sp.checkodesol(ode_sp, sol_sp)
        ok = chk[0]
        if isinstance(ok, tuple):
            ok = ok[0]
        assert ok is True, f"SymPy checkodesol failed for {label}: sol={sol_sp}, chk={chk}"


def test_function_derivative_subs_doit_and_gc():
    ctx = rsym.Context()
    x = ctx.symbol("x")
    y = ctx.Function("y")
    yx = y(x)
    sx = sp.Symbol("x")
    sy = sp.Function("y")(sx)

    # Flattened higher derivatives & chain rule
    d1 = yx.diff(x)
    d2 = yx.diff(x, 2)
    assert d1.diff(x) == d2
    assert ctx.Derivative(yx, x, 2) == d2
    assert ctx.Derivative(yx, (x, 2)) == d2
    assert str(d1) == "Derivative(y(x), x)"
    assert str(d2) == "Derivative(y(x), x, x)"
    assert (yx**2).diff(x) == 2 * yx * d1

    # Derivative.subs(x, 0) -> Subs (both 2-arg SymPy form and dict form)
    d1_0 = d1.subs(x, 0)
    assert d1_0 == d1.subs({x: 0})
    assert str(d1_0) == "Subs(Derivative(y(x), x), x, 0)"
    assert d1_0.to_sympy() == sp.Subs(sp.Derivative(sy, sx), sx, 0)
    assert ctx.from_sympy(sp.Subs(sp.Derivative(sy, sx), sx, 0)) == d1_0

    # Round-trip Function & Derivative
    assert yx.to_sympy() == sy
    assert ctx.from_sympy(sy) == yx
    assert d2.to_sympy() == sp.Derivative(sy, sx, sx)
    assert ctx.from_sympy(sp.Derivative(sy, sx, 2)) == d2

    # doit() on Derivative and Integral
    assert ctx.Derivative(ctx.sin(x), x).doit() == ctx.cos(x)
    assert ctx.Integral(x**2, x).doit() == x**3 / 3

    # GC survival test
    gc_ctx = rsym.Context(gc_threshold=16)
    gx = gc_ctx.symbol("x")
    gy = gc_ctx.Function("y")(gx)
    saved = gc_ctx.Derivative(gy, gx, 2).subs({gx: 0})
    for k in range(40):
        _ = ((gx + k) ** 4).expand()
        _ = gc_ctx.dsolve(gy.diff(gx) - gx * gy, gy)
    assert isinstance(gc_ctx.gc(), dict)
    assert str(saved) == "Subs(Derivative(y(x), x, x), x, 0)"


def test_first_order_all_5_classes():
    ctx = rsym.Context()
    x = ctx.symbol("x")
    y = ctx.Function("y")(x)
    yp = y.diff(x)

    cases = [
        ("sep y'=x*y", yp - x * y),
        ("sep y'=y^2*sin(x)", yp - y**2 * ctx.sin(x)),
        ("lin y'+2xy=x", yp + 2 * x * y - x),
        ("lin xy'+2y=sin(x)", x * yp + 2 * y - ctx.sin(x)),
        ("bernoulli y'+y/x=y^2", yp + y / x - y**2),
        ("bernoulli y'-y=x*y^3", yp - y - x * y**3),
        ("hom y'=(x+y)/x", x * yp - (x + y)),
        ("hom y'=(x^2+y^2)/(xy)", x * y * yp - (x**2 + y**2)),
        ("exact (2xy+1)+(x^2+2y)y'=0", (2 * x * y + 1) + (x**2 + 2 * y) * yp),
        ("if-mu(x) (3xy+y^2)+(x^2+xy)y'=0", (3 * x * y + y**2) + (x**2 + x * y) * yp),
        ("if-mu(y) y+(2x-y^2)y'=0", y + (2 * x - y**2) * yp),
    ]
    for label, ode in cases:
        sol = ctx.dsolve(ode, y)
        _assert_ode_verified(ctx, ode, sol, y, 1, label)


def test_nth_order_constant_coeff_resonance_and_vop():
    ctx = rsym.Context()
    x = ctx.symbol("x")
    y = ctx.Function("y")(x)
    yp = y.diff(x)
    y2 = y.diff(x, 2)
    y3 = y.diff(x, 3)
    y4 = y.diff(x, 4)

    cases = [
        ("resonant y''+y=cos(x)", y2 + y - ctx.cos(x), 2),
        ("damped res y''+2y'+5y=exp(-x)*sin(2x)", y2 + 2 * yp + 5 * y - ctx.exp(-x) * ctx.sin(2 * x), 2),
        ("vop y''+y=tan(x)", y2 + y - ctx.tan(x), 2),
        ("vop y''+y=1/cos(x)", y2 + y - 1 / ctx.cos(x), 2),
        ("3rd triple res y'''-3y''+3y'-y=exp(x)", y3 - 3 * y2 + 3 * yp - y - ctx.exp(x), 3),
        ("3rd distinct y'''-y'=x", y3 - yp - x, 3),
        ("4th double complex y''''+2y''+y=0", y4 + 2 * y2 + y, 4),
        ("4th forced y''''-y=cos(x)", y4 - y - ctx.cos(x), 4),
    ]
    for label, ode, order in cases:
        sol = ctx.dsolve(ode, y)
        _assert_ode_verified(ctx, ode, sol, y, order, label)


def test_cauchy_euler_and_ics_bvp():
    ctx = rsym.Context()
    x = ctx.symbol("x")
    y_fn = ctx.Function("y")
    y = y_fn(x)
    yp = y.diff(x)
    y2 = y.diff(x, 2)

    ce_cases = [
        ("CE x^2y''-2xy'+2y=x^3", x**2 * y2 - 2 * x * yp + 2 * y - x**3),
        ("CE x^2y''+xy'+y=0", x**2 * y2 + x * yp + y),
        ("CE x^2y''-xy'+y=0", x**2 * y2 - x * yp + y),
    ]
    for label, ode in ce_cases:
        sol = ctx.dsolve(ode, y)
        _assert_ode_verified(ctx, ode, sol, y, 2, label)

    # IVP: resonant harmonic oscillator y'' + y = cos(x), y(0)=1, y'(0)=0
    ode_ivp = y2 + y - ctx.cos(x)
    y0 = y_fn(0)
    yp0 = ctx.Derivative(y, x).subs(x, 0)
    sol_ivp = ctx.dsolve(ode_ivp, y, ics={y0: 1, yp0: 0})
    _assert_ode_verified(ctx, ode_ivp, sol_ivp, y, 0, "IVP resonant")
    sx = sp.Symbol("x")
    sol_sp = sol_ivp.rhs.to_sympy()
    assert sp.simplify(sol_sp.subs(sx, 0) - 1) == 0
    assert sp.simplify(sp.diff(sol_sp, sx).subs(sx, 0)) == 0

    # BVP: y'' + y = 0, y(0)=0, y(pi/2)=1 -> y(x) = sin(x)
    ode_bvp = y2 + y
    ypi2 = y_fn(ctx.const_pi() / 2)
    sol_bvp = ctx.dsolve(ode_bvp, y, ics={y0: 0, ypi2: 1})
    _assert_ode_verified(ctx, ode_bvp, sol_bvp, y, 0, "BVP sin(x)")
    assert sp.simplify(sol_bvp.rhs.to_sympy() - sp.sin(sx)) == 0

    # Module-level API sanity
    xm = rsym.Symbol("x")
    ym = rsym.Function("y")(xm)
    sol_m = rsym.dsolve(rsym.Eq(ym.diff(xm), ym), ym)
    assert rsym.checkodesol(ym.diff(xm) - ym, sol_m, ym) is True


def test_ics_nonlinear_implicit_and_singular_points():
    ctx = rsym.Context()
    x = ctx.symbol("x")
    y_fn = ctx.Function("y")
    y = y_fn(x)
    yp = y.diff(x)
    y2 = y.diff(x, 2)
    sx = sp.Symbol("x")

    # 1. Nonlinear separable + IC: y' = x*y^2, y(0) = 1
    ode_sep = yp - x * y**2
    sol_sep = ctx.dsolve(ode_sep, y, ics={y_fn(0): 1})
    _assert_ode_verified(ctx, ode_sep, sol_sep, y, 0, "nonlin sep y'=x*y^2, y(0)=1")
    assert sp.simplify(sol_sep.rhs.to_sympy().subs(sx, 0) - 1) == 0

    # 2. Implicit exact ODE + IC: (2xy + 1) + (x^2 + 2y)y' = 0, y(1) = 2
    ode_ex = (2 * x * y + 1) + (x**2 + 2 * y) * yp
    sol_ex = ctx.dsolve(ode_ex, y, ics={y_fn(1): 2})
    _assert_ode_verified(ctx, ode_ex, sol_ex, y, 0, "exact + y(1)=2")
    assert sol_ex.rhs.to_sympy() == 7

    # 3. Singular pole IC: x*y' + y = 0, y(0) = 1 -> MUST raise ValueError (never bogus y=0!)
    ode_sing = x * yp + y
    with pytest.raises(ValueError):
        ctx.dsolve(ode_sing, y, ics={y_fn(0): 1})

    # 4. Cauchy-Euler at singular x = 0
    ce_hom = x**2 * y2 - 2 * x * yp + 2 * y
    # Compatible IC: y(x) = x*(C1*x + 1) satisfies y(0)=0, y'(0)=1 for all C1
    sol_ce = ctx.dsolve(ce_hom, y, ics={y_fn(0): 0, yp.subs(x, 0): 1})
    _assert_ode_verified(ctx, ce_hom, sol_ce, y, 1, "CE singular compatible x=0")
    assert sp.simplify(sol_ce.rhs.to_sympy().subs(sx, 0)) == 0
    assert sp.simplify(sp.diff(sol_ce.rhs.to_sympy(), sx).subs(sx, 0) - 1) == 0
    # Incompatible IC: must raise ValueError
    with pytest.raises(ValueError):
        ctx.dsolve(ce_hom, y, ics={y_fn(0): 1, yp.subs(x, 0): 0})
    # Logarithmic singular IC: must raise ValueError
    ce_log = x**2 * y2 - x * yp + y
    with pytest.raises(ValueError):
        ctx.dsolve(ce_log, y, ics={y_fn(0): 1, yp.subs(x, 0): 0})


@settings(max_examples=_FUZZ_4C, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    kind=st.sampled_from(["lin1", "sep1", "bernoulli1", "cc2", "ce2"]),
    a=st.integers(-3, 3),
    b=st.integers(-3, 3),
    c=st.integers(1, 3),
)
def test_fuzz_ode_random(kind, a, b, c):
    ctx = rsym.Context()
    x = ctx.symbol("x")
    y = ctx.Function("y")(x)
    yp = y.diff(x)
    y2 = y.diff(x, 2)

    if kind == "lin1":
        ode = yp + a * y - (b * x + c)
        order = 1
    elif kind == "sep1":
        if a == 0:
            a = 1
        ode = yp - a * x * y
        order = 1
    elif kind == "bernoulli1":
        if a == 0:
            a = 1
        ode = yp + a * y - c * y**2
        order = 1
    elif kind == "cc2":
        ode = y2 + a * yp + b * y - c * ctx.exp(x)
        order = 2
    else:
        ode = x**2 * y2 + a * x * yp + b * y
        order = 2

    sol = ctx.dsolve(ode, y)
    assert ctx.checkodesol(ode, sol, y) is True, f"fuzz {kind} ({a},{b},{c}) failed: {sol}"
    sol_sp = sol.to_sympy()
    assert _count_consts(sol_sp) == order
    ok, _ = sp.checkodesol(ode.to_sympy(), sol_sp)
    assert ok is True, f"SymPy checkodesol fuzz {kind} ({a},{b},{c}) failed: {sol_sp}"
