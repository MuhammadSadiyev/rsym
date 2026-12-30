"""Week 2 SymPy oracle tests: elementary functions, assumptions, xreplace/subs, and diff."""

from __future__ import annotations

import cmath
import math

import pytest
import rsym
import sympy
from hypothesis import given, settings
from hypothesis import strategies as st
from sympy import (
    Abs,
    Derivative,
    E,
    I,
    Max,
    Min,
    Pow,
    Rational,
    S,
    Symbol,
    acos,
    asin,
    atan,
    atan2,
    cos,
    cosh,
    exp,
    log,
    oo,
    pi,
    sin,
    sinh,
    sqrt,
    tan,
    tanh,
    zoo,
)

from conftest import FUZZ_PER_TEST, assert_symbolic_eq, verify_against_sympy


def test_sqrt_is_pow_half_not_unary_op(ctx):
    x = ctx.symbol("x")
    sx = Symbol("x")
    s1 = ctx.sqrt(x)
    s2 = x ** ctx.rat(1, 2)
    assert s1 == s2
    assert s1.expr_id() == s2.expr_id()
    assert s1 * s1 == x
    assert_symbolic_eq(s1, Pow(sx, Rational(1, 2), evaluate=False))
    s1.verify_invariants()


def test_elementary_special_values_and_symmetries(ctx):
    x = ctx.symbol("x")
    sx = Symbol("x")
    pi_r = ctx.const_pi()
    e_r = ctx.const_e()
    i_r = ctx.const_i()
    oo_r = ctx.const_inf()
    neg_oo_r = ctx.const_neg_inf()

    # sin / cos / tan
    assert_symbolic_eq(ctx.sin(0), S(0))
    assert_symbolic_eq(ctx.sin(pi_r / 2), S(1))
    assert_symbolic_eq(ctx.sin(pi_r), S(0))
    assert_symbolic_eq(ctx.sin(pi_r / 6), Rational(1, 2))
    assert_symbolic_eq(ctx.sin(-x), -sin(sx))
    assert_symbolic_eq(ctx.sin(-2 * x), -sin(2 * sx))

    assert_symbolic_eq(ctx.cos(0), S(1))
    assert_symbolic_eq(ctx.cos(pi_r / 2), S(0))
    assert_symbolic_eq(ctx.cos(pi_r), S(-1))
    assert_symbolic_eq(ctx.cos(pi_r / 3), Rational(1, 2))
    assert_symbolic_eq(ctx.cos(-x), cos(sx))
    assert_symbolic_eq(ctx.cos(-2 * x), cos(2 * sx))

    assert_symbolic_eq(ctx.tan(0), S(0))
    assert_symbolic_eq(ctx.tan(pi_r / 2), zoo)
    assert_symbolic_eq(ctx.tan(pi_r), S(0))
    assert_symbolic_eq(ctx.tan(pi_r / 4), S(1))
    assert_symbolic_eq(ctx.tan(-x), -tan(sx))

    # exp / log
    assert_symbolic_eq(ctx.exp(0), S(1))
    assert_symbolic_eq(ctx.exp(i_r * pi_r), S(-1))
    assert_symbolic_eq(ctx.exp(i_r * pi_r / 2), I)
    assert_symbolic_eq(ctx.exp(oo_r), oo)
    assert_symbolic_eq(ctx.exp(neg_oo_r), S(0))
    assert_symbolic_eq(ctx.exp(ctx.log(x)), sx)

    assert_symbolic_eq(ctx.log(1), S(0))
    assert_symbolic_eq(ctx.log(e_r), S(1))
    assert_symbolic_eq(ctx.log(0), zoo)
    assert_symbolic_eq(ctx.log(oo_r), oo)
    assert_symbolic_eq(ctx.log(-1), I * pi)

    # Abs / sinh / cosh / tanh / asin / acos / atan / atan2
    assert_symbolic_eq(ctx.Abs(-x), Abs(sx))
    assert_symbolic_eq(ctx.Abs(-2 * x), 2 * Abs(sx))
    assert_symbolic_eq(ctx.Abs(i_r), S(1))
    assert_symbolic_eq(ctx.Abs(oo_r), oo)

    assert_symbolic_eq(ctx.sinh(0), S(0))
    assert_symbolic_eq(ctx.sinh(-x), -sinh(sx))
    assert_symbolic_eq(ctx.cosh(0), S(1))
    assert_symbolic_eq(ctx.cosh(-x), cosh(sx))
    assert_symbolic_eq(ctx.tanh(0), S(0))
    assert_symbolic_eq(ctx.tanh(-x), -tanh(sx))

    assert_symbolic_eq(ctx.asin(0), S(0))
    assert_symbolic_eq(ctx.asin(1), pi / 2)
    assert_symbolic_eq(ctx.asin(-x), -asin(sx))
    assert_symbolic_eq(ctx.acos(0), pi / 2)
    assert_symbolic_eq(ctx.acos(1), S(0))
    assert_symbolic_eq(ctx.acos(-1), pi)
    assert_symbolic_eq(ctx.atan(0), S(0))
    assert_symbolic_eq(ctx.atan(1), pi / 4)
    assert_symbolic_eq(ctx.atan(oo_r), pi / 2)
    assert_symbolic_eq(ctx.atan(-x), -atan(sx))

    assert_symbolic_eq(ctx.atan2(0, 1), S(0))
    assert_symbolic_eq(ctx.atan2(0, -1), pi)
    assert_symbolic_eq(ctx.atan2(1, 0), pi / 2)
    assert_symbolic_eq(ctx.atan2(-1, 0), -pi / 2)

    # Min / Max
    y = ctx.symbol("y")
    assert_symbolic_eq(ctx.Min(x, 3, 1, x), Min(S(1), sx))
    assert_symbolic_eq(ctx.Max(x, 3, 1, ctx.Max(y, 5)), Max(S(5), sx, Symbol("y")))


def test_assumptions_gated_simplifications(ctx):
    x = ctx.symbol("x")
    xr = ctx.symbol("xr", real=True)
    xnn = ctx.symbol("xnn", nonnegative=True)
    xn = ctx.symbol("xn", negative=True)
    xp = ctx.symbol("xp", positive=True)

    sx = Symbol("x")
    sxr = Symbol("xr", real=True)
    sxnn = Symbol("xnn", nonnegative=True)
    sxn = Symbol("xn", negative=True)
    sxp = Symbol("xp", positive=True)

    # sqrt(x**2)
    assert ctx.sqrt(x**2).to_sympy(evaluate=False) == Pow(sx**2, Rational(1, 2), evaluate=False)
    assert ctx.sqrt(xr**2).to_sympy(evaluate=False) == Abs(sxr)
    assert ctx.sqrt(xnn**2).to_sympy(evaluate=False) == sxnn
    assert ctx.sqrt(xn**2).to_sympy(evaluate=False) == -sxn
    assert ctx.sqrt(xp**2).to_sympy(evaluate=False) == sxp

    # Abs(x)
    assert ctx.Abs(x).to_sympy(evaluate=False) == Abs(sx)
    assert ctx.Abs(xnn).to_sympy(evaluate=False) == sxnn
    assert ctx.Abs(xp).to_sympy(evaluate=False) == sxp
    assert ctx.Abs(xn).to_sympy(evaluate=False) == -sxn

    # log(exp(x)) only simplifies when real
    assert ctx.log(ctx.exp(x)).to_sympy(evaluate=False) == log(exp(sx))
    assert ctx.log(ctx.exp(xr)).to_sympy(evaluate=False) == sxr

    # Assumption closure deduplication: positive=True == (positive=True, real=True, finite=True)
    xp2 = ctx.symbol("xp", positive=True, real=True, finite=True)
    assert xp.expr_id() == xp2.expr_id()


def test_xreplace_and_subs(ctx):
    x = ctx.symbol("x")
    y = ctx.symbol("y")
    z = ctx.symbol("z")
    w = ctx.symbol("w")
    sx, sy, sz, sw = sympy.symbols("x y z w")

    # xreplace structural DAG replacement
    expr = ctx.sin(x**2) + x**2
    assert_symbolic_eq(expr.xreplace({x**2: y}), sympy.sin(sy) + sy)

    # subs sequential vs simultaneous (including swap!)
    e_seq = (x + y).subs([(x, y), (y, z)], simultaneous=False)
    e_sim = (x + y).subs([(x, y), (y, z)], simultaneous=True)
    assert_symbolic_eq(e_seq, 2 * sz)
    assert_symbolic_eq(e_sim, sy + sz)
    verify_against_sympy((x + 2 * y).subs({x: y, y: x}, simultaneous=True), sy + 2 * sx)
    verify_against_sympy((x + 2 * y).subs([(x, y), (y, x)], simultaneous=False), 3 * sx)

    # Non-finite substitution edge cases
    assert_symbolic_eq((1 / x).subs({x: 0}), zoo)
    assert_symbolic_eq((1 / x).xreplace({x: 0}), zoo)
    assert_symbolic_eq((x**y).subs({x: 0, y: 0}), S(1))
    assert_symbolic_eq((x**y).xreplace({x: 0, y: 0}), S(1))

    # Compound algebraic keys: power multiple, Mul sub-product, Add sub-sum
    assert_symbolic_eq((x**4 + x**2).subs({x**2: y}), sy**2 + sy)
    assert_symbolic_eq((2 * x * y + x**2 * y).subs({x * y: z}), 2 * sz + sx * sz)
    verify_against_sympy((x + y + z).subs({x + y: w}), sw + sz)

    # Deep 1000-node DAG: MUST NOT stack overflow
    cur = x
    for _ in range(1000):
        cur = ctx.sin(cur) + 1
    replaced = cur.xreplace({x: y})
    assert replaced.diff(y) != ctx.int(0)
    assert replaced.diff(x) == ctx.int(0)


def test_diff_commutative_and_noncommutative(ctx):
    x = ctx.symbol("x")
    sx = Symbol("x")
    A = ctx.symbol("A", commutative=False)
    B = ctx.symbol("B", commutative=False)
    sA = Symbol("A", commutative=False)
    sB = Symbol("B", commutative=False)

    # Constant exponent MUST NOT emit log(...)
    d_x3 = (x**3).diff(x)
    assert_symbolic_eq(d_x3, 3 * sx**2)
    assert log not in [type(a) for a in d_x3.to_sympy(evaluate=False).atoms(sympy.Function)]

    # Elementary chain rules
    for r_fn, s_fn in (
        (ctx.sin(x**2), sin(sx**2)),
        (ctx.cos(x**2), cos(sx**2)),
        (ctx.tan(x), tan(sx)),
        (ctx.exp(x**2), exp(sx**2)),
        (ctx.log(x**2 + 1), log(sx**2 + 1)),
        (ctx.sinh(x), sinh(sx)),
        (ctx.cosh(x), cosh(sx)),
        (ctx.tanh(x), tanh(sx)),
        (ctx.asin(x), asin(sx)),
        (ctx.acos(x), acos(sx)),
        (ctx.atan(x), atan(sx)),
        (ctx.atan2(x, 2), atan2(sx, 2)),
        (x**x, sx**sx),
        (2**x, 2**sx),
    ):
        verify_against_sympy(r_fn.diff(x), sympy.diff(s_fn, sx))

    # Derivative fallback for Abs (default complex x, real xr) and exact values for pos/neg
    d_abs = ctx.Abs(x).diff(x)
    assert d_abs.to_sympy(evaluate=False) == Derivative(Abs(sx), sx)
    xr = ctx.symbol("xr", real=True)
    xp = ctx.symbol("xp", positive=True)
    xn = ctx.symbol("xn", negative=True)
    sxr = Symbol("xr", real=True)
    assert ctx.Abs(xr).diff(xr).to_sympy(evaluate=False) == Derivative(Abs(sxr), sxr)
    assert_symbolic_eq(ctx.Abs(xp).diff(xp), S(1))
    assert_symbolic_eq(ctx.Abs(xn).diff(xn), S(-1))

    # Non-commutative product & power rules verified on 2x2 non-commuting matrices!
    expr_nc = (A * x + B) ** 3
    d_nc = expr_nc.diff(x)
    d_nc.verify_invariants()
    raw_nc = d_nc.to_sympy(evaluate=False)
    from conftest import _reeval_sympy, assert_raw_sympy_canonical
    assert_raw_sympy_canonical(raw_nc)

    M1 = sympy.Matrix([[1, 2], [3, 5]])
    M2 = sympy.Matrix([[2, -1], [4, 1]])
    expr_m = (M1 * sx + M2) ** 3
    expected_m = expr_m.diff(sx)

    def _eval_mat(node):
        if node in (sA, sB):
            return M1 if node == sA else M2
        if isinstance(node, sympy.Add):
            acc = _eval_mat(node.args[0])
            for a in node.args[1:]:
                acc = acc + _eval_mat(a)
            return acc
        if isinstance(node, sympy.Mul):
            acc = _eval_mat(node.args[0])
            for a in node.args[1:]:
                acc = acc * _eval_mat(a)
            return acc
        if isinstance(node, sympy.Pow):
            return _eval_mat(node.args[0]) ** int(node.args[1])
        return node

    got_m = _eval_mat(raw_nc)
    assert sympy.expand(got_m - expected_m) == sympy.zeros(2, 2)

    # Also test diff(A*B, x) where A = A_sym*x, B = B_sym*x**2
    prod_nc = (A * x) * (B * x**2)
    verify_against_sympy(prod_nc.diff(x), 3 * sx**2 * sA * sB)

    # Deep 500-node DAG diff: MUST NOT stack overflow
    cur = x
    for _ in range(500):
        cur = ctx.sin(cur) + cur**2
    d_deep = cur.diff(x)
    d_deep.verify_invariants()


def test_parse_and_sympy_round_trip_week2(ctx):
    x = ctx.symbol("x")
    e = ctx.parse("sin(x) + cos(x)**2 + exp(log(x)) + atan2(x, 2) + Abs(x) + Min(x, 3) + Max(x, 1)")
    sp = e.to_sympy(evaluate=False)
    back = ctx.from_sympy(sp)
    assert back == e
    assert ctx.parse(str(e)) == e


# --- Hypothesis fuzz for Week 2 elementary functions & diff ---

def _build_fn_tree(tree, ctx):
    sx = Symbol("x")
    x = ctx.symbol("x")
    kind = tree[0]
    if kind == "int":
        return ctx.int(tree[1]), S(tree[1])
    if kind == "x":
        return x, sx
    if kind == "fn":
        name, sub = tree[1], tree[2]
        ra, sa = _build_fn_tree(sub, ctx)
        r_res = getattr(ctx, name)(ra)
        s_fn = getattr(sympy, name)
        return r_res, s_fn(sa)
    if kind == "bin":
        op, l, r = tree[1], tree[2], tree[3]
        rl, sl = _build_fn_tree(l, ctx)
        rr, sr = _build_fn_tree(r, ctx)
        if op == "+":
            return rl + rr, sl + sr
        if op == "*":
            return rl * rr, sl * sr
        if op == "-":
            return rl - rr, sl - sr
    raise ValueError(f"unknown {tree}")


fn_leaves = st.one_of(st.just(("x",)), st.tuples(st.just("int"), st.integers(-3, 3)))
fn_trees = st.recursive(
    fn_leaves,
    lambda ch: st.one_of(
        st.tuples(st.just("fn"), st.sampled_from(["sin", "cos", "exp", "sinh", "cosh", "tanh", "atan"]), ch),
        st.tuples(st.just("bin"), st.sampled_from(["+", "-", "*"]), ch, ch),
    ),
    max_leaves=6,
)


@settings(max_examples=FUZZ_PER_TEST, deadline=None)
@given(tree=fn_trees)
def test_fuzz_functions_and_diff(tree):
    ctx = rsym.Context()
    x = ctx.symbol("x")
    sx = Symbol("x")
    r_expr, s_expr = _build_fn_tree(tree, ctx)
    r_diff = r_expr.diff(x)
    s_diff = sympy.diff(s_expr, sx)

    r_diff.verify_invariants()
    raw = r_diff.to_sympy(evaluate=False)
    for xv in (0.37, -0.41, 0.83):
        try:
            vr = complex(raw.subs(sx, xv).evalf(25))
            vs = complex(s_diff.subs(sx, xv).evalf(25))
        except Exception:
            continue
        if math.isfinite(vr.real) and math.isfinite(vr.imag) and math.isfinite(vs.real) and math.isfinite(vs.imag):
            if abs(vr) < 1e40 and abs(vs) < 1e40:
                assert cmath.isclose(vr, vs, rel_tol=1e-7, abs_tol=1e-9), (
                    f"diff mismatch at x={xv}: rsym={raw!r} ({vr}) != sympy={s_diff!r} ({vs})"
                )
