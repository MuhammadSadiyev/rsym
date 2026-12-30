"""Two-layer SymPy oracle & Hypothesis fuzz tests for Week 1 Days 3–7."""

from __future__ import annotations

import operator

import pytest
import rsym
import sympy
from hypothesis import given, settings
from hypothesis import strategies as st
from sympy import Float, I, Mul, Pow, Rational, S, Symbol, nan, oo, zoo

from conftest import FUZZ_PER_TEST, assert_raw_sympy_canonical, assert_symbolic_eq, verify_against_sympy


# --- Deterministic structural checks (evaluate=False!) ---


def test_imaginary_unit_canonical_rules(ctx):
    i = ctx.const_i()
    assert_symbolic_eq(i**2, S(-1))
    assert_symbolic_eq(i**3, -I)
    assert_symbolic_eq(i**4, S(1))
    assert_symbolic_eq(i**(-1), -I)
    assert_symbolic_eq(i**(-2), S(-1))
    assert_symbolic_eq(i**(-3), I)
    assert_symbolic_eq(ctx.int(-1) ** ctx.rat(1, 2), I)
    assert_symbolic_eq(ctx.int(-1) ** ctx.rat(3, 2), -I)
    assert_symbolic_eq(ctx.int(-1) ** ctx.rat(-1, 2), -I)
    assert_symbolic_eq((2 * i) * (3 * i), S(-6))
    assert_symbolic_eq(ctx.int(-4) ** ctx.rat(1, 2), 2 * I)
    assert_symbolic_eq(ctx.int(12) ** ctx.rat(1, 2), 2 * sympy.sqrt(3))
    assert_symbolic_eq(ctx.rat(2, 3) ** ctx.rat(1, 2), sympy.sqrt(6) / 3)


def test_special_values_and_float_contagion(ctx):
    x = ctx.symbol("x")
    sx = Symbol("x")
    zero = ctx.int(0)
    one = ctx.int(1)
    oo_r = ctx.const_inf()
    neg_oo_r = ctx.const_neg_inf()
    zoo_r = ctx.const_zoo()
    nan_r = ctx.const_nan()

    assert_symbolic_eq(one / zero, zoo)
    assert_symbolic_eq(zero / zero, nan)
    assert_symbolic_eq(zero**zero, S(1))
    assert_symbolic_eq(zero ** ctx.int(-2), zoo)
    assert_symbolic_eq(oo_r - oo_r, nan)
    assert_symbolic_eq(zero * oo_r, nan)
    assert_symbolic_eq(zero * zoo_r, nan)
    assert_symbolic_eq(oo_r + zoo_r, nan)
    assert_symbolic_eq(oo_r**zero, S(1))
    assert_symbolic_eq(zoo_r**zero, S(1))
    assert_symbolic_eq(nan_r**zero, S(1))
    assert_symbolic_eq(one**oo_r, nan)
    assert_symbolic_eq(one / oo_r, S(0))
    assert_symbolic_eq(one / neg_oo_r, S(0))
    assert_symbolic_eq(one / zoo_r, S(0))
    assert_symbolic_eq(x / zero, Mul(sx, zoo, evaluate=False))

    # Float64 contagion MUST survive evaluate=False!
    raw_1fx = (ctx.float64(1.0) * x).to_sympy(evaluate=False)
    assert isinstance(raw_1fx, Mul), f"expected Mul(1.0, x), got {raw_1fx!r}"
    assert Float(1.0) in raw_1fx.args
    assert_raw_sympy_canonical(raw_1fx)

    assert_symbolic_eq(ctx.float64(0.0) * x, S(0))
    assert_symbolic_eq(ctx.float64(0.0) + x, sx)
    assert_symbolic_eq(ctx.float64(1.0) * 0, S(0))
    assert_symbolic_eq(ctx.float64(1.0) + 0, Float(1.0))
    assert_symbolic_eq(x ** ctx.float64(1.0), Pow(sx, Float(1.0), evaluate=False))


def test_branch_cut_safety(ctx):
    x = ctx.symbol("x")
    y = ctx.symbol("y")
    sx = Symbol("x")
    sy = Symbol("y")
    half = ctx.rat(1, 2)

    # sqrt(-4*x) MUST be 2*sqrt(-x), NOT 2*I*sqrt(x)
    got = (-4 * x) ** half
    raw = got.to_sympy(evaluate=False)
    expected = 2 * sympy.sqrt(-sx)
    got.verify_invariants()
    assert raw == expected, f"branch-cut violation: got {raw!r}, expected {expected!r}"
    assert I not in raw.atoms(), f"spurious I introduced: {raw!r}"

    # (x*y)**(1/2) MUST NOT split
    raw_xy = ((x * y) ** half).to_sympy(evaluate=False)
    assert raw_xy == Pow(sx * sy, Rational(1, 2), evaluate=False)

    # (x**2)**(1/2) MUST NOT collapse to x
    raw_x2 = ((x**2) ** half).to_sympy(evaluate=False)
    assert raw_x2 == Pow(sx**2, Rational(1, 2), evaluate=False)


def test_noncommutative_mul_and_pow(ctx):
    x = ctx.symbol("x")
    A = ctx.symbol("A", commutative=False)
    B = ctx.symbol("B", commutative=False)
    sx = Symbol("x")
    sA = Symbol("A", commutative=False)
    sB = Symbol("B", commutative=False)

    assert A * B != B * A
    verify_against_sympy(A * B, sA * sB, check_structural=True)
    verify_against_sympy(A * B * A, sA * sB * sA, check_structural=True)
    verify_against_sympy(A * x * A, sx * sA**2, check_structural=True)
    verify_against_sympy(A * B * B**(-1) * A, sA**2, check_structural=True)
    verify_against_sympy((x * A) ** 2, sx**2 * sA**2, check_structural=True)
    verify_against_sympy((A * B) ** 2, (sA * sB) ** 2, check_structural=True)
    verify_against_sympy((-(A * A)) ** 2, sA**4, check_structural=True)
    # Non-commutative Add NEVER nests: scalar distributes cleanly across Add
    verify_against_sympy(1 - (1 + A), -sA, check_structural=True)
    verify_against_sympy((A + B) - A, sB, check_structural=True)
    verify_against_sympy(2 * (A + B) - (A + B), sA + sB, check_structural=True)
    verify_against_sympy(2 * (A + B), 2 * sA + 2 * sB, check_structural=True)


def test_fuzz_regressions_10k(ctx):
    i = ctx.const_i()
    two = ctx.int(2)
    zero = ctx.int(0)
    neg_half = ctx.rat(-1, 2)
    x = ctx.symbol("x")
    sx = Symbol("x")

    p = two**neg_half
    verify_against_sympy(i + p * p, I + Rational(1, 2), check_structural=True)
    verify_against_sympy(p * p * x, Rational(1, 2) * sx, check_structural=True)
    assert_symbolic_eq(zero ** ctx.int(-2) + i**neg_half, zoo)
    assert_symbolic_eq((1 + i) * (zero ** ctx.int(-2)), zoo)


def test_cross_context_isolation():
    c1 = rsym.Context()
    c2 = rsym.Context()
    x1 = c1.symbol("x")
    y2 = c2.symbol("y")
    for op in (operator.add, operator.sub, operator.mul, operator.truediv, operator.pow):
        with pytest.raises(ValueError, match="different Context"):
            op(x1, y2)
    assert x1 != y2


def test_zero_pool_leak_py(ctx):
    x = ctx.symbol("x")
    y = ctx.symbol("y")
    A = ctx.symbol("A", commutative=False)
    B = ctx.symbol("B", commutative=False)

    s0 = x + y
    p0 = x * y
    nc0 = A * B
    nodes_before = ctx.node_count()
    pools_before = ctx.pool_lens()
    assert ctx.scratch_lens() == (0, 0, 0)

    for _ in range(10_000):
        assert (x + y).expr_id() == s0.expr_id()
        assert (x * y).expr_id() == p0.expr_id()
        assert (A * B).expr_id() == nc0.expr_id()

    assert ctx.node_count() == nodes_before
    assert ctx.pool_lens() == pools_before
    assert ctx.scratch_lens() == (0, 0, 0)


def test_default_module_api_parse_and_round_trip():
    x, y = rsym.symbols("x y")
    A = rsym.Symbol("A", commutative=False)
    expr = 2 * x**2 - 3 * x * y + rsym.I * y + rsym.Rational(1, 2)
    expr.verify_invariants()
    sp_expr = expr.to_sympy(evaluate=False)
    back = rsym.from_sympy(sp_expr)
    assert back == expr

    parsed = rsym.parse("2*x**2 - 3*x*y + I*y + 1/2")
    assert parsed == expr

    parsed_nc = rsym.parse("A*x*A", symbols={"A": A})
    assert parsed_nc == A * x * A

    # Parse round-trip with display string
    e2 = rsym.parse(str(rsym.parse("sqrt(-4*x) + (x + y)/2")))
    assert e2 == rsym.parse("sqrt(-4*x) + (x + y)/2")


# --- Hypothesis fuzz generators ---


def _build_comm_exact(tree, ctx):
    sx = Symbol("x")
    sy = Symbol("y")
    sz = Symbol("z")
    sym_map = {"x": (ctx.symbol("x"), sx), "y": (ctx.symbol("y"), sy), "z": (ctx.symbol("z"), sz)}

    kind = tree[0]
    if kind == "int":
        v = tree[1]
        return ctx.int(v), S(v)
    if kind == "rat":
        n, d = tree[1], tree[2]
        return ctx.rat(n, d), Rational(n, d)
    if kind == "I":
        return ctx.const_i(), I
    if kind == "sym":
        return sym_map[tree[1]]
    if kind == "neg":
        ra, sa = _build_comm_exact(tree[1], ctx)
        return -ra, -sa
    if kind == "bin":
        op, l, r = tree[1], tree[2], tree[3]
        rl, sl = _build_comm_exact(l, ctx)
        rr, sr = _build_comm_exact(r, ctx)
        if op == "+":
            return rl + rr, sl + sr
        if op == "-":
            return rl - rr, sl - sr
        if op == "*":
            return rl * rr, sl * sr
        if op == "/":
            return rl / rr, sl / sr
    if kind == "pow":
        base, p, q = tree[1], tree[2], tree[3]
        rb, sb = _build_comm_exact(base, ctx)
        re = ctx.int(p) if q == 1 else ctx.rat(p, q)
        se = S(p) if q == 1 else Rational(p, q)
        return rb**re, sb**se
    raise ValueError(f"unknown node: {tree}")


comm_leaves = st.one_of(
    st.tuples(st.just("int"), st.integers(-6, 6)),
    st.tuples(st.just("rat"), st.integers(-5, 5), st.integers(2, 5)),
    st.just(("I",)),
    st.tuples(st.just("sym"), st.sampled_from(["x", "y", "z"])),
)

comm_trees = st.recursive(
    comm_leaves,
    lambda children: st.one_of(
        st.tuples(st.just("neg"), children),
        st.tuples(st.just("bin"), st.sampled_from(["+", "-", "*"]), children, children),
        st.tuples(st.just("pow"), children, st.sampled_from([-2, -1, 0, 1, 2, 3]), st.just(1)),
        st.tuples(st.just("pow"), children, st.sampled_from([-1, 1, 3]), st.just(2)),
    ),
    max_leaves=10,
)


@settings(max_examples=FUZZ_PER_TEST, deadline=None)
@given(tree=comm_trees)
def test_fuzz_commutative_exact(tree):
    ctx = rsym.Context()
    r_expr, s_expr = _build_comm_exact(tree, ctx)
    verify_against_sympy(r_expr, s_expr, allow_numeric_spotcheck=True)


def _build_noncomm(tree, ctx):
    sym_map = {
        "x": (ctx.symbol("x"), Symbol("x")),
        "y": (ctx.symbol("y"), Symbol("y")),
        "A": (ctx.symbol("A", commutative=False), Symbol("A", commutative=False)),
        "B": (ctx.symbol("B", commutative=False), Symbol("B", commutative=False)),
        "C": (ctx.symbol("C", commutative=False), Symbol("C", commutative=False)),
    }
    kind = tree[0]
    if kind == "int":
        return ctx.int(tree[1]), S(tree[1])
    if kind == "sym":
        return sym_map[tree[1]]
    if kind == "neg":
        ra, sa = _build_noncomm(tree[1], ctx)
        return -ra, -sa
    if kind == "bin":
        op, l, r = tree[1], tree[2], tree[3]
        rl, sl = _build_noncomm(l, ctx)
        rr, sr = _build_noncomm(r, ctx)
        if op == "+":
            return rl + rr, sl + sr
        if op == "-":
            return rl - rr, sl - sr
        if op == "*":
            return rl * rr, sl * sr
    if kind == "pow":
        base, e = tree[1], tree[2]
        rb, sb = _build_noncomm(base, ctx)
        return rb ** ctx.int(e), sb ** S(e)
    raise ValueError(f"unknown node: {tree}")


nc_leaves = st.one_of(
    st.tuples(st.just("int"), st.integers(-4, 4)),
    st.tuples(st.just("sym"), st.sampled_from(["x", "y", "A", "B", "C"])),
)

nc_trees = st.recursive(
    nc_leaves,
    lambda children: st.one_of(
        st.tuples(st.just("neg"), children),
        st.tuples(st.just("bin"), st.sampled_from(["+", "-", "*"]), children, children),
        st.tuples(st.just("pow"), children, st.sampled_from([0, 1, 2, 3])),
    ),
    max_leaves=8,
)


@settings(max_examples=FUZZ_PER_TEST, deadline=None)
@given(tree=nc_trees)
def test_fuzz_noncommutative(tree):
    ctx = rsym.Context()
    r_expr, s_expr = _build_noncomm(tree, ctx)
    # Keep SymPy exact expansion fast by skipping huge noncomm polynomial expansions.
    verify_against_sympy(r_expr, s_expr, allow_numeric_spotcheck=False)


def _build_mixed_float(tree, ctx):
    sym_map = {"x": (ctx.symbol("x"), Symbol("x")), "y": (ctx.symbol("y"), Symbol("y"))}
    kind = tree[0]
    if kind == "int":
        return ctx.int(tree[1]), S(tree[1])
    if kind == "float":
        f = tree[1]
        return ctx.float64(f), Float(f)
    if kind == "sym":
        return sym_map[tree[1]]
    if kind == "bin":
        op, l, r = tree[1], tree[2], tree[3]
        rl, sl = _build_mixed_float(l, ctx)
        rr, sr = _build_mixed_float(r, ctx)
        if op == "+":
            return rl + rr, sl + sr
        if op == "-":
            return rl - rr, sl - sr
        if op == "*":
            return rl * rr, sl * sr
    if kind == "pow":
        base, e = tree[1], tree[2]
        rb, sb = _build_mixed_float(base, ctx)
        return rb ** ctx.int(e), sb ** S(e)
    raise ValueError(f"unknown node: {tree}")


float_leaves = st.one_of(
    st.tuples(st.just("int"), st.integers(-4, 4)),
    st.tuples(st.just("float"), st.sampled_from([-2.5, -1.0, -0.0, 0.0, 0.5, 1.0, 1.5, 2.0])),
    st.tuples(st.just("sym"), st.sampled_from(["x", "y"])),
)

float_trees = st.recursive(
    float_leaves,
    lambda children: st.one_of(
        st.tuples(st.just("bin"), st.sampled_from(["+", "-", "*"]), children, children),
        st.tuples(st.just("pow"), children, st.sampled_from([0, 1, 2])),
    ),
    max_leaves=8,
)


@settings(max_examples=FUZZ_PER_TEST, deadline=None)
@given(tree=float_trees)
def test_fuzz_mixed_float64(tree):
    ctx = rsym.Context()
    r_expr, s_expr = _build_mixed_float(tree, ctx)
    verify_against_sympy(r_expr, s_expr, allow_numeric_spotcheck=True)


def _atom_nonfinite(name: str, ctx):
    if name == "oo":
        return ctx.const_inf(), oo
    if name == "-oo":
        return ctx.const_neg_inf(), -oo
    if name == "zoo":
        return ctx.const_zoo(), zoo
    if name == "nan":
        return ctx.const_nan(), nan
    if name == "I":
        return ctx.const_i(), I
    if name == "x":
        return ctx.symbol("x"), Symbol("x")
    v = int(name)
    return ctx.int(v), S(v)


@settings(max_examples=FUZZ_PER_TEST, deadline=None)
@given(
    op=st.sampled_from(["+", "-", "*", "/"]),
    a=st.sampled_from(["oo", "-oo", "zoo", "nan", "0", "1", "-1", "2", "I"]),
    b=st.sampled_from(["oo", "-oo", "zoo", "nan", "0", "1", "-1", "2", "I"]),
)
def test_fuzz_nonfinite_binary(op: str, a: str, b: str):
    ctx = rsym.Context()
    ra, sa = _atom_nonfinite(a, ctx)
    rb, sb = _atom_nonfinite(b, ctx)
    if op == "+":
        r_res, s_res = ra + rb, sa + sb
    elif op == "-":
        r_res, s_res = ra - rb, sa - sb
    elif op == "*":
        r_res, s_res = ra * rb, sa * sb
    else:
        r_res, s_res = ra / rb, sa / sb
    verify_against_sympy(r_res, s_res, allow_numeric_spotcheck=False)
