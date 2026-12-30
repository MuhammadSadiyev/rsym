"""Day-0 SymPy Oracle & PyO3 smoke tests for `rsym`."""

from __future__ import annotations

import gc
import math
import struct

import pytest
import rsym
import sympy
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import assert_numeric_eq, assert_symbolic_eq


def test_struct_layout_locks():
    assert rsym.expr_node_size() == 24
    assert rsym.expr_meta_size() == 16
    assert rsym.build_target() in ("msvc", "gnu", "gnullvm", "musl", "macos")


def test_oracle_dependencies_ready():
    assert sympy.__version__
    try:
        import symengine

        assert symengine.__version__
    except ImportError:
        pytest.skip("symengine optional wheel not installed")


def test_hash_consing_and_commutativity(ctx):
    a1 = ctx.int(42)
    a2 = ctx.int(42)
    assert a1 == a2
    assert a1.expr_id() == a2.expr_id()
    assert hash(a1) == hash(a2)
    assert ctx.node_count() == 1

    x = ctx.symbol("x")
    x2 = ctx.symbol("x", commutative=True)
    x_nc = ctx.symbol("x", commutative=False)
    assert x == x2
    assert x.is_commutative() is True
    assert x_nc.is_commutative() is False
    assert x != x_nc
    assert x.to_sympy() == sympy.Symbol("x", commutative=True)
    assert x_nc.to_sympy() == sympy.Symbol("x", commutative=False)


def test_constants_and_canonical_i(ctx):
    assert_symbolic_eq(ctx.const_i(), sympy.I)
    assert_symbolic_eq(ctx.const_pi(), sympy.pi)
    assert_symbolic_eq(ctx.const_e(), sympy.E)
    assert_symbolic_eq(ctx.const_inf(), sympy.oo)
    assert_symbolic_eq(ctx.const_neg_inf(), -sympy.oo)
    assert_symbolic_eq(ctx.const_zoo(), sympy.zoo)
    assert_symbolic_eq(ctx.const_nan(), sympy.nan)


def test_float64_canonicalization(ctx):
    pzero = ctx.float64(0.0)
    nzero = ctx.float64(-0.0)
    assert pzero == nzero
    assert pzero.expr_id() == nzero.expr_id()
    assert math.copysign(1.0, float(pzero.to_sympy())) == 1.0

    # Distinct quiet NaN bit payloads collapse to a single Const(NaN) node.
    nan1 = ctx.float64(math.nan)
    nan2 = ctx.float64(struct.unpack("<d", struct.pack("<Q", 0x7FF8_0000_0000_0042))[0])
    nan_const = ctx.const_nan()
    assert nan1 == nan2 == nan_const
    assert_numeric_eq(nan1, math.nan)

    assert ctx.float64(math.inf) == ctx.const_inf()
    assert ctx.float64(-math.inf) == ctx.const_neg_inf()


def test_node_budget_and_cache_hit():
    ctx = rsym.Context(max_nodes=2)
    a = ctx.int(1)
    _b = ctx.int(2)
    assert ctx.node_count() == 2
    assert ctx.max_nodes() == 2

    # Cache hit succeeds even at budget.
    assert ctx.int(1) == a

    # New unique node fails deterministically with MemoryError.
    with pytest.raises(MemoryError, match="budget"):
        ctx.int(3)
    assert ctx.node_count() == 2


def test_root_slots_released_on_drop(ctx):
    items = [ctx.int(i) for i in range(100)]
    assert ctx.live_roots() == 100
    del items
    gc.collect()
    assert ctx.live_roots() == 0


def test_no_mutex_deadlock_under_aggressive_gc(ctx):
    old_thresh = gc.get_threshold()
    gc.set_threshold(1, 1, 1)
    try:
        x = ctx.symbol("x")
        y = ctx.symbol("y")
        # Create cyclic garbage referencing live rsym.Expr handles in the same Context.
        for _ in range(10):
            a = [x + y]
            a.append(a)
            del a
            expr = (x + 2 * y) ** 3
            sp = expr.to_sympy(evaluate=False)
            back = ctx.from_sympy(sp)
            assert back == expr
            gc.collect()
        del x, y, expr, back
        gc.collect()
        assert ctx.live_roots() == 0
    finally:
        gc.set_threshold(*old_thresh)


def test_rat_division_by_zero_and_i64_min(ctx):
    with pytest.raises(ZeroDivisionError):
        ctx.rat(1, 0)
    i64_min = -(1 << 63)
    assert_symbolic_eq(ctx.rat(i64_min, -1), sympy.Integer(1 << 63))


@settings(max_examples=60, deadline=None)
@given(n=st.integers(min_value=-(10**60), max_value=10**60))
def test_hypothesis_integers(n: int):
    ctx = rsym.Context()
    assert_symbolic_eq(ctx.int(n), sympy.Integer(n))


@settings(max_examples=60, deadline=None)
@given(
    num=st.integers(min_value=-(1 << 63), max_value=(1 << 63) - 1),
    den=st.integers(min_value=-(1 << 63), max_value=(1 << 63) - 1).filter(lambda d: d != 0),
)
def test_hypothesis_rationals(num: int, den: int):
    ctx = rsym.Context()
    assert_symbolic_eq(ctx.rat(num, den), sympy.Rational(num, den))


@settings(max_examples=60, deadline=None)
@given(x=st.floats(allow_nan=True, allow_infinity=True))
def test_hypothesis_float64(x: float):
    ctx = rsym.Context()
    expr = ctx.float64(x)
    assert_numeric_eq(expr, x, rel_tol=1e-12, abs_tol=0.0)
