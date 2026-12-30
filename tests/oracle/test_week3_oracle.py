"""Week 3 SymPy oracle tests: `expand` (comm + noncomm + mixed) and `Poly` (`ZZ`/`QQ`)."""

from __future__ import annotations

import pytest
import rsym
import sympy
from hypothesis import given, settings
from hypothesis import strategies as st
from sympy import Rational, S, Symbol

from conftest import FUZZ_PER_TEST, assert_symbolic_eq, verify_against_sympy


def test_expand_commutative_and_special(ctx):
    x = ctx.symbol("x")
    y = ctx.symbol("y")
    z = ctx.symbol("z")
    sx, sy, sz = sympy.symbols("x y z")

    verify_against_sympy(((x + y + z + 1) ** 4).expand(), sympy.expand((sx + sy + sz + 1) ** 4))
    verify_against_sympy(((x + ctx.rat(1, 3)) ** 3).expand(), sympy.expand((sx + Rational(1, 3)) ** 3))
    verify_against_sympy(((x + ctx.float64(1.5)) ** 2).expand(), sympy.expand((sx + 1.5) ** 2))
    assert_symbolic_eq(((1 + ctx.const_i()) ** 10).expand(), sympy.expand((1 + sympy.I) ** 10))
    verify_against_sympy(((ctx.sqrt(x) + 1) ** 3).expand(), sympy.expand((sympy.sqrt(sx) + 1) ** 3))
    verify_against_sympy(((x + 1) ** (-2)).expand(), sympy.expand((sx + 1) ** (-2)))
    verify_against_sympy(((ctx.sin(x) + ctx.exp(y)) ** 3).expand(), sympy.expand((sympy.sin(sx) + sympy.exp(sy)) ** 3))
    verify_against_sympy(ctx.sin((x + 1) ** 2).expand(), sympy.sin(sx**2 + 2 * sx + 1))

    # Branch-cut safety preserved under expand: sqrt(-4*x) stays 2*sqrt(-x)
    assert_symbolic_eq((-4 * x) ** ctx.rat(1, 2), 2 * sympy.sqrt(-sx))
    assert_symbolic_eq(((-4 * x) ** ctx.rat(1, 2)).expand(), 2 * sympy.sqrt(-sx))


def test_expand_noncommutative_and_mixed(ctx):
    x = ctx.symbol("x")
    y = ctx.symbol("y")
    A = ctx.symbol("A", commutative=False)
    B = ctx.symbol("B", commutative=False)
    C = ctx.symbol("C", commutative=False)
    sx, sy = sympy.symbols("x y")
    sA, sB, sC = sympy.symbols("A B C", commutative=False)

    verify_against_sympy(((A + B) ** 3).expand(), sympy.expand((sA + sB) ** 3))
    verify_against_sympy(((x * A + y * B) ** 2).expand(), sympy.expand((sx * sA + sy * sB) ** 2))

    # 2x2 non-commuting matrix verification on (A + B + C)**4
    M1 = sympy.Matrix([[1, 2], [0, 1]])
    M2 = sympy.Matrix([[0, -1], [1, 2]])
    M3 = sympy.Matrix([[2, 1], [1, -1]])
    got_raw = ((A + B + C) ** 4).expand().to_sympy(evaluate=False)

    def eval_m(node):
        if node is sA:
            return M1
        if node is sB:
            return M2
        if node is sC:
            return M3
        if isinstance(node, sympy.Add):
            acc = eval_m(node.args[0])
            for a in node.args[1:]:
                acc = acc + eval_m(a)
            return acc
        if isinstance(node, sympy.Mul):
            acc = eval_m(node.args[0])
            for a in node.args[1:]:
                acc = acc * eval_m(a)
            return acc
        if isinstance(node, sympy.Pow):
            return eval_m(node.args[0]) ** int(node.args[1])
        return node

    assert eval_m(got_raw) == (M1 + M2 + M3) ** 4


def test_poly_zz_qq_orders_flat_and_overflow(ctx):
    x, y, z, w = (ctx.symbol(n) for n in ("x", "y", "z", "w"))
    gens = [x, y, z, w]
    sx, sy, sz, sw = sympy.symbols("x y z w")

    for order in ("lex", "grlex", "grevlex"):
        f = ctx.poly((1 + x + y + z) ** 2, gens, domain="ZZ", order=order)
        g = ctx.poly((1 + 2 * x - y + 3 * z) ** 2, gens, domain="ZZ", order=order)
        fg = f * g
        assert fg.try_div_exact(f) == g
        assert f.try_div_exact(g) is None

        q, r = (fg + ctx.poly(x, gens, domain="ZZ", order=order)).div_rem(f)
        assert (q * f + r) == (fg + ctx.poly(x, gens, domain="ZZ", order=order))

    # QQ domain check
    fq = ctx.poly(x + ctx.rat(1, 3) * y, gens, domain="QQ", order="grevlex")
    gq = ctx.poly(ctx.rat(2, 5) * x - y, gens, domain="QQ", order="grevlex")
    fgq = fq * gq
    assert fgq.try_div_exact(fq) == gq
    verify_against_sympy(fgq.as_expr(), (sx + Rational(1, 3) * sy) * (Rational(2, 5) * sx - sy))

    # Forced Flat fallback (> 16 vars)
    many = [ctx.symbol(f"v{i}") for i in range(18)]
    p_flat = ctx.poly(many[0] + many[17] + 1, many, domain="ZZ", order="grevlex")
    assert p_flat.storage_kind() == "flat_u32"
    p_flat2 = p_flat**2
    assert p_flat2.try_div_exact(p_flat) == p_flat

    # Forced i64 -> IBig overflow
    big_p = ctx.poly(10**10 * x + 1, [x], domain="ZZ", order="grevlex") ** 3
    assert big_p.coeff_kind() == "IBig"
    verify_against_sympy(big_p.as_expr(), (10**10 * sx + 1) ** 3)


def test_poly_zero_div_and_cross_context():
    c1 = rsym.Context()
    c2 = rsym.Context()
    x1 = c1.symbol("x")
    x2 = c2.symbol("x")
    p1 = c1.poly(x1 + 1, [x1])
    p0 = c1.poly(c1.int(0), [x1])
    p2 = c2.poly(x2 + 1, [x2])
    with pytest.raises(ZeroDivisionError):
        p1.div_rem(p0)
    with pytest.raises(ValueError, match="different Context"):
        _ = p1 * p2


def test_zero_pool_leak_poly_drop(ctx):
    x = ctx.symbol("x")
    y = ctx.symbol("y")
    for _ in range(50):
        p = ctx.poly(x + y, [x, y])
        p2 = p * p
        del p, p2
    del x, y
    assert ctx.live_roots() == 0


# --- Hypothesis fuzz tests for Week 3 ---

poly_coeffs = st.integers(-4, 4)
poly_terms = st.lists(
    st.tuples(poly_coeffs, st.integers(0, 2), st.integers(0, 2), st.integers(0, 2)),
    min_size=1,
    max_size=5,
)


def _make_poly_pair(terms, ctx, domain="ZZ"):
    x, y, z = ctx.symbol("x"), ctx.symbol("y"), ctx.symbol("z")
    sx, sy, sz = sympy.symbols("x y z")
    re = ctx.int(0)
    se = S(0)
    for c, a, b, d in terms:
        rc = ctx.int(c) if domain == "ZZ" else ctx.rat(c, 3)
        sc = S(c) if domain == "ZZ" else Rational(c, 3)
        re = re + rc * (x**a) * (y**b) * (z**d)
        se = se + sc * (sx**a) * (sy**b) * (sz**d)
    return re, se


@settings(max_examples=FUZZ_PER_TEST, deadline=None)
@given(t1=poly_terms, t2=poly_terms, order=st.sampled_from(["lex", "grlex", "grevlex"]))
def test_fuzz_poly_zz_mul_div(t1, t2, order):
    ctx = rsym.Context()
    gens = [ctx.symbol("x"), ctx.symbol("y"), ctx.symbol("z")]
    r1, s1 = _make_poly_pair(t1, ctx, "ZZ")
    r2, s2 = _make_poly_pair(t2, ctx, "ZZ")
    p1 = ctx.poly(r1, gens, domain="ZZ", order=order)
    p2 = ctx.poly(r2, gens, domain="ZZ", order=order)
    prod = p1 * p2
    verify_against_sympy(prod.as_expr(), s1 * s2, allow_numeric_spotcheck=False)
    if p2.num_terms() > 0:
        assert prod.try_div_exact(p2) == p1


@settings(max_examples=FUZZ_PER_TEST, deadline=None)
@given(t1=poly_terms, t2=poly_terms)
def test_fuzz_poly_qq_mul_div(t1, t2):
    ctx = rsym.Context()
    gens = [ctx.symbol("x"), ctx.symbol("y"), ctx.symbol("z")]
    r1, s1 = _make_poly_pair(t1, ctx, "QQ")
    r2, s2 = _make_poly_pair(t2, ctx, "QQ")
    p1 = ctx.poly(r1, gens, domain="QQ", order="grevlex")
    p2 = ctx.poly(r2, gens, domain="QQ", order="grevlex")
    prod = p1 * p2
    verify_against_sympy(prod.as_expr(), s1 * s2, allow_numeric_spotcheck=False)
    if p2.num_terms() > 0:
        assert prod.try_div_exact(p2) == p1
        q, r = p1.div_rem(p2)
        assert q * p2 + r == p1


@settings(max_examples=FUZZ_PER_TEST, deadline=None)
@given(t1=poly_terms, t2=poly_terms, exp=st.integers(0, 3))
def test_fuzz_expand_comm(t1, t2, exp):
    ctx = rsym.Context()
    r1, s1 = _make_poly_pair(t1, ctx, "ZZ")
    r2, s2 = _make_poly_pair(t2, ctx, "ZZ")
    re = (r1 * r2 + r1**exp).expand()
    se = sympy.expand(s1 * s2 + s1**exp)
    verify_against_sympy(re, se, allow_numeric_spotcheck=False)


def test_dos_expand_max_terms_budget_fast():
    import time

    ctx = rsym.Context(max_nodes=50_000)
    e = ctx.parse("(x + y + z + w + 1)**100")
    t0 = time.perf_counter()
    with pytest.raises(MemoryError):
        e.expand()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 50.0, f"DoS expand took {dt_ms:.2f} ms (must be < 50 ms)"
