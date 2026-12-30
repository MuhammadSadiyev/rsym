"""Phase 3C Strict Oracle Tests: Fu `trigsimp`, Algebraic Simplifiers & Cost-Guided `simplify`.

Verified against SymPy 1.14:
- Fu-Zhong-Zeng (2006) trig & hyperbolic identities + Morrie's law
- 3A + 3C integration: 3D Euler rotation matrix `(R * R.T).simplify() == eye(3)`, `simplify(R.det()) == 1`
- Branch-cut safety (`force=False` default vs `force=True`) for `powsimp`, `powdenest`, `logcombine`
- `radsimp` (2-sqrt & 3-sqrt & symbolic denominators), `ratsimp`, `collect`, `exptrigsimp`
- 150+ Hypothesis fuzz expressions checking numerical equivalence, `count_ops` non-worsening, and idempotence!
"""

from __future__ import annotations

import os
import rsym
import sympy as sp
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


def _make_euler_matrix(ctx: rsym.Context, a, b, c):
    ca, sa = ctx.cos(a), ctx.sin(a)
    cb, sb = ctx.cos(b), ctx.sin(b)
    cc, sc = ctx.cos(c), ctx.sin(c)
    rz = ctx.matrix([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    ry = ctx.matrix([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    rx = ctx.matrix([[1, 0, 0], [0, cc, -sc], [0, sc, cc]])
    return rz * ry * rx


def test_fu_trig_and_hyperbolic_killers():
    ctx = rsym.Context()
    cases = [
        ("sin(x)**6 + cos(x)**6 + 3*sin(x)**2*cos(x)**2", "1"),
        ("sin(x)**4 - cos(x)**4", "-cos(2*x)"),
        ("sin(x)*cos(y) + cos(x)*sin(y)", "sin(x + y)"),
        ("sin(x)*cos(y) - cos(x)*sin(y)", "sin(x - y)"),
        ("cos(x)*cos(y) - sin(x)*sin(y)", "cos(x + y)"),
        ("cos(x)*cos(y) + sin(x)*sin(y)", "cos(x - y)"),
        ("(tan(x) + tan(y)) / (1 - tan(x)*tan(y))", "tan(x + y)"),
        ("cos(x)*cos(2*x)*cos(4*x)", "sin(8*x)/(8*sin(x))"),
        ("sin(x)*cos(x)*cos(2*x)*cos(4*x)", "sin(8*x)/8"),
        ("cosh(x)**2 - sinh(x)**2", "1"),
        ("sinh(x)*cosh(y) + cosh(x)*sinh(y)", "sinh(x + y)"),
        ("cosh(x)*cosh(y) + sinh(x)*sinh(y)", "cosh(x + y)"),
        ("sinh(x)*sinh(y) - cosh(x)*cosh(y)", "-cosh(x - y)"),
        ("cosh(x)*cosh(y) - sinh(x)*sinh(y)", "cosh(x - y)"),
    ]
    for src, want in cases:
        got = ctx.trigsimp(ctx.parse(src))
        exp_node = ctx.parse(want)
        assert got == exp_node, f"trigsimp('{src}'): got {got}, want {exp_node}"

    # Symmetric ExprId ordering where cosh is interned before sinh
    ctx_sym = rsym.Context()
    x, y = ctx_sym.symbol("x"), ctx_sym.symbol("y")
    cy, cx = ctx_sym.cosh(y), ctx_sym.cosh(x)
    sx, sy = ctx_sym.sinh(x), ctx_sym.sinh(y)
    assert ctx_sym.trigsimp(sx * cy + cx * sy) == ctx_sym.sinh(x + y)
    assert ctx_sym.trigsimp(sx * sy - cx * cy) == -ctx_sym.cosh(x - y)


def test_3d_euler_rotation_matrix_simplify():
    ctx = rsym.Context()
    a, b, c = ctx.symbol("a"), ctx.symbol("b"), ctx.symbol("c")
    rot = _make_euler_matrix(ctx, a, b, c)
    assert (rot * rot.T).simplify() == ctx.eye(3)
    assert ctx.simplify(rot.det()) == ctx.int(1)


def test_matrix_safepoint_gc_threshold_no_corruption():
    ctx = rsym.Context(gc_threshold=16)
    a, b, c = ctx.symbol("a"), ctx.symbol("b"), ctx.symbol("c")
    for _ in range(3):
        rot = _make_euler_matrix(ctx, a, b, c)
        rrt = (rot * rot.T).simplify()
        assert rrt == ctx.eye(3)
        for i in range(3):
            for j in range(3):
                rrt[i, j].verify_invariants()

        m = ctx.matrix([[a, b], [c, a + 1]])
        mi = m.inv()
        prod = (m * mi).simplify()
        assert prod == ctx.eye(2)
        for i in range(2):
            for j in range(2):
                mi[i, j].verify_invariants()
                prod[i, j].verify_invariants()

        h = ctx.hessian(a**2 * b + ctx.sin(a * b), [a, b])
        assert h.shape == (2, 2)
        assert h[0, 1] == h[1, 0]
        for i in range(2):
            for j in range(2):
                h[i, j].verify_invariants()


def test_branch_cut_safety_powsimp_powdenest_logcombine():
    ctx = rsym.Context()
    x, y = ctx.symbol("x"), ctx.symbol("y")
    xp = ctx.symbol("xp", positive=True)
    yp = ctx.symbol("yp", positive=True)
    a_real = ctx.symbol("a", real=True)
    b_real = ctx.symbol("b", real=True)

    # powsimp: same base always safe
    assert ctx.powsimp(ctx.exp(x) * ctx.exp(y)) == ctx.exp(x + y)
    assert ctx.powsimp(x**a_real * x**b_real) == x ** (a_real + b_real)

    # powsimp: generic sqrt(x)*sqrt(y) MUST NOT combine when force=False
    g_prod = ctx.sqrt(x) * ctx.sqrt(y)
    assert ctx.powsimp(g_prod, force=False) == g_prod
    assert ctx.powsimp(g_prod, force=True) == ctx.sqrt(x * y)
    # Nonnegative/positive bases combine safely even with force=False
    p_prod = ctx.sqrt(xp) * ctx.sqrt(yp)
    assert ctx.powsimp(p_prod, force=False) == ctx.sqrt(xp * yp)
    # sqrt(-1)*sqrt(-1) == -1 (never +1)
    assert ctx.powsimp(ctx.sqrt(-1) * ctx.sqrt(-1), force=False) == ctx.int(-1)

    # powdenest
    nest = (x**2) ** ctx.rat(1, 2)
    assert ctx.powdenest(nest, force=False) == nest
    assert ctx.powdenest(nest, force=True) == x
    assert ctx.powdenest((xp**2) ** ctx.rat(1, 2), force=False) == xp

    # logcombine: log(-1) + log(-1) == 2*I*pi (never 0!)
    l_neg = ctx.log(-1) + ctx.log(-1)
    assert ctx.logcombine(l_neg, force=False).to_sympy() == 2 * sp.I * sp.pi
    # generic log(x) + log(y) MUST NOT combine with force=False
    l_gen = ctx.log(x) + ctx.log(y)
    assert ctx.logcombine(l_gen, force=False) == l_gen
    assert ctx.logcombine(l_gen, force=True) == ctx.log(x * y)
    # positive bases + real coeffs combine safely with force=False
    l_pos = a_real * ctx.log(xp) + b_real * ctx.log(yp)
    assert ctx.logcombine(l_pos, force=False) == ctx.log(xp**a_real * yp**b_real)


def test_radsimp_collect_ratsimp_exptrigsimp():
    ctx = rsym.Context()
    sx, sa, sb = sp.symbols("x a b")

    # radsimp
    assert ctx.radsimp(ctx.parse("1/(sqrt(2) + sqrt(3))")) == ctx.parse("sqrt(3) - sqrt(2)")
    r_sym = ctx.radsimp(ctx.parse("1/(a + b*sqrt(2))")).to_sympy()
    assert sp.expand(sp.simplify(r_sym - (sa - sb * sp.sqrt(2)) / (sa**2 - 2 * sb**2))) == 0
    assert ctx.radsimp(ctx.parse("1/(1 + sqrt(2) + sqrt(3))")) == ctx.parse(
        "(2 + sqrt(2) - sqrt(6))/4"
    )

    # ratsimp
    e_rat = ctx.parse("1/(x - 1) - 1/(x + 1)")
    assert sp.cancel(ctx.ratsimp(e_rat).to_sympy() - 2 / (sx**2 - 1)) == 0

    # collect
    x, a, b = ctx.symbol("x"), ctx.symbol("a"), ctx.symbol("b")
    c_res = ctx.collect(a * x**2 + b * x**2 + a * x - x + 3, x)
    assert sp.expand(c_res.to_sympy() - (sa * sx**2 + sb * sx**2 + sa * sx - sx + 3)) == 0
    assert "(a + b)*x**2" in str(c_res) or "(a + b)" in str(c_res)

    # exptrigsimp
    assert ctx.exptrigsimp(ctx.parse("exp(I*x) + exp(-I*x)")) == ctx.parse("2*cos(x)")
    assert ctx.exptrigsimp(ctx.parse("exp(x) - exp(-x)")) == ctx.parse("2*sinh(x)")
    assert ctx.exptrigsimp(ctx.parse("exp(x) + exp(-x)")) == ctx.parse("2*cosh(x)")
    assert ctx.exptrigsimp(ctx.parse("cosh(x) + sinh(x)")) == ctx.parse("exp(x)")


def test_simplify_pipeline_and_module_api():
    x = rsym.Symbol("x")
    y = rsym.Symbol("y")
    assert rsym.simplify((x**2 - 1) / (x - 1)) == x + 1
    assert rsym.simplify(rsym.sin(x) ** 2 + rsym.cos(x) ** 2) == rsym.Integer(1)
    assert rsym.simplify(rsym.sin(x) * rsym.cos(y) + rsym.cos(x) * rsym.sin(y)) == rsym.sin(x + y)
    assert rsym.count_ops(x + 1) >= 1


@st.composite
def _simp_strategy(draw):
    pool = [
        "x",
        "y",
        "sin(x)**2 + cos(x)**2",
        "sin(x)**4 - cos(x)**4",
        "cosh(x)**2 - sinh(x)**2",
        "(x**2 - 1)/(x - 1)",
        "(x**2 + 2*x + 1)/(x + 1)",
        "1/(x - 1) - 1/(x + 1)",
        "exp(x)*exp(y)",
        "exp(x) + exp(-x)",
        "exp(I*x) + exp(-I*x)",
        "log(x) + log(y)",
        "1/(sqrt(2) + sqrt(3))",
        "sin(x)*cos(y) + cos(x)*sin(y)",
        "cos(x)*cos(2*x)*cos(4*x)",
    ]
    a = draw(st.sampled_from(pool))
    op = draw(st.sampled_from(["none", "add", "mul", "sub"]))
    if op == "none":
        return a
    b = draw(st.sampled_from(["1", "2", "x", "sin(x)", "cos(y)", "sin(x)**2 + cos(x)**2"]))
    if op == "add":
        return f"({a}) + ({b})"
    if op == "sub":
        return f"({a}) - ({b})"
    return f"({a}) * ({b})"


_ENV_FUZZ_3C = os.environ.get("RSYM_FUZZ_EXAMPLES")
_FUZZ_3C = max(160, int(_ENV_FUZZ_3C) // 4) if _ENV_FUZZ_3C else 20


@settings(max_examples=_FUZZ_3C, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(src=_simp_strategy())
def test_fuzz_simplify_equiv_non_worsening_idempotent(src):
    ctx = rsym.Context()
    sx, sy = sp.symbols("x y", positive=True)
    e = ctx.parse(src, {"x": ctx.symbol("x", positive=True), "y": ctx.symbol("y", positive=True)})
    s1 = ctx.simplify(e)
    s2 = ctx.simplify(s1)

    # 1. Non-worsening complexity
    assert s1.count_ops() <= e.count_ops(), f"ops grew for '{src}': {e.count_ops()} -> {s1.count_ops()}"
    # 2. Idempotence (zero oscillation!)
    assert s2 == s1, f"not idempotent for '{src}':\n  s1={s1}\n  s2={s2}"

    # 3. Exact numeric equivalence on positive real test points
    e_sp = e.to_sympy(evaluate=True)
    s_sp = s1.to_sympy(evaluate=True)
    for xv, yv in ((0.7, 1.3), (1.1, 0.4)):
        v0 = complex(e_sp.subs({sx: xv, sy: yv}).evalf())
        v1 = complex(s_sp.subs({sx: xv, sy: yv}).evalf())
        if abs(v0) > 1e-12:
            assert abs(v1 - v0) / max(1.0, abs(v0)) < 1e-9, (
                f"numeric mismatch for '{src}': {v0} vs {v1} (s1={s1})"
            )
        else:
            assert abs(v1 - v0) < 1e-9, f"numeric mismatch for '{src}': {v0} vs {v1} (s1={s1})"
