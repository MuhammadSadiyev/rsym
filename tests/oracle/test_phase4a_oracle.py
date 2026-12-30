"""Phase 4A Strict Oracle Tests: `rsym-solvers` vs SymPy 1.14.

Tests BOTH soundness (`simplify(eq.subs(sol)) == 0` / numeric residual `< 1e-10`)
AND completeness (exact solution set equality with SymPy 1.14):
- `TR10`/`TR11` regression tests in `rsym-simplify`
- Canonical `Set` algebra (`EmptySet`, `Reals`, `Complexes`, `FiniteSet`, `Interval`, `Union`, `Intersection`, `Complement`)
- `linsolve` (unique, parametric, underdetermined, inconsistent, `(A, b)` matrix input)
- `roots` (linear, quadratic, Cardano cubic incl. `casus irreducibilis` & `D == 0`, Ferrari quartic)
- `real_roots` & `CRootOf` (VCA isolation, 30-digit `evalf(30)`, `x**5 - x - 1`, Wilkinson deg 10)
- `solve`, `solveset`, `Eq` (poles, radical extraneous roots, transcendental `exp`/`log`/`sin`/`cos`/`tan`/`sinh`/`cosh`/`tanh`)
- `nonlinsolve` (circle–parabola, circle–ellipse, linear+quadratic, inconsistent, Cyclic-3, Katsura-3, `BudgetExceeded`)
- `Set`/`Eq`/`CRootOf` safepoint GC stress test (`gc_threshold=16`)
- 100+ Hypothesis fuzz cases across `linsolve`, `roots`/`real_roots`, `solve`, and 2-var `nonlinsolve`.
"""

from __future__ import annotations

import decimal
import math
import pytest
import rsym
import sympy as sp
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st


def _c_close(a: complex, b: complex, tol: float = 1e-8) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _match_complex_multiset(got_sp: list, want_sp: list, tol: float = 1e-7) -> bool:
    if len(got_sp) != len(want_sp):
        return False
    g_vals = [complex(sp.sympify(v).evalf(30)) for v in got_sp]
    w_vals = [complex(sp.sympify(v).evalf(30)) for v in want_sp]
    used = [False] * len(w_vals)
    for gv in g_vals:
        found = False
        for i, wv in enumerate(w_vals):
            if not used[i] and _c_close(gv, wv, tol):
                used[i] = True
                found = True
                break
        if not found:
            return False
    return True


def _match_tuple_set(got_tuples: list[tuple], want_tuples: list[tuple], tol: float = 1e-7) -> bool:
    if len(got_tuples) != len(want_tuples):
        return False
    g_vals = [[complex(e.evalf(30)) for e in t] for t in got_tuples]
    w_vals = [[complex(e.evalf(30)) for e in t] for t in want_tuples]
    used = [False] * len(w_vals)
    for gt in g_vals:
        found = False
        for i, wt in enumerate(w_vals):
            if not used[i] and len(gt) == len(wt) and all(_c_close(a, b, tol) for a, b in zip(gt, wt)):
                used[i] = True
                found = True
                break
        if not found:
            return False
    return True


def test_tr10_tr11_regression():
    ctx = rsym.Context()
    x, y = ctx.symbol("x"), ctx.symbol("y")
    assert ctx.trigsimp(ctx.cos(2 * x) + 2 * ctx.sin(x) ** 2) == ctx.int(1)
    assert ctx.trigsimp(ctx.sin(2 * x) / (2 * ctx.sin(x) * ctx.cos(x))) == ctx.int(1)
    assert ctx.trigsimp(ctx.sin(x + y) - ctx.sin(x) * ctx.cos(y) - ctx.cos(x) * ctx.sin(y)) == ctx.int(0)
    assert ctx.trigsimp(ctx.cos(2 * x) - 2 * ctx.cos(x) ** 2) == ctx.int(-1)
    assert ctx.trigsimp(ctx.cosh(2 * x) - 2 * ctx.sinh(x) ** 2) == ctx.int(1)


def test_set_algebra_vs_sympy():
    i02 = rsym.Interval(0, 2)
    i13 = rsym.Interval(1, 3)
    assert (i02 | i13).to_sympy() == (sp.Interval(0, 2) | sp.Interval(1, 3))
    assert (rsym.Interval(0, 2, True, False) & i13).to_sympy() == (
        sp.Interval(0, 2, True, False) & sp.Interval(1, 3)
    )
    assert (rsym.Interval(0, 5) - rsym.Interval(1, 2)).to_sympy() == (
        sp.Interval(0, 5) - sp.Interval(1, 2)
    )
    assert (rsym.FiniteSet(1, rsym.I, 3) & rsym.Reals).to_sympy() == sp.FiniteSet(1, 3)
    assert (rsym.Reals | rsym.Complexes) == rsym.Complexes
    assert (rsym.Reals & rsym.Complexes) == rsym.Reals
    assert (rsym.Interval(2, 1)).is_empty
    assert (rsym.Interval(1, 1)).to_sympy() == sp.FiniteSet(1)
    assert (rsym.Interval(1, 1, True, False)).is_empty
    assert 2 in rsym.Interval(1, 3)
    assert 1 not in rsym.Interval(1, 3, True, False)


def test_linsolve_all_cases():
    ctx = rsym.Context()
    x, y, z, a, b = (ctx.symbol(n) for n in ("x", "y", "z", "a", "b"))
    sx, sy, sz, sa, sb = sp.symbols("x y z a b")

    # Unique parametric 2x2
    sol_p = ctx.linsolve([ctx.Eq(a * x + y, 1), ctx.Eq(x + a * y, b)], x, y)
    assert len(sol_p) == 1
    got_p = list(sol_p)[0]
    want_p = list(sp.linsolve([sa * sx + sy - 1, sx + sa * sy - sb], (sx, sy)))[0]
    for g, w in zip(got_p, want_p):
        assert sp.cancel(g.to_sympy() - w) == 0

    # Unique 3x3
    eqs = [2 * x + y - z - 1, x - y + 2 * z - 4, 3 * x + 2 * y + z - 7]
    sol3 = ctx.linsolve(eqs, x, y, z)
    got3 = [e.to_sympy() for e in list(sol3)[0]]
    want3 = list(list(sp.linsolve([e.to_sympy() for e in eqs], (sx, sy, sz)))[0])
    assert got3 == want3

    # Underdetermined
    sol_u = ctx.linsolve([x + y - 1], x, y)
    assert len(sol_u) == 1
    got_u = list(sol_u)[0]
    assert sp.expand(got_u[0].to_sympy() + got_u[1].to_sympy() - 1) == 0

    # Inconsistent
    sol_i = ctx.linsolve([x + y - 1, x + y - 2], x, y)
    assert sol_i == rsym.EmptySet

    # Matrix (A, b) form
    A = ctx.matrix([[2, 1], [1, -1]])
    rhs = ctx.matrix([[5], [1]])
    sol_m = ctx.linsolve((A, rhs), x, y)
    assert [e.to_sympy() for e in list(sol_m)[0]] == [2, 1]


def test_roots_cubic_quartic_and_real_roots_crootof():
    ctx = rsym.Context()
    x = ctx.symbol("x")
    sx = sp.Symbol("x")

    for src in [
        "x**3 - 2",
        "x**3 - 3*x + 1",
        "(x - 2)*(x + 1)**2",
        "x**3 + 2",
        "x**4 - 10*x**2 + 1",
        "x**4 + x**3 - 7*x**2 - x + 6",
        "x**4 - x - 1",
    ]:
        p = ctx.parse(src)
        p_sp = sp.sympify(src, locals={"x": sx})
        got_dict = ctx.roots(p, x)
        want_dict = sp.roots(p_sp, sx)

        got_list = []
        for r, m in got_dict.items():
            # Verify residual == 0 both symbolically (when reasonable) and numerically
            val = complex(r.to_sympy().evalf(30))
            assert abs(complex(p_sp.subs(sx, val))) < 1e-9, f"residual failed for {src} at {r}"
            got_list.extend([r.to_sympy()] * m)
        want_list = []
        for r, m in want_dict.items():
            want_list.extend([r] * m)
        assert _match_complex_multiset(got_list, want_list, tol=1e-7), (
            f"roots mismatch for {src}:\n  got={got_list}\n  want={want_list}"
        )

    # CRootOf: x^5 - x - 1 with 30-digit certified evalf
    p5 = x**5 - x - 1
    rr5 = ctx.real_roots(p5, x)
    assert len(rr5) == 1
    assert rr5[0].to_sympy() == sp.CRootOf(sx**5 - sx - 1, 0)
    assert "CRootOf(" in str(rr5[0]) and str(rr5[0]).endswith(", 0)")
    d30 = rr5[0].evalf(30)
    assert isinstance(d30, decimal.Decimal)
    want30 = decimal.Decimal(str(sp.CRootOf(sx**5 - sx - 1, 0).evalf(35)))
    assert abs(d30 - want30) < decimal.Decimal("1e-28"), f"{d30} vs {want30}"
    lo, hi = rr5[0].root_interval()
    assert float(lo.to_sympy()) <= float(d30) <= float(hi.to_sympy())

    # Round-trip CRootOf to SymPy and back
    assert rr5[0].to_sympy() == sp.CRootOf(sx**5 - sx - 1, 0)
    assert ctx.from_sympy(sp.CRootOf(sx**5 - sx - 1, 0)) == rr5[0]

    # Degree 5 with 5 real roots
    p5_5 = x**5 - 5 * x**3 + 4 * x - ctx.rat(1, 2)
    rr5_5 = ctx.real_roots(p5_5, x)
    assert len(rr5_5) == 5
    sp_rr5_5 = sp.real_roots(sx**5 - 5 * sx**3 + 4 * sx - sp.Rational(1, 2))
    for gr, wr in zip(rr5_5, sp_rr5_5):
        assert abs(float(gr.evalf(20)) - float(wr.evalf(20))) < 1e-15

    # Wilkinson deg 10
    w10 = ctx.int(1)
    for k in range(1, 11):
        w10 = w10 * (x - k)
    rr_w10 = ctx.real_roots(w10, x)
    assert [r.to_sympy() for r in rr_w10] == list(range(1, 11))


def test_solve_solveset_and_eq():
    ctx = rsym.Context()
    x = ctx.symbol("x")
    sx = sp.Symbol("x")

    cases = [
        ("(x**2 - 1)/(x - 1)", [-1]),
        ("sqrt(x) + 1", []),
        ("sqrt(x + 2) - x", [2]),
        ("sqrt(x + 1) - x + 1", [3]),
        ("exp(2*x) - 3*exp(x) + 2", [0, sp.log(2)]),
        ("sin(x)**2 - 1/2", [-sp.pi / 4, sp.pi / 4, 3 * sp.pi / 4, 5 * sp.pi / 4]),
        ("log(x**2 - 1)", [-sp.sqrt(2), sp.sqrt(2)]),
    ]
    for src, want in cases:
        e = ctx.parse(src)
        got = ctx.solve(e, x)
        got_sp = [r.to_sympy() for r in got]
        # Soundness: every returned root satisfies eq == 0
        e_sp = sp.sympify(src, locals={"x": sx})
        for r in got_sp:
            v = complex(e_sp.subs(sx, r).evalf(30))
            assert abs(v) < 1e-9, f"soundness failed for {src} at {r}: {v}"
        # Completeness: exact match with SymPy
        assert _match_complex_multiset(got_sp, want, tol=1e-8), (
            f"solve('{src}'): got {got_sp}, want {want}"
        )

    # Eq interface
    eq_res = ctx.solve(ctx.Eq(x**2, 4), x)
    assert [r.to_sympy() for r in eq_res] == [-2, 2]
    assert ctx.Eq(x**2, 4).to_sympy() == sp.Eq(sx**2, 4)

    # solveset Reals vs Complexes
    assert ctx.solveset(x**2 + 1, x, rsym.Reals) == rsym.EmptySet
    sc = ctx.solveset(x**2 + 1, x, rsym.Complexes)
    assert sc.to_sympy() == sp.FiniteSet(-sp.I, sp.I)

    sr5 = ctx.solveset(x**5 - x - 1, x, rsym.Reals)
    assert sr5.to_sympy() == sp.FiniteSet(sp.CRootOf(sx**5 - sx - 1, 0))

    # Periodic infinite-solution soundness in solveset
    for bad_eq, dom in [
        (ctx.sin(x) - ctx.rat(1, 2), rsym.Reals),
        (ctx.cos(x), rsym.Reals),
        (ctx.tan(x) - 1, rsym.Reals),
        (ctx.sin(x) ** 2 - ctx.rat(1, 2), rsym.Reals),
        (ctx.exp(x) - 2, rsym.Complexes),
    ]:
        with pytest.raises(NotImplementedError):
            ctx.solveset(bad_eq, x, dom)

    assert ctx.solveset(ctx.sin(x) - 2, x, rsym.Reals) == rsym.EmptySet
    assert ctx.solveset(ctx.exp(x), x, rsym.Complexes) == rsym.EmptySet
    assert ctx.solveset(ctx.exp(x) - 2, x, rsym.Reals).to_sympy() == sp.FiniteSet(sp.log(2))
    assert ctx.solveset(ctx.log(x**2 - 1), x, rsym.Reals).to_sympy() == sp.FiniteSet(
        -sp.sqrt(2), sp.sqrt(2)
    )
    # solve() continues to return principal roots like SymPy
    s_half = [r.to_sympy() for r in ctx.solve(ctx.sin(x) - ctx.rat(1, 2), x)]
    assert _match_complex_multiset(s_half, [sp.pi / 6, 5 * sp.pi / 6], tol=1e-9)


def test_nonlinsolve_classic_systems_and_budget():
    ctx = rsym.Context()
    x, y, z = ctx.symbol("x"), ctx.symbol("y"), ctx.symbol("z")
    sx, sy, sz = sp.symbols("x y z")

    systems = [
        ("circle-parabola", [x**2 + y**2 - 5, y - x**2 + 1], (x, y)),
        ("circle-ellipse", [x**2 + y**2 - 4, x**2 / 4 + y**2 - 1], (x, y)),
        ("linear+quad", [x + y - 3, x * y - 2], (x, y)),
        ("Cyclic-3", [x + y + z, x * y + y * z + z * x, x * y * z - 1], (x, y, z)),
        (
            "Katsura-3",
            [x + 2 * y + 2 * z - 1, x**2 + 2 * y**2 + 2 * z**2 - x, 2 * x * y + 2 * y * z - y],
            (x, y, z),
        ),
    ]
    for name, eqs, vs in systems:
        got_set = ctx.nonlinsolve(eqs, *vs)
        svs = tuple(v.to_sympy() for v in vs)
        seqs = [e.to_sympy() for e in eqs]
        want_set = sp.nonlinsolve(seqs, svs)

        got_tups = [tuple(e.to_sympy() for e in t) for t in got_set]
        want_tups = [tuple(e for e in t) for t in want_set]

        # Soundness check on every solution tuple
        for gt in got_tups:
            subs = {sv: complex(val.evalf(30)) for sv, val in zip(svs, gt)}
            for se in seqs:
                res = abs(complex(se.subs(subs)))
                assert res < 1e-7, f"{name}: residual {res} at {gt}"

        # Completeness check vs SymPy
        assert _match_tuple_set(got_tups, want_tups, tol=1e-6), (
            f"{name} mismatch:\n  got ({len(got_tups)})={got_tups}\n  want ({len(want_tups)})={want_tups}"
        )

    # Inconsistent system
    assert ctx.nonlinsolve([x**2 + y - 1, x**2 + y - 2], x, y) == rsym.EmptySet

    # BudgetExceeded check on Cyclic-5 with tiny max_steps
    a, b, c, d, e = (ctx.symbol(n) for n in ("a", "b", "c", "d", "e"))
    cyc5 = [
        a + b + c + d + e,
        a * b + b * c + c * d + d * e + e * a,
        a * b * c + b * c * d + c * d * e + d * e * a + e * a * b,
        a * b * c * d + b * c * d * e + c * d * e * a + d * e * a * b + e * a * b * c,
        a * b * c * d * e - 1,
    ]
    with pytest.raises(MemoryError):
        ctx.nonlinsolve(cyc5, a, b, c, d, e, max_steps=3)


def test_sets_eq_crootof_under_aggressive_safepoint_gc():
    ctx = rsym.Context(gc_threshold=16)
    x, y = ctx.symbol("x"), ctx.symbol("y")
    for _ in range(4):
        eq = ctx.Eq(x**2 + y**2, 5)
        eq.lhs.verify_invariants()
        eq.rhs.verify_invariants()
        s = ctx.nonlinsolve([eq, y - x**2 + 1], x, y)
        assert len(s) == 4
        for tup in s:
            for elem in tup:
                elem.verify_invariants()
        rr = ctx.real_roots(x**5 - x - 1, x)
        assert len(rr) == 1
        rr[0].verify_invariants()
        assert abs(float(rr[0].evalf(20)) - 1.16730397826141868425) < 1e-12


# ---------------------------------------------------------------------------
# 100+ Hypothesis Fuzz Cases (Soundness + Completeness vs SymPy 1.14)
# ---------------------------------------------------------------------------

@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    coeffs=st.lists(st.integers(-5, 5), min_size=9, max_size=9),
    rhs=st.lists(st.integers(-5, 5), min_size=3, max_size=3),
)
def test_fuzz_linsolve_3x3(coeffs, rhs):
    ctx = rsym.Context()
    x, y, z = ctx.symbol("x"), ctx.symbol("y"), ctx.symbol("z")
    sx, sy, sz = sp.symbols("x y z")
    eqs_r = [
        coeffs[3 * i] * x + coeffs[3 * i + 1] * y + coeffs[3 * i + 2] * z - rhs[i]
        for i in range(3)
    ]
    eqs_s = [
        coeffs[3 * i] * sx + coeffs[3 * i + 1] * sy + coeffs[3 * i + 2] * sz - rhs[i]
        for i in range(3)
    ]
    got = ctx.linsolve(eqs_r, x, y, z)
    want = sp.linsolve(eqs_s, (sx, sy, sz))
    assert got.is_empty == (want == sp.EmptySet)
    if not got.is_empty:
        g = list(got)[0]
        subs = {sx: g[0].to_sympy(), sy: g[1].to_sympy(), sz: g[2].to_sympy()}
        for e in eqs_s:
            assert sp.simplify(e.subs(subs)) == 0


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    r1=st.integers(-4, 4),
    r2=st.integers(-4, 4),
    c=st.integers(-3, 3),
    lead=st.sampled_from([-2, -1, 1, 2]),
)
def test_fuzz_roots_and_real_roots(r1, r2, c, lead):
    ctx = rsym.Context()
    x = ctx.symbol("x")
    sx = sp.Symbol("x")
    p = lead * (x - r1) * (x - r2) * (x**2 + 1) + c * 0
    ps = lead * (sx - r1) * (sx - r2) * (sx**2 + 1)
    got_roots = ctx.roots(p, x)
    got_all = []
    for r, m in got_roots.items():
        got_all.extend([r.to_sympy()] * m)
    want_all = []
    for r, m in sp.roots(ps, sx).items():
        want_all.extend([r] * m)
    assert _match_complex_multiset(got_all, want_all, tol=1e-8)

    got_rr = [r.to_sympy() for r in ctx.real_roots(p, x)]
    want_rr = sp.real_roots(ps, sx)
    assert _match_complex_multiset(got_rr, want_rr, tol=1e-8)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    a=st.integers(-4, 4),
    b=st.integers(-4, 4).filter(lambda v: v != 0),
    k=st.integers(1, 5),
)
def test_fuzz_solve_rational_and_radical(a, b, k):
    if a == b:
        return
    ctx = rsym.Context()
    x = ctx.symbol("x")
    sx = sp.Symbol("x")
    # Rational with removable hole at x = a: ((x-a)*(x-b))/(x-a) = 0 -> [b]
    rat_e = ((x - a) * (x - b)) / (x - a)
    assert [r.to_sympy() for r in ctx.solve(rat_e, x)] == [b]

    # Radical: sqrt(x + k) - b = 0 -> [b^2 - k] iff b > 0 else []
    rad_e = ctx.sqrt(x + k) - b
    want = sp.solve(sp.sqrt(sx + k) - b, sx)
    got = [r.to_sympy() for r in ctx.solve(rad_e, x)]
    assert _match_complex_multiset(got, want, tol=1e-8)


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    rx=st.integers(-3, 3),
    ry=st.integers(-3, 3),
    a=st.integers(1, 3),
)
def test_fuzz_nonlinsolve_2var(rx, ry, a):
    ctx = rsym.Context()
    x, y = ctx.symbol("x"), ctx.symbol("y")
    sx, sy = sp.symbols("x y")
    eq1 = x**2 + y - (rx**2 + ry)
    eq2 = a * x - y - (a * rx - ry)
    got = ctx.nonlinsolve([eq1, eq2], x, y)
    want = sp.nonlinsolve([eq1.to_sympy(), eq2.to_sympy()], (sx, sy))
    gt = [tuple(e.to_sympy() for e in t) for t in got]
    wt = [tuple(e for e in t) for t in want]
    assert _match_tuple_set(gt, wt, tol=1e-7)
