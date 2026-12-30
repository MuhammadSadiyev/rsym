"""Phase 3C Honest Benchmarks: Fu `trigsimp`, Algebraic Simplifiers & `simplify` vs SymPy 1.14.

Cold `Context`, cleared SymPy `@cacheit`, exact correctness verification on every benchmark.
"""

from __future__ import annotations

import gc
import statistics
import sys
import time

import rsym
import sympy as sp
from sympy.simplify.fu import fu


def median_cold_time(setup_fn, op_fn, min_repeats: int = 10, min_window_s: float = 0.25, warmup: int = 2):
    gc.collect()
    res = None
    for _ in range(warmup):
        res = op_fn(setup_fn())
    times = []
    elapsed = 0.0
    while len(times) < min_repeats or elapsed < min_window_s:
        st = setup_fn()
        t0 = time.perf_counter()
        res = op_fn(st)
        dt = time.perf_counter() - t0
        times.append(dt)
        elapsed += dt
    return statistics.median(times), len(times), res


def median_sp(fn, repeats: int = 3, warmup: int = 1):
    gc.collect()
    res = None
    for _ in range(warmup):
        sp.core.cache.clear_cache()
        res = fn()
    times = []
    for _ in range(repeats):
        sp.core.cache.clear_cache()
        t0 = time.perf_counter()
        res = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), res


def make_euler_sp():
    a, b, c = sp.symbols("a b c")
    rz = sp.Matrix([[sp.cos(a), -sp.sin(a), 0], [sp.sin(a), sp.cos(a), 0], [0, 0, 1]])
    ry = sp.Matrix([[sp.cos(b), 0, sp.sin(b)], [0, 1, 0], [-sp.sin(b), 0, sp.cos(b)]])
    rx = sp.Matrix([[1, 0, 0], [0, sp.cos(c), -sp.sin(c)], [0, sp.sin(c), sp.cos(c)]])
    return rz * ry * rx


def make_euler_rsym(ctx: rsym.Context):
    a, b, c = ctx.symbol("a"), ctx.symbol("b"), ctx.symbol("c")
    rz = ctx.matrix([[ctx.cos(a), -ctx.sin(a), 0], [ctx.sin(a), ctx.cos(a), 0], [0, 0, 1]])
    ry = ctx.matrix([[ctx.cos(b), 0, ctx.sin(b)], [0, 1, 0], [-ctx.sin(b), 0, ctx.cos(b)]])
    rx = ctx.matrix([[1, 0, 0], [0, ctx.cos(c), -ctx.sin(c)], [0, ctx.sin(c), ctx.cos(c)]])
    return rz * ry * rx


def main():
    print(f"Python {sys.version.split()[0]} | SymPy {sp.__version__}  (COLD Context, @cacheit cleared)", flush=True)
    print("=" * 102, flush=True)

    sx, sy = sp.symbols("x y")
    sxp, syp = sp.symbols("xp yp", positive=True)

    trig_cases = [
        ("sin^6+cos^6+3s2c2", "sin(x)**6 + cos(x)**6 + 3*sin(x)**2*cos(x)**2", "1"),
        ("TR10i sin(x+y)", "sin(x)*cos(y) + cos(x)*sin(y)", "sin(x + y)"),
        ("TR12i tan(x+y)", "(tan(x) + tan(y)) / (1 - tan(x)*tan(y))", "tan(x + y)"),
        ("TRmorrie cos chain", "cos(x)*cos(2*x)*cos(4*x)", "sin(8*x)/(8*sin(x))"),
    ]

    for label, src, want in trig_cases:
        se = sp.sympify(src, locals={"x": sx, "y": sy})
        def setup(s=src):
            c = rsym.Context()
            return c, c.parse(s)
        t_r, nr, r_res = median_cold_time(setup, lambda st: st[0].trigsimp(st[1]))
        t_ts, _ = median_sp(lambda e=se: sp.trigsimp(e), repeats=3, warmup=1)
        t_fu, _ = median_sp(lambda e=se: fu(e), repeats=3, warmup=1)
        assert str(r_res) == str(rsym.parse(want)), f"mismatch for {label}: {r_res}"
        print(
            f"[3C-TRIG] {label:21s}: rsym {t_r*1e3:6.3f} ms (n={nr:4d}) | "
            f"sp.trigsimp {t_ts*1e3:6.2f} ms ({t_ts/t_r:6.1f}x) | "
            f"fu {t_fu*1e3:6.2f} ms ({t_fu/t_r:6.1f}x)",
            flush=True,
        )

    # 3D Euler R * R.T (all 9 entries) & det(R)
    r_sp = make_euler_sp()
    rrt_sp = r_sp * r_sp.T
    det_sp = r_sp.det()

    def setup_rrt():
        c = rsym.Context()
        r = make_euler_rsym(c)
        return c, r * r.T

    t_r_rrt, nr, res_rrt = median_cold_time(setup_rrt, lambda st: st[1].simplify())
    assert res_rrt == rsym.Context().eye(3) or str(res_rrt) == "Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])"
    t_s_rrt, _ = median_sp(lambda: rrt_sp.applyfunc(sp.trigsimp), repeats=1, warmup=0)
    print(
        f"[3C-EUL]  R*R.T (9 entries)    : rsym {t_r_rrt*1e3:6.3f} ms (n={nr:4d}) | "
        f"sp.trigsimp {t_s_rrt*1e3:6.2f} ms ({t_s_rrt/t_r_rrt:6.1f}x)",
        flush=True,
    )

    def setup_det():
        c = rsym.Context()
        r = make_euler_rsym(c)
        return c, r.det()

    t_r_det, nr, res_det = median_cold_time(setup_det, lambda st: st[0].simplify(st[1]))
    assert str(res_det) == "1"
    t_s_det, _ = median_sp(lambda: sp.trigsimp(det_sp), repeats=1, warmup=0)
    print(
        f"[3C-EUL]  simplify(det(R))     : rsym {t_r_det*1e3:6.3f} ms (n={nr:4d}) | "
        f"sp.trigsimp {t_s_det*1e3:6.2f} ms ({t_s_det/t_r_det:6.1f}x)",
        flush=True,
    )

    print(flush=True)

    # Algebraic simplifiers
    alg_cases = [
        ("ratsimp", "1/(x - 1) - 1/(x + 1) + 2/(x**2 - 1)", lambda c, e: c.ratsimp(e), lambda e: sp.cancel(sp.together(e))),
        ("powsimp", "exp(x)*exp(y)*exp(-x)", lambda c, e: c.powsimp(e), lambda e: sp.powsimp(e)),
        ("radsimp 3-sqrt", "1/(1 + sqrt(2) + sqrt(3))", lambda c, e: c.radsimp(e), lambda e: sp.radsimp(e)),
        ("collect", "(x + y + 1)**3", lambda c, e: c.collect(e, c.symbol("x")), lambda e: sp.collect(sp.expand(e), sx)),
    ]
    for label, src, r_op, s_op in alg_cases:
        se = sp.sympify(src, locals={"x": sx, "y": sy})
        def setup_a(s=src):
            c = rsym.Context()
            return c, c.parse(s)
        t_r, nr, r_res = median_cold_time(setup_a, lambda st, op=r_op: op(st[0], st[1]))
        t_s, s_res = median_sp(lambda e=se, op=s_op: op(e), repeats=3, warmup=1)
        assert sp.simplify(r_res.to_sympy() - s_res) == 0, f"mismatch {label}: {r_res} vs {s_res}"
        print(
            f"[3C-ALG]  {label:21s}: rsym {t_r*1e3:6.3f} ms (n={nr:4d}) | "
            f"SymPy {t_s*1e3:6.2f} ms ({t_s/t_r:6.1f}x)",
            flush=True,
        )

    # logcombine (positive symbols)
    def setup_lc():
        c = rsym.Context()
        xp, yp = c.symbol("xp", positive=True), c.symbol("yp", positive=True)
        return c, 2 * c.log(xp) + 3 * c.log(yp)

    t_r_lc, nr, r_lc = median_cold_time(setup_lc, lambda st: st[0].logcombine(st[1]))
    se_lc = 2 * sp.log(sxp) + 3 * sp.log(syp)
    t_s_lc, s_lc = median_sp(lambda: sp.logcombine(se_lc), repeats=3, warmup=1)
    assert r_lc.to_sympy() == s_lc
    print(
        f"[3C-ALG]  {'logcombine':21s}: rsym {t_r_lc*1e3:6.3f} ms (n={nr:4d}) | "
        f"SymPy {t_s_lc*1e3:6.2f} ms ({t_s_lc/t_r_lc:6.1f}x)",
        flush=True,
    )

    # General simplify
    gen_src = "(sin(x)**6 + cos(x)**6 + 3*sin(x)**2*cos(x)**2) + (x**2 - 1)/(x - 1) - x - 1"
    gen_sp = sp.sympify(gen_src, locals={"x": sx})
    def setup_g():
        c = rsym.Context()
        return c, c.parse(gen_src)
    t_r_g, nr, r_g = median_cold_time(setup_g, lambda st: st[0].simplify(st[1]))
    t_s_g, s_g = median_sp(lambda: sp.simplify(gen_sp), repeats=3, warmup=1)
    assert str(r_g) == "1"
    print(
        f"[3C-SIMP] {'mixed trig+rat -> 1':21s}: rsym {t_r_g*1e3:6.3f} ms (n={nr:4d}) | "
        f"SymPy {t_s_g*1e3:6.2f} ms ({t_s_g/t_r_g:6.1f}x)",
        flush=True,
    )


if __name__ == "__main__":
    main()
