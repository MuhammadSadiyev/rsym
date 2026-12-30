"""Phase 4A Honest Benchmarks: `rsym-solvers` vs SymPy 1.14.

Cold `Context`, cleared SymPy `@cacheit`, correctness assertions on every benchmark.
"""

from __future__ import annotations

import decimal
import gc
import statistics
import sys
import time

import rsym
import sympy as sp


def median_cold_time(setup_fn, op_fn, min_repeats: int = 8, min_window_s: float = 0.25, warmup: int = 2):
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


def main():
    print(f"Python {sys.version.split()[0]} | SymPy {sp.__version__}  (COLD Context, @cacheit cleared)", flush=True)
    print("=" * 98, flush=True)

    # 1. linsolve: 5x5 dense, 8x8 dense, 4x4 parametric
    def make_lin(n: int, param: bool = False):
        def setup():
            c = rsym.Context()
            vs = [c.symbol(f"x{i}") for i in range(n)]
            a = c.symbol("a")
            b = c.symbol("b")
            eqs = []
            for i in range(n):
                row = c.int(0)
                for j in range(n):
                    coef = c.int((i * j + i + 2 * j + 1) % 7 + (5 if i == j else 1))
                    if param and i == 0 and j == 0:
                        coef = a
                    row = row + coef * vs[j]
                rhs = b if (param and i == n - 1) else c.int((i + 1) * 3 - 2)
                eqs.append(row - rhs)
            return c, eqs, vs

        svs = [sp.Symbol(f"x{i}") for i in range(n)]
        sa, sb = sp.symbols("a b")
        seqs = []
        for i in range(n):
            row = sp.Integer(0)
            for j in range(n):
                coef = sp.Integer((i * j + i + 2 * j + 1) % 7 + (5 if i == j else 1))
                if param and i == 0 and j == 0:
                    coef = sa
                row = row + coef * svs[j]
            rhs = sb if (param and i == n - 1) else sp.Integer((i + 1) * 3 - 2)
            seqs.append(row - rhs)
        return setup, seqs, svs

    for label, n, param in [
        ("linsolve 5x5 dense", 5, False),
        ("linsolve 8x8 dense", 8, False),
        ("linsolve 4x4 param", 4, True),
    ]:
        setup, seqs, svs = make_lin(n, param)
        t_r, nr, r_res = median_cold_time(setup, lambda st: st[0].linsolve(st[1], *st[2]))
        t_s, s_res = median_sp(lambda e=seqs, v=svs: sp.linsolve(e, v), repeats=3, warmup=1)
        assert len(r_res) == 1 and len(s_res) == 1
        print(
            f"[4A-LIN]  {label:22s}: rsym {t_r*1e3:7.3f} ms (n={nr:4d}) | "
            f"SymPy {t_s*1e3:7.2f} ms ({t_s/t_r:7.1f}x)",
            flush=True,
        )

    print(flush=True)

    # 2. roots
    sx = sp.Symbol("x")
    root_cases = [
        ("cubic x^3-3x+1", "x**3 - 3*x + 1", 3),
        ("quartic x^4-x-1", "x**4 - x - 1", 4),
        ("factored deg 12", "(x**3 - 2)*(x**4 - 10*x**2 + 1)*(x**2 + 1)*(x**3 - 3*x + 1)", 12),
    ]
    for label, src, expected in root_cases:
        se = sp.sympify(src, locals={"x": sx})
        def setup_rt(s=src):
            c = rsym.Context()
            return c, c.parse(s), c.symbol("x")
        t_r, nr, r_res = median_cold_time(setup_rt, lambda st: st[0].roots(st[1], st[2]))
        t_s, s_res = median_sp(lambda e=se: sp.roots(e, sx), repeats=2, warmup=1)
        assert sum(r_res.values()) == expected
        print(
            f"[4A-RT]   {label:22s}: rsym {t_r*1e3:7.3f} ms (n={nr:4d}) | "
            f"SymPy {t_s*1e3:7.2f} ms ({t_s/t_r:7.1f}x)",
            flush=True,
        )

    # 3. real_roots / CRootOf
    def setup_rr5():
        c = rsym.Context()
        x = c.symbol("x")
        return c, x**5 - x - 1, x
    t_r, nr, r_rr5 = median_cold_time(
        setup_rr5, lambda st: st[0].real_roots(st[1], st[2])[0].evalf(30)
    )
    t_s, s_rr5 = median_sp(lambda: sp.real_roots(sx**5 - sx - 1)[0].evalf(30), repeats=3, warmup=1)
    assert abs(r_rr5 - decimal.Decimal(str(s_rr5))) < decimal.Decimal("1e-28")
    print(
        f"[4A-RR]   {'x^5-x-1 + evalf(30)':22s}: rsym {t_r*1e3:7.3f} ms (n={nr:4d}) | "
        f"SymPy {t_s*1e3:7.2f} ms ({t_s/t_r:7.1f}x)",
        flush=True,
    )

    p10_src = "x**10 - 5*x**8 + 7*x**6 - 4*x**4 + 2*x**2 - 1"
    p15_src = "x**15 - 3*x**11 + 2*x**7 - x**3 - 1"
    for label, src in [("deg 10 real_roots", p10_src), ("deg 15 real_roots", p15_src)]:
        se = sp.sympify(src, locals={"x": sx})
        def setup_rrd(s=src):
            c = rsym.Context()
            return c, c.parse(s), c.symbol("x")
        t_r, nr, r_res = median_cold_time(setup_rrd, lambda st: st[0].real_roots(st[1], st[2]))
        t_s, s_res = median_sp(lambda e=se: sp.real_roots(e, sx), repeats=3, warmup=1)
        assert len(r_res) == len(s_res)
        print(
            f"[4A-RR]   {label:22s}: rsym {t_r*1e3:7.3f} ms (n={nr:4d}) | "
            f"SymPy {t_s*1e3:7.2f} ms ({t_s/t_r:7.1f}x)",
            flush=True,
        )

    print(flush=True)

    # 4. solve
    solve_cases = [
        ("rational hole", "(x**2 - 1)/(x - 1)", 1),
        ("radical sqrt(x+2)-x", "sqrt(x + 2) - x", 1),
        ("exp quadratic", "exp(2*x) - 3*exp(x) + 2", 2),
        ("sin^2 - 1/2", "sin(x)**2 - 1/2", 4),
    ]
    for label, src, expected in solve_cases:
        se = sp.sympify(src, locals={"x": sx})
        def setup_sv(s=src):
            c = rsym.Context()
            return c, c.parse(s), c.symbol("x")
        t_r, nr, r_res = median_cold_time(setup_sv, lambda st: st[0].solve(st[1], st[2]))
        t_s, s_res = median_sp(lambda e=se: sp.solve(e, sx), repeats=3, warmup=1)
        assert len(r_res) == expected
        print(
            f"[4A-SLV]  {label:22s}: rsym {t_r*1e3:7.3f} ms (n={nr:4d}) | "
            f"SymPy {t_s*1e3:7.2f} ms ({t_s/t_r:7.1f}x)",
            flush=True,
        )

    print(flush=True)

    # 5. nonlinsolve
    sy, sz = sp.symbols("y z")
    nl_cases = [
        ("circle-parabola", ["x**2 + y**2 - 5", "y - x**2 + 1"], ("x", "y"), 4),
        ("Cyclic-3", ["x + y + z", "x*y + y*z + z*x", "x*y*z - 1"], ("x", "y", "z"), 6),
        (
            "Katsura-3",
            ["x + 2*y + 2*z - 1", "x**2 + 2*y**2 + 2*z**2 - x", "2*x*y + 2*y*z - y"],
            ("x", "y", "z"),
            4,
        ),
    ]
    for label, eq_srcs, vnames, expected in nl_cases:
        svs = tuple(sp.Symbol(v) for v in vnames)
        seqs = [sp.sympify(e, locals={v: sp.Symbol(v) for v in vnames}) for e in eq_srcs]
        def setup_nl(es=eq_srcs, vs=vnames):
            c = rsym.Context()
            sy_vs = [c.symbol(v) for v in vs]
            parsed = [c.parse(e) for e in es]
            return c, parsed, sy_vs
        t_r, nr, r_res = median_cold_time(setup_nl, lambda st: st[0].nonlinsolve(st[1], *st[2]))
        t_s, s_res = median_sp(lambda e=seqs, v=svs: sp.nonlinsolve(e, v), repeats=2, warmup=1)
        assert len(r_res) == expected and len(s_res) == expected
        print(
            f"[4A-NL]   {label:22s}: rsym {t_r*1e3:7.3f} ms (n={nr:4d}) | "
            f"SymPy {t_s*1e3:7.2f} ms ({t_s/t_r:7.1f}x)",
            flush=True,
        )


if __name__ == "__main__":
    main()
