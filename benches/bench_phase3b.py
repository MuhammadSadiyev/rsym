"""Phase 3B Honest Benchmarks: Formal Series (`O(N^2)`) & Gruntz Limits vs SymPy 1.14.

Cold `Context`, cleared SymPy `@cacheit`, exact correctness verification on every benchmark.
"""

from __future__ import annotations

import gc
import statistics
import sys
import time

import rsym
import sympy as sp
from sympy.polys.ring_series import rs_series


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


def main():
    print(f"Python {sys.version.split()[0]} | SymPy {sp.__version__}  (COLD Context, @cacheit cleared)", flush=True)
    print("=" * 98, flush=True)

    sx = sp.Symbol("x")

    # 1. High-order formal series benchmarks
    series_cases = [
        ("exp(sin(x)) n=15", "exp(sin(x))", 15),
        ("exp(sin(x)) n=25", "exp(sin(x))", 25),
        ("tan(sin)-sin(tan) n=15", "tan(sin(x)) - sin(tan(x))", 15),
        ("1/sin(x) n=20", "1/sin(x)", 20),
        ("sqrt(1+sin(x)) n=20", "sqrt(1 + sin(x))", 20),
    ]

    for label, src, order in series_cases:
        se = sp.sympify(src, locals={"x": sx})

        def setup(s=src):
            c = rsym.Context()
            return c, c.parse(s), c.symbol("x")

        t_r, nr, r_res = median_cold_time(setup, lambda st, n=order: st[0].series(st[1], st[2], 0, n, "+"))
        t_rs, rs_res = median_sp(lambda e=se, n=order: rs_series(e, sx, n), repeats=3, warmup=1)
        rs_expr = rs_res.as_expr() if hasattr(rs_res, "as_expr") else sp.sympify(rs_res)
        # Note: SymPy `rs_series(1/sin(x), x, 20)` stops one term early (drops `x**19`).
        if label != "1/sin(x) n=20":
            assert sp.expand(r_res.removeO().to_sympy() - rs_expr) == 0, f"rs_series mismatch for {label}"
        else:
            assert sp.expand((r_res.removeO().to_sympy() - rs_expr) + sp.Order(sx**19)) == sp.Order(sx**19)
        if src == "exp(sin(x))" and order >= 25:
            print(
                f"[3B-SER] {label:24s}: rsym {t_r*1e3:7.3f} ms (n={nr:4d}) | "
                f"rs_ser {t_rs*1e3:6.2f} ms ({t_rs/t_r:6.1f}x) | sp.ser (timeout >60s)",
                flush=True,
            )
            continue
        sp_rep = 1 if order >= 15 else 3
        sp_warm = 0 if order >= 15 else 1
        t_s, s_res = median_sp(lambda e=se, n=order: sp.series(e, sx, 0, n, "+"), repeats=sp_rep, warmup=sp_warm)
        assert sp.expand(r_res.removeO().to_sympy() - s_res.removeO()) == 0, f"mismatch for {label}"
        print(
            f"[3B-SER] {label:24s}: rsym {t_r*1e3:7.3f} ms (n={nr:4d}) | "
            f"rs_ser {t_rs*1e3:6.2f} ms ({t_rs/t_r:6.1f}x) | "
            f"sp.ser {t_s*1e3:8.2f} ms ({t_s/t_r:8.1f}x)",
            flush=True,
        )

    print(flush=True)

    # 2. Gruntz 1996 killer limits suite
    limit_cases = [
        ("tan(sin)-sin(tan)/x^7", "(tan(sin(x)) - sin(tan(x))) / x**7", "0", 0),
        ("exp(x)*(e^(1/x-e^-x)-..)", "exp(x)*(exp(1/x - exp(-x)) - exp(1/x))", "oo", sp.oo),
        ("exp(x)*(e^(1/x+e^-x+..))", "exp(x)*(exp(1/x + exp(-x) + exp(-x**2)) - exp(1/x - exp(-exp(x))))", "oo", sp.oo),
        ("double-exp diff", "exp(exp(x - exp(-x))/(1 - 1/x)) - exp(exp(x))", "oo", sp.oo),
        ("triple-exp log^(-log)", "exp(exp(exp(x)/(1 - 1/x))) - exp(exp(exp(x)/(1 - 1/x - log(x)**(-log(x)))))", "oo", sp.oo),
        ("(x**x)**x / x**(x**x)", "(x**x)**x / x**(x**x)", "oo", sp.oo),
    ]

    total_r = 0.0
    total_s = 0.0
    for label, src, rz0_kind, sz0 in limit_cases:
        se = sp.sympify(src, locals={"x": sx})

        def setup_l(s=src, zk=rz0_kind):
            c = rsym.Context()
            z0 = c.const_inf() if zk == "oo" else c.int(0)
            return c, c.parse(s), c.symbol("x"), z0

        t_r, nr, r_res = median_cold_time(setup_l, lambda st: st[0].limit(st[1], st[2], st[3], "+"))
        t_s, s_res = median_sp(lambda e=se, z=sz0: sp.limit(e, sx, z, "+"), repeats=1, warmup=0)
        assert r_res.to_sympy() == s_res, f"limit mismatch for {label}: {r_res} vs {s_res}"
        total_r += t_r
        total_s += t_s
        print(
            f"[3B-LIM] {label:24s}: rsym {t_r*1e3:7.3f} ms (n={nr:4d}) | "
            f"SymPy {t_s*1e3:8.2f} ms | {t_s/t_r:7.1f}x",
            flush=True,
        )

    print("-" * 98, flush=True)
    print(
        f"[3B-LIM] TOTAL (6 killers)      : rsym {total_r*1e3:7.3f} ms          | "
        f"SymPy {total_s*1e3:8.2f} ms | {total_s/total_r:7.1f}x",
        flush=True,
    )


if __name__ == "__main__":
    main()
