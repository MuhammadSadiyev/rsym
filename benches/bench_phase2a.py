"""Phase 2A Benchmarks: Univariate `DupZZ` GCD and `factor_list` vs SymPy 1.14.

Note: SymEngine 0.16 Python exposes neither `gcd` nor `factor`.
"""

from __future__ import annotations

import gc
import statistics
import sys
import time

import rsym
import sympy as sp


def median_cold_time(setup_fn, op_fn, min_repeats: int = 15, min_window_s: float = 0.25, warmup: int = 3):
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
        res = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), res


def main():
    sx = sp.Symbol("x")
    print(f"Python {sys.version.split()[0]} | SymPy {sp.__version__}  [SymEngine 0.16 has no gcd/factor]", flush=True)
    print("=" * 90, flush=True)

    # --- Univariate GCD (degrees 20, 40, 60) ---
    for deg in (20, 40, 60):
        h = deg // 2
        sp_c = sp.expand(sum((i + 1) * sx**i for i in range(h + 1)))
        sp_a = sp.expand(sum(((-1) ** i * (i + 2)) * sx**i for i in range(h + 1)))
        sp_b = sp.expand(sum((i + 3) * sx**i for i in range(h + 1)))
        sp_f = sp.expand(sp_c * sp_a)
        sp_g = sp.expand(sp_c * sp_b)
        pf_sp = sp.Poly(sp_f, sx, domain="ZZ")
        pg_sp = sp.Poly(sp_g, sx, domain="ZZ")
        f_str, g_str = str(sp_f), str(sp_g)

        def setup_gcd(fs=f_str, gs=g_str):
            c = rsym.Context()
            return c, c.parse(fs), c.parse(gs)

        t_r, n_r, gr = median_cold_time(setup_gcd, lambda st: st[0].gcd(st[1], st[2]))
        t_sp, gsp = median_sp(lambda: pf_sp.gcd(pg_sp), repeats=5, warmup=1)
        assert sp.expand(gr.to_sympy(evaluate=False) - gsp.as_expr()) == 0
        print(f"[2A-GCD] deg={deg:2d} common: rsym {t_r*1e3:7.3f} ms (n={n_r:3d}) | SymPy Poly.gcd {t_sp*1e3:7.2f} ms  ({t_sp/t_r:6.1f}x SP)", flush=True)

    print(flush=True)

    # --- Univariate factor_list ---
    factor_cases = [
        ("cyclotomic x^24-1", sx**24 - 1),
        ("cyclotomic x^36-1", sx**36 - 1),
        ("cyclotomic x^48-1", sx**48 - 1),
        ("cyclotomic x^60-1", sx**60 - 1),
        ("Swinnerton-Dyer S_3 (deg 8)", sp.swinnerton_dyer_poly(3, sx)),
        ("Swinnerton-Dyer S_4 (deg 16)", sp.swinnerton_dyer_poly(4, sx)),
        ("Swinnerton-Dyer S_5 (deg 32)", sp.swinnerton_dyer_poly(5, sx)),
        ("non-cyc deg=48 (4x12)", sp.expand(
            (sx**12 + 3 * sx**7 - 2 * sx**3 + 5 * sx + 1)
            * (2 * sx**12 - sx**9 + 4 * sx**4 - 3 * sx + 7)
            * (sx**12 + sx**11 - 5 * sx**5 + 2 * sx**2 - 3)
            * (3 * sx**12 + 2 * sx**8 - sx**6 + 4 * sx - 5)
        )),
        ("non-cyc deg=60 (5x12)", sp.expand(
            (sx**12 + 3 * sx**7 - 2 * sx**3 + 5 * sx + 1)
            * (2 * sx**12 - sx**9 + 4 * sx**4 - 3 * sx + 7)
            * (sx**12 + sx**11 - 5 * sx**5 + 2 * sx**2 - 3)
            * (3 * sx**12 + 2 * sx**8 - sx**6 + 4 * sx - 5)
            * (sx**12 - 4 * sx**10 + 3 * sx**3 - 2 * sx + 11)
        )),
        ("high-mult deg 32", sp.expand((sx - 1) ** 6 * (sx**2 + 1) ** 5 * (2 * sx + 3) ** 4 * (3 * sx**2 - 2 * sx + 5) ** 4)),
        ("Wilkinson W_20", sp.expand(sp.prod(sx - i for i in range(1, 21)))),
        ("Wilkinson W_25", sp.expand(sp.prod(sx - i for i in range(1, 26)))),
    ]
    for label, sp_expr in factor_cases:
        e_str = str(sp_expr)

        def setup_fac(es=e_str):
            c = rsym.Context()
            return c, c.parse(es)

        t_sqf, _, _ = median_cold_time(setup_fac, lambda st: st[1].sqf_list(), min_repeats=10, min_window_s=0.1, warmup=2)
        t_r, n_r, (rc, rlist) = median_cold_time(setup_fac, lambda st: st[1].factor_list(), min_repeats=10, min_window_s=0.2, warmup=2)
        t_sp, (sc, slist) = median_sp(lambda: sp.factor_list(sp_expr, sx), repeats=3, warmup=1)
        assert rc.to_sympy(evaluate=False) == sc and len(rlist) == len(slist)
        print(f"[2A-FAC] {label:<28} ({len(slist):2d} facs): rsym {t_r*1e3:7.3f} ms (sqf={t_sqf*1e3:.3f}ms, n={n_r:3d}) | SymPy {t_sp*1e3:7.2f} ms  ({t_sp/t_r:6.1f}x SP)", flush=True)


if __name__ == "__main__":
    main()
