"""Phase 2C Benchmarks: Reduced Gröbner Bases (PoSSo classic systems) vs SymPy 1.14.

Cold `Context`, cleared SymPy `@cacheit`, exact element-by-element equality assertions.
"""

from __future__ import annotations

import gc
import statistics
import sys
import time

import rsym
import sympy as sp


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


def katsura(n: int):
    xs = sp.symbols(f"x0:{n+1}")
    eqs = [xs[0] + 2 * sum(xs[1:]) - 1]
    for i in range(n):
        s = sum(xs[abs(j)] * xs[abs(i - j)] for j in range(-n, n + 1) if abs(i - j) <= n)
        eqs.append(sp.expand(s - xs[i]))
    return eqs, xs


def cyclic(n: int):
    xs = sp.symbols(f"x0:{n}")
    eqs = [
        sp.expand(sum(sp.Mul(*[xs[(i + j) % n] for j in range(k)]) for i in range(n)))
        for k in range(1, n)
    ]
    eqs.append(sp.Mul(*xs) - 1)
    return eqs, xs


def trinks1():
    b, s, t, z, p, w = sp.symbols("b s t z p w")
    eqs = [
        45 * p + 35 * s - 165 * b - 36,
        35 * p + 40 * z + 25 * t - 27 * s,
        15 * w + 25 * p * s + 30 * z - 18 * t - 165 * b**2,
        -9 * w + 15 * p * t + 20 * z * s,
        w * p + 2 * z * t - 11 * b**3,
        99 * w - 11 * s * b + 3 * b**2,
    ]
    return eqs, (w, p, z, t, s, b)


def noon3():
    x, y, z = sp.symbols("x y z")
    eqs = [
        x * y**2 + x * z**2 - sp.Rational(11, 10) * x + 1,
        y * x**2 + y * z**2 - sp.Rational(11, 10) * y + 1,
        z * x**2 + z * y**2 - sp.Rational(11, 10) * z + 1,
    ]
    return eqs, (x, y, z)


def main():
    print(f"Python {sys.version.split()[0]} | SymPy {sp.__version__}  (COLD Context)", flush=True)
    print("=" * 94, flush=True)

    systems = [
        ("Katsura-4 (grevlex)", katsura(4), "grevlex", 3),
        ("Katsura-5 (grevlex)", katsura(5), "grevlex", 3),
        ("Cyclic-4 (grevlex)", cyclic(4), "grevlex", 3),
        ("Cyclic-4 (lex)", cyclic(4), "lex", 3),
        ("Cyclic-5 (grevlex)", cyclic(5), "grevlex", 3),
        ("Trinks-1 (grevlex)", trinks1(), "grevlex", 3),
        ("Trinks-1 (lex)", trinks1(), "lex", 3),
        ("Noon-3 (grevlex)", noon3(), "grevlex", 3),
    ]

    for label, (eqs, vs), order, sp_rep in systems:
        eq_strs = [str(e) for e in eqs]
        v_strs = [str(v) for v in vs]

        def setup(es=eq_strs, vnames=v_strs):
            c = rsym.Context()
            rvs = [c.symbol(vn) for vn in vnames]
            reqs = [c.parse(s) for s in es]
            return c, reqs, rvs

        t_r, n_r, r_gb = median_cold_time(
            setup,
            lambda st, o=order: st[0].groebner(st[1], st[2], order=o),
        )
        t_sp, sp_gb = median_sp(
            lambda es=eqs, v=vs, o=order: sp.groebner(es, *v, order=o, domain="QQ"),
            repeats=sp_rep,
            warmup=1,
        )
        assert len(r_gb) == len(sp_gb.polys), f"{label}: len {len(r_gb)} != {len(sp_gb.polys)}"
        for re, sp_p in zip(r_gb, sp_gb.polys):
            assert sp.Poly(re.to_sympy(evaluate=True), *vs, domain="QQ") == sp.Poly(
                sp_p.as_expr(), *vs, domain="QQ"
            )

        print(
            f"[2C-GB] {label:<22}: rsym {t_r*1e3:8.3f} ms (n={n_r:3d}) | "
            f"SymPy {t_sp*1e3:8.2f} ms  ({t_sp/t_r:6.1f}x SP) | len={len(r_gb):2d}",
            flush=True,
        )


if __name__ == "__main__":
    main()
