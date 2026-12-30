"""Phase 2B Benchmarks: Multivariate GCD, Wang `factor_list`, `cancel`, `apart` vs SymPy 1.14."""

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


def main():
    sx, sy, sz, sw = sp.symbols("x y z w")
    print(f"Python {sys.version.split()[0]} | SymPy {sp.__version__}  (COLD Context)", flush=True)
    print("=" * 90, flush=True)

    # --- Multivariate GCD (3-var & 4-var) ---
    for label, gens, c_sp, a_sp, b_sp in [
        ("3-var deg 6 common", (sx, sy, sz), (sx * sy + sz + 1) ** 2, (sx + sy + sz + 2) ** 2, (2 * sx - sy + sz + 1) ** 2),
        ("4-var deg 4 common", (sx, sy, sz, sw), (sx + sy + sz + sw + 1) ** 2, (sx + 2 * sy - sz + 1), (2 * sx - sy + sw + 3)),
    ]:
        f_sp = sp.expand(c_sp * a_sp)
        g_sp = sp.expand(c_sp * b_sp)
        fs, gs = str(f_sp), str(g_sp)

        def setup_g(f=fs, g=gs):
            c = rsym.Context()
            return c, c.parse(f), c.parse(g)

        t_r, n_r, gr = median_cold_time(setup_g, lambda st: st[0].gcd(st[1], st[2]))
        t_sp, gsp = median_sp(lambda: sp.gcd(f_sp, g_sp), repeats=3, warmup=1)
        assert sp.expand(gr.to_sympy(evaluate=True) - gsp) == 0
        print(f"[2B-GCD] {label:<24}: rsym {t_r*1e3:7.3f} ms (n={n_r:3d}) | SymPy {t_sp*1e3:7.2f} ms  ({t_sp/t_r:6.1f}x SP)", flush=True)

    print(flush=True)

    # --- Multivariate factor_list (monic + Wang non-monic LC killers) ---
    for label, gens, sp_e in [
        ("Wang1 (xy+1)(xz+y)(yz+x)", (sx, sy, sz), sp.expand((sx * sy + 1) * (sx * sz + sy) * (sy * sz + sx))),
        ("Wang2 (x^2y+z)(y^2z+x)(z^2x+y)", (sx, sy, sz), sp.expand((sx**2 * sy + sz) * (sy**2 * sz + sx) * (sz**2 * sx + sy))),
        ("(x+y+z)^3-(x^3+y^3+z^3)", (sx, sy, sz), sp.expand((sx + sy + sz) ** 3 - (sx**3 + sy**3 + sz**3))),
        ("4-var (x+y+z+w)(x-y+z-w)^2", (sx, sy, sz, sw), sp.expand((sx + sy + sz + sw) * (sx - sy + sz - sw) ** 2)),
    ]:
        es = str(sp_e)

        def setup_f(e=es):
            c = rsym.Context()
            return c, c.parse(e)

        t_r, n_r, (rc, rl) = median_cold_time(setup_f, lambda st: st[1].factor_list())
        t_sp, (sc, sl) = median_sp(lambda: sp.factor_list(sp_e, *gens), repeats=3, warmup=1)
        assert rc.to_sympy(evaluate=True) == sc and len(rl) == len(sl)
        print(f"[2B-FAC] {label:<30}: rsym {t_r*1e3:7.3f} ms (n={n_r:3d}) | SymPy {t_sp*1e3:7.2f} ms  ({t_sp/t_r:6.1f}x SP)", flush=True)

    print(flush=True)

    # --- cancel & apart ---
    num_c = sp.expand((sx + sy + sz + 1) ** 2 * (sx**2 - sy**2))
    den_c = sp.expand((sx + sy + sz + 1) ** 2 * (sx**3 - sy**3))
    c_str = f"({num_c})/({den_c})"
    t_rc, n_rc, res_rc = median_cold_time(lambda: (c := rsym.Context(), c.parse(c_str)), lambda st: st[1].cancel())
    t_spc, res_spc = median_sp(lambda: sp.cancel(num_c / den_c), repeats=3, warmup=1)
    assert sp.cancel(res_rc.to_sympy(evaluate=True) - res_spc) == 0
    print(f"[2B-CANCEL] 3-var deg 5/6        : rsym {t_rc*1e3:7.3f} ms (n={n_rc:3d}) | SymPy {t_spc*1e3:7.2f} ms  ({t_spc/t_rc:6.1f}x SP)", flush=True)

    ap_expr = (sx**4 + 1) / (sx * (sx - 1) ** 2 * (sx**2 + 1) * (sx + 2))
    ap_str = str(ap_expr)
    t_ra, n_ra, res_ra = median_cold_time(lambda: (c := rsym.Context(), c.parse(ap_str), c.symbol("x")), lambda st: st[1].apart(st[2]))
    t_spa, res_spa = median_sp(lambda: sp.apart(ap_expr, sx), repeats=3, warmup=1)
    assert sp.cancel(res_ra.to_sympy(evaluate=True) - res_spa) == 0
    print(f"[2B-APART]  deg 4/6 partial frac : rsym {t_ra*1e3:7.3f} ms (n={n_ra:3d}) | SymPy {t_spa*1e3:7.2f} ms  ({t_spa/t_ra:6.1f}x SP)", flush=True)


if __name__ == "__main__":
    main()
