"""Week 3 COLD-Context benchmarks: B1 (updated MB/s), B2 (expand_poly), B3 (expand_noncomm), B6 (poly mul/div).

Every timed `rsym` iteration runs inside a BRAND-NEW cold `rsym.Context()`.
Uses adaptive measurement window (>= 20 repeats AND >= 250 ms total) with proper warmup
to eliminate Windows timer jitter and CPU turbo ramp-up inversions.
"""

from __future__ import annotations

import gc
import math
import statistics
import sys
import time

import rsym
import symengine as se
import sympy as sp


def median_cold_time(
    setup_fn,
    op_fn,
    min_repeats: int = 20,
    min_window_s: float = 0.25,
    warmup: int = 5,
):
    gc.collect()
    res = None
    for _ in range(warmup):
        res = op_fn(setup_fn())
    times = []
    elapsed = 0.0
    while len(times) < min_repeats or elapsed < min_window_s:
        state = setup_fn()
        t0 = time.perf_counter()
        res = op_fn(state)
        dt = time.perf_counter() - t0
        times.append(dt)
        elapsed += dt
    return statistics.median(times), len(times), res


def median_cold_sympy(setup_fn, op_fn, repeats: int = 3, warmup: int = 1):
    gc.collect()
    res = None
    for _ in range(warmup):
        sp.core.cache.clear_cache()
        res = op_fn(setup_fn())
    times = []
    for _ in range(repeats):
        sp.core.cache.clear_cache()
        state = setup_fn()
        t0 = time.perf_counter()
        res = op_fn(state)
        times.append(time.perf_counter() - t0)
    return statistics.median(times), res


def median_time(fn, min_repeats: int = 10, min_window_s: float = 0.20, warmup: int = 3):
    gc.collect()
    res = None
    for _ in range(warmup):
        res = fn()
    times = []
    elapsed = 0.0
    while len(times) < min_repeats or elapsed < min_window_s:
        t0 = time.perf_counter()
        res = fn()
        dt = time.perf_counter() - t0
        times.append(dt)
        elapsed += dt
    return statistics.median(times), len(times), res


def main():
    print(f"Python {sys.version.split()[0]} | SymPy {sp.__version__} | SymEngine {se.__version__} (COLD Context, >=20 repeats & >=250ms)", flush=True)
    print("=" * 90, flush=True)

    # --- B1 (updated): parse_large ---
    sx, sy, sz = sp.symbols("x y z")
    expanded = sp.expand((sx + sy + sz + 1) ** 20)
    poly_str = str(expanded)
    t_r, n_r, _ = median_cold_time(lambda: rsym.Context(), lambda c: c.parse(poly_str))
    c_chk = rsym.Context()
    r_chk = c_chk.parse(poly_str)
    parse_nodes = c_chk.node_count()
    parse_pools = c_chk.pool_lens()
    rx, ry, rz = c_chk.symbol("x"), c_chk.symbol("y"), c_chk.symbol("z")
    ref_b1 = (1.1 + 0.7 - 0.3 + 1.0) ** 20
    got_b1 = float(r_chk.xreplace({rx: 1.1, ry: 0.7, rz: -0.3}).to_sympy(evaluate=False))
    assert math.isclose(got_b1, ref_b1, rel_tol=1e-9)
    mbs = (len(poly_str) / (1024 * 1024)) / t_r
    print(f"[B1] parse_large ((x+y+z+1)^20, {len(expanded.args)} terms, {len(poly_str)} bytes)", flush=True)
    print(f"  rsym (cold, n={n_r}): {t_r*1e3:8.2f} ms  ({mbs:5.2f} MB/s, nodes={parse_nodes}, pools={parse_pools})", flush=True)
    print(flush=True)

    # --- B2: expand_poly (full `rsym.Expr` returned!) ---
    for label, vars_list, deg in (
        ("(x+y+z+1)^20", ("x", "y", "z"), 20),
        ("(x+y+z+w+1)^15", ("x", "y", "z", "w"), 15),
    ):
        def setup_b2(vs=vars_list, d=deg):
            c = rsym.Context()
            syms = [c.symbol(v) for v in vs]
            s = c.int(1)
            for v in syms:
                s = s + v
            return c, s**d

        t_r, n_r, _ = median_cold_time(setup_b2, lambda st: st[1].expand())

        se_syms = [se.Symbol(v) for v in vars_list]
        se_base = sum(se_syms, se.Integer(1)) ** deg
        t_se, n_se, _ = median_time(lambda: se.expand(se_base))

        def setup_sp_b2(vs=vars_list, d=deg):
            sp_syms = [sp.Symbol(v) for v in vs]
            return sum(sp_syms, sp.Integer(1)) ** d

        t_sp, sp_ex = median_cold_sympy(setup_sp_b2, lambda e: sp.expand(e), repeats=3, warmup=1)

        # Verify numerical value & inspect Context size BEFORE xreplace
        c_v, e_v = setup_b2()
        ex_v = e_v.expand()
        ex_nodes = c_v.node_count()
        ex_pools = c_v.pool_lens()
        vals = {c_v.symbol(v): 0.7 + 0.2 * i for i, v in enumerate(vars_list)}
        ref_v = (1.0 + sum(0.7 + 0.2 * i for i in range(len(vars_list)))) ** deg
        got_v = float(ex_v.xreplace(vals).to_sympy(evaluate=False))
        assert math.isclose(got_v, ref_v, rel_tol=1e-9)

        print(f"[B2] expand_poly {label} ({len(sp_ex.args)} terms -> full Expr)", flush=True)
        print(f"  rsym (cold, n={n_r}): {t_r*1e3:8.2f} ms  (nodes={ex_nodes}, pools={ex_pools})", flush=True)
        print(f"  symengine (n={n_se}):  {t_se*1e3:8.2f} ms  (cold vs SE: {t_se/t_r:6.2f}x)", flush=True)
        print(f"  sympy:               {t_sp*1e3:8.2f} ms  (cold vs SP: {t_sp/t_r:6.2f}x)", flush=True)
        print(flush=True)

    # --- B3: expand_noncomm ((A+B+C)^8, 6561 terms) ---
    def setup_b3():
        c = rsym.Context()
        A = c.symbol("A", commutative=False)
        B = c.symbol("B", commutative=False)
        C = c.symbol("C", commutative=False)
        return c, (A + B + C) ** 8

    t_r_b3, n_b3, _ = median_cold_time(setup_b3, lambda st: st[1].expand())
    c_b3, e_b3 = setup_b3()
    _ = e_b3.expand()
    def setup_sp_b3():
        sA, sB, sC = sp.symbols("A B C", commutative=False)
        return (sA + sB + sC) ** 8

    t_sp_b3, sp_b3 = median_cold_sympy(setup_sp_b3, lambda e: sp.expand(e), repeats=2, warmup=1)
    assert len(sp_b3.args) == 6561

    print(f"[B3] expand_noncomm (A+B+C)^8 (6561 terms -> full Expr)  [SymEngine treats symbols as commutative]", flush=True)
    print(f"  rsym (cold, n={n_b3}): {t_r_b3*1e3:8.2f} ms  (nodes={c_b3.node_count()}, pools={c_b3.pool_lens()})", flush=True)
    print(f"  sympy:               {t_sp_b3*1e3:8.2f} ms  (cold vs SP: {t_sp_b3/t_r_b3:6.2f}x)", flush=True)
    print(flush=True)

    # --- B6: poly_mul & poly_div (4 vars x,y,z,w over ZZ and QQ) ---
    sx, sy, sz, sw = sp.symbols("x y z w")
    sp_gens = (sx, sy, sz, sw)
    for dom, cf1, cf2 in (
        ("ZZ", sp.Integer(1), sp.Integer(1)),
        ("QQ", sp.Rational(1, 3), sp.Rational(1, 5)),
    ):
        def setup_b6(d=dom):
            c = rsym.Context()
            gens = [c.symbol(v) for v in ("x", "y", "z", "w")]
            x, y, z, w = gens
            c1 = c.int(1) if d == "ZZ" else c.rat(1, 3)
            c2 = c.int(1) if d == "ZZ" else c.rat(1, 5)
            pf = c.poly(c1 * (1 + x + y + z + w), gens, domain=d, order="grevlex") ** 5
            pg = c.poly(c2 * (1 + 2 * x - y + 3 * z - 2 * w), gens, domain=d, order="grevlex") ** 5
            return c, pf, pg

        def setup_b6_div(d=dom):
            c, pf, pg = setup_b6(d)
            return c, pf, pf * pg, pg

        c_i, pf_i, pg_i = setup_b6()
        pfg_i = pf_i * pg_i
        assert pfg_i.try_div_exact(pf_i) == pg_i

        t_r_mul, n_mul, _ = median_cold_time(setup_b6, lambda st: st[1] * st[2])
        t_r_div, n_div, q_res = median_cold_time(setup_b6_div, lambda st: st[2].try_div_exact(st[1]))
        assert q_res is not None

        sp_f = sp.Poly(cf1 * (1 + sx + sy + sz + sw), *sp_gens, domain=dom) ** 5
        sp_g = sp.Poly(cf2 * (1 + 2 * sx - sy + 3 * sz - 2 * sw), *sp_gens, domain=dom) ** 5
        t_sp_mul, _, sp_fg = median_time(lambda: sp_f * sp_g, min_repeats=5, min_window_s=0.15, warmup=1)
        t_sp_div, _, _ = median_time(lambda: sp_fg.exquo(sp_f), min_repeats=5, min_window_s=0.15, warmup=1)

        print(f"[B6-{dom}] 4-var poly mul & exact div (|f|={pf_i.num_terms()}, |g|={pg_i.num_terms()}, |fg|={pfg_i.num_terms()}, {pfg_i.storage_kind()}/{pfg_i.coeff_kind()})", flush=True)
        print(f"  mul rsym (n={n_mul}): {t_r_mul*1e3:8.2f} ms | sympy.Poly: {t_sp_mul*1e3:8.2f} ms (vs SP: {t_sp_mul/t_r_mul:6.1f}x)", flush=True)
        print(f"  div rsym (n={n_div}): {t_r_div*1e3:8.2f} ms | sympy.Poly: {t_sp_div*1e3:8.2f} ms (vs SP: {t_sp_div/t_r_div:6.1f}x)", flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
