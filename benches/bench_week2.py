"""Week 2 benchmarks (COLD Context audit): B1 (parse_large), B4 (diff_dag n=15,50,200), B5 (subs_large).

Every timed `rsym` iteration runs in a BRAND-NEW cold `rsym.Context()` (no hash-consing
cache-hit bleed across repeats). Warm cache-hit times are noted separately where helpful.
"""

from __future__ import annotations

import math
import statistics
import subprocess
import sys
import time

import rsym
import symengine as se
import sympy as sp


def median_cold_time(setup_fn, op_fn, repeats: int = 5, warmup: int = 1):
    res = None
    for _ in range(warmup):
        state = setup_fn()
        res = op_fn(state)
    times = []
    for _ in range(repeats):
        state = setup_fn()
        t0 = time.perf_counter()
        res = op_fn(state)
        times.append(time.perf_counter() - t0)
    return statistics.median(times), res


def median_time(fn, repeats: int = 5, warmup: int = 1):
    res = None
    for _ in range(warmup):
        res = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), res


def dual_diff_dag(n: int, x0: float) -> tuple[float, float]:
    """Exact ground truth for f_0=x, f_k=sin(f_{k-1}) + f_{k-1}^2 via forward dual numbers."""
    v, dv = x0, 1.0
    for _ in range(n):
        sv = math.sin(v)
        cv = math.cos(v)
        nv = sv + v * v
        ndv = (cv + 2.0 * v) * dv
        v, dv = nv, ndv
    return v, dv


def run_diff_subprocess(engine: str, n: int, x0: float, timeout_s: float = 10.0) -> tuple[float, float] | None:
    if engine == "sympy":
        code = (
            "import time, sympy as sp\n"
            "x = sp.Symbol('x')\n"
            "f = x\n"
            f"for _ in range({n}):\n"
            "    f = sp.sin(f) + f**2\n"
            "t0 = time.perf_counter()\n"
            "d = sp.diff(f, x)\n"
            "dt = time.perf_counter() - t0\n"
            f"val = float(d.subs(x, {x0}).evalf())\n"
            "print(f'{dt:.9f} {val:.17g}')\n"
        )
    elif engine == "symengine":
        code = (
            "import time, symengine as se\n"
            "x = se.Symbol('x')\n"
            "f = x\n"
            f"for _ in range({n}):\n"
            "    f = se.sin(f) + f**2\n"
            "t0 = time.perf_counter()\n"
            "d = se.diff(f, x)\n"
            "dt = time.perf_counter() - t0\n"
            f"val = float(d.subs({{x: {x0}}}).evalf())\n"
            "print(f'{dt:.9f} {val:.17g}')\n"
        )
    else:
        raise ValueError(engine)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=True,
        )
        dt_s, val_s = proc.stdout.strip().splitlines()[-1].split()
        return float(dt_s), float(val_s)
    except subprocess.TimeoutExpired:
        return None


def main():
    print(f"Python {sys.version.split()[0]} | SymPy {sp.__version__} | SymEngine {se.__version__} (COLD Context audit)", flush=True)
    print("=" * 82, flush=True)

    # --- B1: parse_large (always cold Context) ---
    sx, sy, sz = sp.symbols("x y z")
    expanded = sp.expand((sx + sy + sz + 1) ** 20)
    poly_str = str(expanded)
    ref_b1 = (1.1 + 0.7 - 0.3 + 1.0) ** 20

    t_r, _ = median_cold_time(lambda: rsym.Context(), lambda c: c.parse(poly_str), repeats=5, warmup=1)
    t_se, _ = median_time(lambda: se.sympify(poly_str), repeats=3, warmup=1)
    t_sp, _ = median_time(lambda: sp.parse_expr(poly_str), repeats=2, warmup=1)

    c_chk = rsym.Context()
    r_chk = c_chk.parse(poly_str)
    rx, ry, rz = c_chk.symbol("x"), c_chk.symbol("y"), c_chk.symbol("z")
    got_b1 = float(r_chk.xreplace({rx: 1.1, ry: 0.7, rz: -0.3}).to_sympy(evaluate=False))
    assert math.isclose(got_b1, ref_b1, rel_tol=1e-9), f"B1 mismatch: {got_b1} != {ref_b1}"

    mbs = (len(poly_str) / (1024 * 1024)) / t_r
    print(f"[B1] parse_large ((x+y+z+1)^20, {len(expanded.args)} terms, {len(poly_str)} bytes)", flush=True)
    print(f"  rsym (cold): {t_r*1e3:8.2f} ms  ({mbs:5.2f} MB/s, nodes={c_chk.node_count()}, pools={c_chk.pool_lens()})", flush=True)
    print(f"  symengine:   {t_se*1e3:8.2f} ms  (vs SE: {t_se/t_r:6.2f}x)  [native C++ parser, 0 sympy fallback calls]", flush=True)
    print(f"  sympy:       {t_sp*1e3:8.2f} ms  (vs SP: {t_sp/t_r:6.2f}x)", flush=True)
    print(flush=True)

    # --- B4: diff_dag (COLD Context on every repeat!) ---
    x0 = -0.3
    for n in (15, 50, 200):
        _, ref_d = dual_diff_dag(n, x0)

        def setup_r(depth=n):
            ctx = rsym.Context()
            x = ctx.symbol("x")
            f = x
            for _ in range(depth):
                f = ctx.sin(f) + f**2
            return ctx, x, f

        t_r_cold, rd = median_cold_time(setup_r, lambda st: st[2].diff(st[1]), repeats=7, warmup=2)
        ctx_w, rx_w, rf_w = setup_r()
        t_r_warm, _ = median_time(lambda: rf_w.diff(rx_w), repeats=7, warmup=2)
        got_r = float(rf_w.diff(rx_w).xreplace({rx_w: x0}).to_sympy(evaluate=False))
        assert math.isclose(got_r, ref_d, rel_tol=1e-9, abs_tol=1e-12), f"B4(n={n}) rsym: {got_r} != {ref_d}"

        res_se = run_diff_subprocess("symengine", n, x0, timeout_s=10.0)
        if res_se is not None:
            t_se, val_se = res_se
            assert math.isclose(val_se, ref_d, rel_tol=1e-9, abs_tol=1e-12)
            se_str = f"{t_se*1e3:8.3f} ms  (cold vs SE: {t_se/t_r_cold:6.2f}x)"
        else:
            se_str = "TIMEOUT (>10s)"

        res_sp = run_diff_subprocess("sympy", n, x0, timeout_s=10.0)
        if res_sp is not None:
            t_sp, val_sp = res_sp
            assert math.isclose(val_sp, ref_d, rel_tol=1e-9, abs_tol=1e-12)
            sp_str = f"{t_sp*1e3:8.3f} ms  (cold vs SP: {t_sp/t_r_cold:8.1f}x)"
        else:
            sp_str = "TIMEOUT (>10s)"

        print(f"[B4] diff_dag (n={n}, dual ref={ref_d:.8e})", flush=True)
        print(f"  rsym (cold): {t_r_cold*1e3:8.3f} ms  (warm={t_r_warm*1e3:.3f} ms, nodes={ctx_w.node_count()}, pools={ctx_w.pool_lens()})", flush=True)
        print(f"  symengine:   {se_str}", flush=True)
        print(f"  sympy:       {sp_str}", flush=True)
        print(flush=True)

    # --- B5: subs_large (COLD Context on every repeat!) ---
    sx, sy, sz, sw, st_sym = sp.symbols("x y z w t")
    sp_large = sp.expand((sx + sy + sz + sw + 1) ** 15)
    large_str = str(sp_large)

    def setup_b5():
        c = rsym.Context()
        e = c.parse(large_str)
        x, y, z, w, t = (c.symbol(n) for n in ("x", "y", "z", "w", "t"))
        return c, e, x, y, z, w, t

    se_large = se.sympify(large_str)
    sex, sey, sez, sew, set_ = se.symbols("x y z w t")

    t_r_num, r_num = median_cold_time(
        setup_b5,
        lambda st: st[1].subs({st[2]: 2, st[3]: 3, st[4]: 5, st[5]: 7}, simultaneous=True),
        repeats=5,
        warmup=1,
    )
    t_se_num, se_num = median_time(lambda: se_large.subs({sex: 2, sey: 3, sez: 5, sew: 7}), repeats=5, warmup=1)
    t_sp_num, sp_num = median_time(lambda: sp_large.subs({sx: 2, sy: 3, sz: 5, sw: 7}, simultaneous=True), repeats=2, warmup=1)
    expected_num = (2 + 3 + 5 + 7 + 1) ** 15
    assert int(r_num.to_sympy(evaluate=False)) == expected_num

    print(f"[B5a] subs_large numeric ((x+y+z+w+1)^15, {len(sp_large.args)} terms)", flush=True)
    print(f"  rsym (cold): {t_r_num*1e3:8.2f} ms  (exact={expected_num})", flush=True)
    print(f"  symengine:   {t_se_num*1e3:8.2f} ms  (cold vs SE: {t_se_num/t_r_num:6.2f}x)", flush=True)
    print(f"  sympy:       {t_sp_num*1e3:8.2f} ms  (cold vs SP: {t_sp_num/t_r_num:6.2f}x)", flush=True)
    print(flush=True)

    t_r_sym, _ = median_cold_time(
        setup_b5,
        lambda st: st[1].subs({st[2]: 2 * st[6] + 1, st[3]: st[6] - 3, st[4]: 3 * st[6], st[5]: st[6] + 2}, simultaneous=True),
        repeats=5,
        warmup=1,
    )
    t_se_sym, _ = median_time(
        lambda: se_large.subs({sex: 2 * set_ + 1, sey: set_ - 3, sez: 3 * set_, sew: set_ + 2}),
        repeats=5,
        warmup=1,
    )
    t_sp_sym, _ = median_time(
        lambda: sp_large.subs({sx: 2 * st_sym + 1, sy: st_sym - 3, sz: 3 * st_sym, sw: st_sym + 2}, simultaneous=True),
        repeats=2,
        warmup=1,
    )

    print(f"[B5b] subs_large symbolic ((x+y+z+w+1)^15 -> linear in t)", flush=True)
    print(f"  rsym (cold): {t_r_sym*1e3:8.2f} ms", flush=True)
    print(f"  symengine:   {t_se_sym*1e3:8.2f} ms  (cold vs SE: {t_se_sym/t_r_sym:6.2f}x)", flush=True)
    print(f"  sympy:       {t_sp_sym*1e3:8.2f} ms  (cold vs SP: {t_sp_sym/t_r_sym:6.2f}x)", flush=True)


if __name__ == "__main__":
    main()
