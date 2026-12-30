"""Unified Phase 1 Benchmark Suite (B1–B8): rsym vs SymEngine 0.16 vs SymPy 1.14.

All `rsym` symbolic benchmarks run in BRAND-NEW cold `rsym.Context()` instances with
adaptive measurement windows (>= 20 repeats AND >= 250 ms) and explicit warmup.
SymPy `@cacheit` is cleared before every repeat.
"""

from __future__ import annotations

import ctypes
import gc
import math
import statistics
import subprocess
import sys
import time
from ctypes import wintypes

import numpy as np
import rsym
import symengine as se
import sympy as sp


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_rss_mb() -> float:
    psapi = ctypes.WinDLL("psapi")
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    ok = psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    assert ok
    return pmc.WorkingSetSize / (1024 * 1024)


def median_cold_time(setup_fn, op_fn, min_repeats: int = 20, min_window_s: float = 0.25, warmup: int = 5):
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


def median_time(fn, min_repeats: int = 10, min_window_s: float = 0.20, warmup: int = 2):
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


def median_cold_sympy(setup_fn, op_fn, repeats: int = 3, warmup: int = 1):
    gc.collect()
    res = None
    for _ in range(warmup):
        sp.core.cache.clear_cache()
        res = op_fn(setup_fn())
    times = []
    for _ in range(repeats):
        sp.core.cache.clear_cache()
        st = setup_fn()
        t0 = time.perf_counter()
        res = op_fn(st)
        times.append(time.perf_counter() - t0)
    return statistics.median(times), res


def dual_diff_dag(n: int, x0: float) -> tuple[float, float]:
    v, dv = x0, 1.0
    for _ in range(n):
        sv, cv = math.sin(v), math.cos(v)
        v, dv = sv + v * v, (cv + 2.0 * v) * dv
    return v, dv


def run_diff_subprocess(engine: str, n: int, x0: float, timeout_s: float = 10.0):
    if engine == "sympy":
        code = (
            "import time, sympy as sp\n"
            "x = sp.Symbol('x')\n"
            "f = x\n"
            f"for _ in range({n}): f = sp.sin(f) + f**2\n"
            "t0 = time.perf_counter(); d = sp.diff(f, x); dt = time.perf_counter() - t0\n"
            f"print(f'{{dt:.9f}} {{float(d.subs(x, {x0}).evalf()):.17g}}')\n"
        )
    else:
        reps = 10 if n <= 50 else 5
        code = (
            "import statistics, time, symengine as se\n"
            "x = se.Symbol('x')\n"
            "f = x\n"
            f"for _ in range({n}): f = se.sin(f) + f**2\n"
            "for _ in range(3): _ = se.diff(f, x)\n"
            "ts = []\n"
            f"for _ in range({reps}):\n"
            "    t0 = time.perf_counter(); d = se.diff(f, x); ts.append(time.perf_counter() - t0)\n"
            f"print(f'{{statistics.median(ts):.9f}} {{float(d.subs({{x: {x0}}}).evalf()):.17g}}')\n"
        )
    try:
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout_s, check=True)
        dt_s, val_s = proc.stdout.strip().splitlines()[-1].split()
        return float(dt_s), float(val_s)
    except subprocess.TimeoutExpired:
        return None


def measure_subprocess_rss(code: str) -> float:
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return float(proc.stdout.strip().splitlines()[-1])


def main():
    print(f"Python {sys.version.split()[0]} | SymPy {sp.__version__} | SymEngine {se.__version__} | NumPy {np.__version__}", flush=True)
    print(f"Build target: {rsym.build_target()} | sizeof(ExprNode)={rsym.expr_node_size()} B | sizeof(ExprMeta)={rsym.expr_meta_size()} B", flush=True)
    print("=" * 94, flush=True)

    summary = []

    # --- B1: parse_large ---
    sx, sy, sz, sw = sp.symbols("x y z w")
    sp_p20 = sp.expand((sx + sy + sz + 1) ** 20)
    poly_str = str(sp_p20)
    t_b1, _, _ = median_cold_time(lambda: rsym.Context(), lambda c: c.parse(poly_str))
    t_b1_se, _, _ = median_time(lambda: se.sympify(poly_str), min_repeats=3, min_window_s=0.1, warmup=1)
    t_b1_sp, _ = median_cold_sympy(lambda: None, lambda _: sp.parse_expr(poly_str), repeats=1, warmup=0)
    mbs_b1 = (len(poly_str) / (1024 * 1024)) / t_b1
    print(f"[B1] parse_large (41 KB): rsym {t_b1*1e3:.2f} ms ({mbs_b1:.1f} MB/s) | SE {t_b1_se*1e3:.1f} ms ({t_b1_se/t_b1:.1f}x) | SP {t_b1_sp*1e3:.1f} ms ({t_b1_sp/t_b1:.0f}x)", flush=True)
    summary.append(("B1 parse_large", f"{t_b1*1e3:.2f} ms ({mbs_b1:.1f} MB/s)", f"{t_b1_se/t_b1:.1f}x SE / {t_b1_sp/t_b1:.0f}x SP", "PASS" if mbs_b1 >= 30.0 else "FAIL"))

    # --- B2: expand_poly ---
    for bid, label, vs, deg in (
        ("B2a", "(x+y+z+1)^20", ("x", "y", "z"), 20),
        ("B2b", "(x+y+z+w+1)^15", ("x", "y", "z", "w"), 15),
    ):
        def setup_b2(vs=vs, d=deg):
            c = rsym.Context()
            s = c.int(1)
            for v in vs:
                s = s + c.symbol(v)
            return c, s**d

        t_r, _, _ = median_cold_time(setup_b2, lambda st: st[1].expand())
        se_base = sum((se.Symbol(v) for v in vs), se.Integer(1)) ** deg
        t_se, _, _ = median_time(lambda: se.expand(se_base), min_repeats=10, min_window_s=0.2, warmup=2)
        t_sp, _ = median_cold_sympy(lambda vs=vs, d=deg: sum((sp.Symbol(v) for v in vs), sp.Integer(1)) ** d, lambda e: sp.expand(e), repeats=2, warmup=1)
        print(f"[{bid}] expand_poly {label}: rsym {t_r*1e3:.2f} ms | SE {t_se*1e3:.2f} ms ({t_se/t_r:.2f}x) | SP {t_sp*1e3:.1f} ms ({t_sp/t_r:.0f}x)", flush=True)
        summary.append((f"{bid} expand_poly", f"{t_r*1e3:.2f} ms", f"{t_se/t_r:.2f}x SE / {t_sp/t_r:.0f}x SP", "PASS" if t_r < t_se else "FAIL"))

    # --- B3: expand_noncomm ---
    def setup_b3():
        c = rsym.Context()
        A, B, C = (c.symbol(n, commutative=False) for n in ("A", "B", "C"))
        return c, (A + B + C) ** 8

    t_b3, _, _ = median_cold_time(setup_b3, lambda st: st[1].expand())
    t_b3_sp, _ = median_cold_sympy(
        lambda: sum(sp.symbols("A B C", commutative=False)) ** 8,
        lambda e: sp.expand(e),
        repeats=2,
        warmup=1,
    )
    print(f"[B3] expand_noncomm (A+B+C)^8: rsym {t_b3*1e3:.2f} ms | SP {t_b3_sp*1e3:.1f} ms ({t_b3_sp/t_b3:.0f}x) [SE commutative only]", flush=True)
    summary.append(("B3 expand_noncomm", f"{t_b3*1e3:.2f} ms", f"{t_b3_sp/t_b3:.0f}x SP", "PASS" if t_b3_sp / t_b3 >= 50 else "FAIL"))

    # --- B4: diff_dag ---
    x0 = -0.3
    for n in (15, 50, 200):
        _, ref_d = dual_diff_dag(n, x0)

        def setup_b4(depth=n):
            c = rsym.Context()
            x = c.symbol("x")
            f = x
            for _ in range(depth):
                f = c.sin(f) + f**2
            return c, x, f

        t_r, _, _ = median_cold_time(setup_b4, lambda st: st[2].diff(st[1]))
        res_se = run_diff_subprocess("symengine", n, x0, timeout_s=10.0)
        res_sp = run_diff_subprocess("sympy", n, x0, timeout_s=10.0)
        se_txt = f"{res_se[0]*1e3:.3f} ms ({res_se[0]/t_r:.2f}x)" if res_se else "TIMEOUT"
        sp_txt = f"{res_sp[0]*1e3:.1f} ms ({res_sp[0]/t_r:.0f}x)" if res_sp else "TIMEOUT"
        print(f"[B4-n{n}] diff_dag: rsym {t_r*1e3:.3f} ms | SE {se_txt} | SP {sp_txt}", flush=True)
        ratio_se = f"{res_se[0]/t_r:.2f}x SE" if res_se else "SE TIMEOUT"
        ratio_sp = f"{res_sp[0]/t_r:.0f}x SP" if res_sp else "SP TIMEOUT"
        passed = (res_se is None or t_r < res_se[0]) and (res_sp is None or t_r < res_sp[0])
        summary.append((f"B4 diff_dag n={n}", f"{t_r*1e3:.3f} ms", f"{ratio_se} / {ratio_sp}", "PASS" if passed else "FAIL"))

    # --- B5: subs_large ---
    sp_large = sp.expand((sx + sy + sz + sw + 1) ** 15)
    large_str = str(sp_large)
    se_large = se.sympify(large_str)
    sex, sey, sez, sew, set_ = se.symbols("x y z w t")
    st_sym = sp.Symbol("t")

    def setup_b5():
        c = rsym.Context()
        e = c.parse(large_str)
        return c, e, *(c.symbol(v) for v in ("x", "y", "z", "w", "t"))

    t_b5a, _, _ = median_cold_time(setup_b5, lambda st: st[1].subs({st[2]: 2, st[3]: 3, st[4]: 5, st[5]: 7}, simultaneous=True))
    t_b5a_se, _, _ = median_time(lambda: se_large.subs({sex: 2, sey: 3, sez: 5, sew: 7}))
    t_b5a_sp, _ = median_cold_sympy(lambda: sp_large, lambda e: e.subs({sx: 2, sy: 3, sz: 5, sw: 7}, simultaneous=True), repeats=2, warmup=1)
    print(f"[B5a] subs_large numeric: rsym {t_b5a*1e3:.2f} ms | SE {t_b5a_se*1e3:.2f} ms ({t_b5a_se/t_b5a:.2f}x) | SP {t_b5a_sp*1e3:.1f} ms ({t_b5a_sp/t_b5a:.0f}x)", flush=True)
    summary.append(("B5a subs numeric", f"{t_b5a*1e3:.2f} ms", f"{t_b5a_se/t_b5a:.2f}x SE / {t_b5a_sp/t_b5a:.0f}x SP", "PASS" if t_b5a < t_b5a_se else "FAIL"))

    t_b5b, _, _ = median_cold_time(
        setup_b5,
        lambda st: st[1].subs({st[2]: 2 * st[6] + 1, st[3]: st[6] - 3, st[4]: 3 * st[6], st[5]: st[6] + 2}, simultaneous=True),
    )
    t_b5b_se, _, _ = median_time(lambda: se_large.subs({sex: 2 * set_ + 1, sey: set_ - 3, sez: 3 * set_, sew: set_ + 2}))
    t_b5b_sp, _ = median_cold_sympy(
        lambda: sp_large,
        lambda e: e.subs({sx: 2 * st_sym + 1, sy: st_sym - 3, sz: 3 * st_sym, sw: st_sym + 2}, simultaneous=True),
        repeats=2,
        warmup=1,
    )
    print(f"[B5b] subs_large symbolic: rsym {t_b5b*1e3:.2f} ms | SE {t_b5b_se*1e3:.2f} ms ({t_b5b_se/t_b5b:.2f}x) | SP {t_b5b_sp*1e3:.1f} ms ({t_b5b_sp/t_b5b:.0f}x)", flush=True)
    summary.append(("B5b subs symbolic", f"{t_b5b*1e3:.2f} ms", f"{t_b5b_se/t_b5b:.2f}x SE / {t_b5b_sp/t_b5b:.0f}x SP", "PASS" if t_b5b < t_b5b_se else "FAIL"))

    # --- B6: poly_mul & try_div_exact (ZZ & QQ) ---
    sp_gens = (sx, sy, sz, sw)
    for dom, cf1, cf2 in (("ZZ", sp.Integer(1), sp.Integer(1)), ("QQ", sp.Rational(1, 3), sp.Rational(1, 5))):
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

        t_m, _, _ = median_cold_time(setup_b6, lambda st: st[1] * st[2])
        t_d, _, _ = median_cold_time(setup_b6_div, lambda st: st[2].try_div_exact(st[1]))
        sp_f = sp.Poly(cf1 * (1 + sx + sy + sz + sw), *sp_gens, domain=dom) ** 5
        sp_g = sp.Poly(cf2 * (1 + 2 * sx - sy + 3 * sz - 2 * sw), *sp_gens, domain=dom) ** 5
        t_sp_m, _, sp_fg = median_time(lambda: sp_f * sp_g, min_repeats=5, min_window_s=0.15, warmup=1)
        t_sp_d, _, _ = median_time(lambda: sp_fg.exquo(sp_f), min_repeats=5, min_window_s=0.15, warmup=1)
        print(f"[B6-{dom}] mul: rsym {t_m*1e3:.2f} ms vs SP {t_sp_m*1e3:.2f} ms ({t_sp_m/t_m:.1f}x) | div: rsym {t_d*1e3:.2f} ms vs SP {t_sp_d*1e3:.2f} ms ({t_sp_d/t_d:.1f}x)", flush=True)
        summary.append((f"B6-{dom} mul", f"{t_m*1e3:.2f} ms", f"{t_sp_m/t_m:.1f}x SP (target >=50x)", "PASS" if (t_sp_m / t_m) >= 50.0 else "FAIL"))
        summary.append((f"B6-{dom} div", f"{t_d*1e3:.2f} ms", f"{t_sp_d/t_d:.1f}x SP (target >=50x)", "PASS" if (t_sp_d / t_d) >= 50.0 else "FAIL"))

    # --- B7a: L1-Tiled Chunked VM (200-op transcendental DAG x 10^6 f64 points) ---
    import os
    ncpus = os.cpu_count() or 1
    c7 = rsym.Context()
    rx, ry = c7.symbol("x"), c7.symbol("y")
    rf = rx + 0.1 * ry
    for _ in range(50):
        rf = c7.sin(rf) + 0.1 * rf**2
    compiled = rf.compile([rx, ry])

    se_x, se_y = se.symbols("x y")
    se_f = se_x + 0.1 * se_y
    for _ in range(50):
        se_f = se.sin(se_f) + 0.1 * se_f**2
    se_fn_lambda = se.Lambdify([se_x, se_y], [se_f], backend="lambda", cse=True)
    se_fn_llvm = se.Lambdify([se_x, se_y], [se_f], backend="llvm", cse=True)

    N = 1_000_000
    xs = np.linspace(-0.2, 0.2, N, dtype=np.float64)
    ys = np.linspace(0.3, -0.1, N, dtype=np.float64)
    inp_se = np.column_stack([xs, ys])

    def numpy_dag(x_arr, y_arr):
        v = x_arr + 0.1 * y_arr
        for _ in range(50):
            v = np.sin(v) + 0.1 * v * v
        return v

    ref_out = numpy_dag(xs, ys)
    t_b7_1t, _, out_1t = median_time(lambda: compiled.eval_batch([xs, ys], parallel=False), min_repeats=5, min_window_s=0.3, warmup=2)
    t_b7_par, _, out_par = median_time(lambda: compiled.eval_batch([xs, ys], parallel=True), min_repeats=10, min_window_s=0.3, warmup=3)
    t_b7_np, _, _ = median_time(lambda: numpy_dag(xs, ys), min_repeats=3, min_window_s=0.3, warmup=1)
    t_b7_se_lam, _, _ = median_time(lambda: se_fn_lambda(inp_se), min_repeats=2, min_window_s=0.3, warmup=1)
    t_b7_se_llvm, _, _ = median_time(lambda: se_fn_llvm(inp_se), min_repeats=2, min_window_s=0.3, warmup=1)

    err_1t = float(np.max(np.abs(out_1t - ref_out) / np.maximum(np.abs(ref_out), 1.0)))
    err_par = float(np.max(np.abs(out_par - ref_out) / np.maximum(np.abs(ref_out), 1.0)))
    assert max(err_1t, err_par) <= 1e-12, f"B7a error too high: {err_1t}, {err_par}"

    print(
        f"[B7a] eval_batch transcendental ({compiled.num_insts()} insts, regs={compiled.num_regs()}, N=1e6, max_err={max(err_1t, err_par):.2e}):\n"
        f"     rsym (1T):          {t_b7_1t*1e3:8.2f} ms  (1T vs NP: {t_b7_np/t_b7_1t:.2f}x | 1T vs SE-llvm: {t_b7_se_llvm/t_b7_1t:.2f}x)\n"
        f"     rsym (rayon {ncpus:2d}T):  {t_b7_par*1e3:8.2f} ms  ({t_b7_1t/t_b7_par:.2f}x MT scaling | MT vs NP: {t_b7_np/t_b7_par:.1f}x | MT vs SE-llvm: {t_b7_se_llvm/t_b7_par:.1f}x)\n"
        f"     SymPy/NumPy:        {t_b7_np*1e3:8.2f} ms\n"
        f"     SE lambda(cse):     {t_b7_se_lam*1e3:8.2f} ms\n"
        f"     SE llvm(cse):       {t_b7_se_llvm*1e3:8.2f} ms",
        flush=True,
    )
    summary.append(("B7a eval 1T (libm)", f"{t_b7_1t*1e3:.1f} ms", f"{t_b7_np/t_b7_1t:.2f}x NP / {t_b7_se_llvm/t_b7_1t:.2f}x SE-llvm", "PASS" if (t_b7_1t < t_b7_se_llvm and err_1t <= 1e-12) else "FAIL"))
    summary.append((f"B7a eval MT ({ncpus}T)", f"{t_b7_par*1e3:.1f} ms ({t_b7_1t/t_b7_par:.2f}x)", f"{t_b7_np/t_b7_par:.1f}x NP / {t_b7_se_llvm/t_b7_par:.1f}x SE-llvm", "PASS" if (t_b7_par < t_b7_1t and err_par <= 1e-12) else "FAIL"))

    # --- B7b: Pure arithmetic SIMD (+, -, *, /, ZERO libm calls) ---
    c7b = rsym.Context()
    bx, by = c7b.symbol("x"), c7b.symbol("y")
    bf = bx + 0.1 * by
    for _ in range(25):
        bf = (bf**2 + bx) / (1.0 + by**2 + 0.5 * bf**2)
    bcomp = bf.compile([bx, by])

    sbe_x, sbe_y = se.symbols("x y")
    sbe_f = sbe_x + 0.1 * sbe_y
    for _ in range(25):
        sbe_f = (sbe_f**2 + sbe_x) / (1.0 + sbe_y**2 + 0.5 * sbe_f**2)
    sbe_llvm = se.Lambdify([sbe_x, sbe_y], [sbe_f], backend="llvm", cse=True)

    def numpy_arith_dag(x_arr, y_arr):
        v = x_arr + 0.1 * y_arr
        for _ in range(25):
            v = (v * v + x_arr) / (1.0 + y_arr * y_arr + 0.5 * v * v)
        return v

    ref_b = numpy_arith_dag(xs, ys)
    t_b7b_1t, _, out_b_1t = median_time(lambda: bcomp.eval_batch([xs, ys], parallel=False), min_repeats=10, min_window_s=0.3, warmup=3)
    t_b7b_par, _, out_b_par = median_time(lambda: bcomp.eval_batch([xs, ys], parallel=True), min_repeats=15, min_window_s=0.3, warmup=3)
    t_b7b_np, _, _ = median_time(lambda: numpy_arith_dag(xs, ys), min_repeats=5, min_window_s=0.3, warmup=2)
    t_b7b_se_llvm, _, _ = median_time(lambda: sbe_llvm(inp_se), min_repeats=3, min_window_s=0.3, warmup=1)

    err_b1 = float(np.max(np.abs(out_b_1t - ref_b) / np.maximum(np.abs(ref_b), 1.0)))
    err_bp = float(np.max(np.abs(out_b_par - ref_b) / np.maximum(np.abs(ref_b), 1.0)))
    assert max(err_b1, err_bp) <= 1e-12, f"B7b error too high: {err_b1}, {err_bp}"

    print(
        f"[B7b] eval_batch pure-arith SIMD ({bcomp.num_insts()} insts, regs={bcomp.num_regs()}, N=1e6, max_err={max(err_b1, err_bp):.2e}):\n"
        f"     rsym (1T):          {t_b7b_1t*1e3:8.2f} ms  (1T vs NP: {t_b7b_np/t_b7b_1t:.2f}x | 1T vs SE-llvm: {t_b7b_se_llvm/t_b7b_1t:.2f}x)\n"
        f"     rsym (rayon {ncpus:2d}T):  {t_b7b_par*1e3:8.2f} ms  ({t_b7b_1t/t_b7b_par:.2f}x MT scaling | MT vs NP: {t_b7b_np/t_b7b_par:.1f}x | MT vs SE-llvm: {t_b7b_se_llvm/t_b7b_par:.1f}x)\n"
        f"     SymPy/NumPy:        {t_b7b_np*1e3:8.2f} ms\n"
        f"     SE llvm(cse):       {t_b7b_se_llvm*1e3:8.2f} ms",
        flush=True,
    )
    summary.append(("B7b arith 1T (SIMD)", f"{t_b7b_1t*1e3:.1f} ms", f"{t_b7b_np/t_b7b_1t:.2f}x NP / {t_b7b_se_llvm/t_b7b_1t:.2f}x SE-llvm", "PASS" if (t_b7b_1t < t_b7b_np and err_b1 <= 1e-12) else "FAIL"))
    summary.append((f"B7b arith MT ({ncpus}T)", f"{t_b7b_par*1e3:.1f} ms ({t_b7b_1t/t_b7b_par:.2f}x)", f"{t_b7b_np/t_b7b_par:.1f}x NP / {t_b7b_se_llvm/t_b7b_par:.1f}x SE-llvm", "PASS" if (t_b7b_par < t_b7b_1t and err_bp <= 1e-12) else "FAIL"))

    # --- B8: Memory RSS + 200-iter GC torture + layout locks ---
    rss_code_rsym = (
        "import ctypes, gc, rsym\n"
        "from ctypes import wintypes\n"
        "class PMC(ctypes.Structure):\n"
        " _fields_=[('cb',wintypes.DWORD),('pf',wintypes.DWORD),('pws',ctypes.c_size_t),('ws',ctypes.c_size_t),('a',ctypes.c_size_t),('b',ctypes.c_size_t),('c',ctypes.c_size_t),('d',ctypes.c_size_t),('e',ctypes.c_size_t),('f',ctypes.c_size_t)]\n"
        "def rss():\n"
        " p=ctypes.WinDLL('psapi'); k=ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype=wintypes.HANDLE\n"
        " p.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD]; p.GetProcessMemoryInfo.restype=wintypes.BOOL\n"
        " m=PMC(); m.cb=ctypes.sizeof(m); p.GetProcessMemoryInfo(k.GetCurrentProcess(),ctypes.byref(m),m.cb); return m.ws/(1024*1024)\n"
        "ctx=rsym.Context(); x,y,z,w=(ctx.symbol(n) for n in 'xyzw'); b=rss()\n"
        "e=((1+x+y+z+w)**15).expand()\n"
        "print(f'{rss()-b:.2f}')\n"
    )
    rss_code_sp = (
        "import ctypes, sympy as sp\n"
        "from ctypes import wintypes\n"
        "class PMC(ctypes.Structure):\n"
        " _fields_=[('cb',wintypes.DWORD),('pf',wintypes.DWORD),('pws',ctypes.c_size_t),('ws',ctypes.c_size_t),('a',ctypes.c_size_t),('b',ctypes.c_size_t),('c',ctypes.c_size_t),('d',ctypes.c_size_t),('e',ctypes.c_size_t),('f',ctypes.c_size_t)]\n"
        "def rss():\n"
        " p=ctypes.WinDLL('psapi'); k=ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype=wintypes.HANDLE\n"
        " p.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(PMC),wintypes.DWORD]; p.GetProcessMemoryInfo.restype=wintypes.BOOL\n"
        " m=PMC(); m.cb=ctypes.sizeof(m); p.GetProcessMemoryInfo(k.GetCurrentProcess(),ctypes.byref(m),m.cb); return m.ws/(1024*1024)\n"
        "x,y,z,w=sp.symbols('x y z w'); b=rss()\n"
        "e=sp.expand((1+x+y+z+w)**15)\n"
        "print(f'{rss()-b:.2f}')\n"
    )
    d_rss_r = measure_subprocess_rss(rss_code_rsym)
    d_rss_sp = measure_subprocess_rss(rss_code_sp)

    c8 = rsym.Context()
    x8, y8, z8 = c8.symbol("x"), c8.symbol("y"), c8.symbol("z")
    rss_gc0 = None
    nodes_gc0 = None
    for i in range(200):
        tmp = ((x8 + y8 + z8 + 1) ** 12).expand()
        del tmp
        gc.collect()
        c8.gc()
        if i == 10:
            rss_gc0 = get_rss_mb()
            nodes_gc0 = c8.node_count()
    rss_gc_delta = get_rss_mb() - rss_gc0
    nodes_gc_delta = c8.node_count() - nodes_gc0
    print(f"[B8] Memory delta (x+y+z+w+1)^15: rsym +{d_rss_r:.2f} MB | SymPy +{d_rss_sp:.2f} MB | GC-200 delta: {rss_gc_delta:+.2f} MB, dnodes={nodes_gc_delta}", flush=True)
    summary.append(("B8 RSS & GC-200", f"+{d_rss_r:.2f} MB / GC {rss_gc_delta:+.2f} MB", f"SP +{d_rss_sp:.2f} MB", "PASS" if (nodes_gc_delta == 0 and rss_gc_delta < 5.0 and rsym.expr_node_size() == 24) else "FAIL"))

    print("\n" + "=" * 94)
    print(f"{'Benchmark':<20} | {'rsym':<28} | {'Speedup / Ref':<26} | Status")
    print("-" * 94)
    for name, val, ref, st in summary:
        print(f"{name:<20} | {val:<28} | {ref:<26} | {st}")
    print("=" * 94)


if __name__ == "__main__":
    main()
