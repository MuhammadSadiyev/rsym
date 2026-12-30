"""Phase 4B Honest Cold-Context Benchmark: `rsym.integrate` vs SymPy 1.14.

Every timed `rsym` iteration runs inside a FRESH `rsym.Context()` (zero hash-consing
warm cache), and every timed SymPy iteration clears SymPy's `@cacheit` cache.
All outputs are mathematically verified before timing.
"""

from __future__ import annotations

import statistics
import time
import rsym
import sympy as sp
from sympy.core.cache import clear_cache


def _bench_pair(name: str, rsym_fn, sympy_fn, verify_fn=None, min_window_s: float = 0.20, min_iters: int = 5):
    # Warmup + verify correctness
    r_out = rsym_fn()
    clear_cache()
    s_out = sympy_fn()
    if verify_fn is not None:
        verify_fn(r_out, s_out)

    r_times = []
    t_start = time.perf_counter()
    while len(r_times) < min_iters or (time.perf_counter() - t_start) < min_window_s:
        t0 = time.perf_counter()
        rsym_fn()
        r_times.append((time.perf_counter() - t0) * 1000.0)
        if len(r_times) >= 50:
            break

    s_times = []
    t_start = time.perf_counter()
    while len(s_times) < min_iters or (time.perf_counter() - t_start) < min_window_s:
        clear_cache()
        t0 = time.perf_counter()
        sympy_fn()
        s_times.append((time.perf_counter() - t0) * 1000.0)
        if len(s_times) >= 15:
            break

    rm = statistics.median(r_times)
    sm = statistics.median(s_times)
    speedup = sm / rm if rm > 0 else float("inf")
    print(f"{name:<32} | {rm:9.3f} ms | {sm:9.3f} ms | {speedup:8.1f}x")
    return rm, sm, speedup


def _verify_indef(expr_s: str):
    sx = sp.Symbol("x")
    f_sp = sp.sympify(expr_s, locals={"x": sx})

    def check(r_out, s_out):
        assert not str(r_out).startswith("Integral("), f"rsym unevaluated for {expr_s}: {r_out}"
        F_sp = r_out.to_sympy()
        dF = sp.diff(F_sp, sx)
        for xv in [0.31, 0.77, 1.23]:
            v1 = complex(dF.subs(sx, xv).evalf(25))
            v2 = complex(f_sp.subs(sx, xv).evalf(25))
            assert abs(v1 - v2) < 1e-8 * max(1.0, abs(v2)), f"mismatch on {expr_s}: {v1} vs {v2}"

    return check


def _verify_nonelem(r_out, s_out):
    assert str(r_out).startswith("Integral("), f"expected Integral, got {r_out}"


def _verify_def(want_sp):
    def check(r_out, s_out):
        assert sp.simplify(r_out.to_sympy() - want_sp) == 0, f"{r_out} vs {want_sp}"
        assert sp.simplify(s_out - want_sp) == 0, f"sympy {s_out} vs {want_sp}"

    return check


def main():
    sx = sp.Symbol("x")
    print(f"{'Benchmark':<32} | {'rsym (ms)':>12} | {'SymPy (ms)':>12} | {'Speedup':>9}")
    print("-" * 74)

    indef_cases = [
        ("RAT 1/(x^4+1)", "1/(x**4 + 1)"),
        (
            "RAT rep deg 3/8 (Hermite+RT)",
            "(x**3 + 2*x + 1)/((x - 1)**2 * (x**2 + 1)**2 * (x + 2)**2)",
        ),
        ("IBP x^5 * exp(2*x)", "x**5 * exp(2*x)"),
        ("IBP exp(2*x) * sin(3*x)", "exp(2*x) * sin(3*x)"),
        ("TRIG sin^5 * cos^4", "sin(x)**5 * cos(x)**4"),
        ("HEURISCH x*exp(x)/(x+1)^2", "(x*exp(x))/(x + 1)**2"),
        ("HEURISCH exp(x^2)+2x^2*exp(x^2)", "exp(x**2) + 2*x**2*exp(x**2)"),
    ]
    for label, src in indef_cases:
        f_sp = sp.sympify(src, locals={"x": sx})

        def r_run(s=src):
            ctx = rsym.Context()
            x = ctx.symbol("x")
            return ctx.integrate(ctx.parse(s), x)

        def s_run(f=f_sp):
            return sp.integrate(f, sx)

        _bench_pair(label, r_run, s_run, verify_fn=_verify_indef(src))

    # Definite improper / discontinuity killers
    def r_def1():
        ctx = rsym.Context()
        x = ctx.symbol("x")
        return ctx.integrate(x**2 * ctx.exp(-x), (x, 0, ctx.const_inf()))

    _bench_pair(
        "DEF x^2*exp(-x) [0,oo]",
        r_def1,
        lambda: sp.integrate(sx**2 * sp.exp(-sx), (sx, 0, sp.oo)),
        verify_fn=_verify_def(sp.Integer(2)),
    )

    def r_def2():
        ctx = rsym.Context()
        x = ctx.symbol("x")
        return ctx.integrate(1 / (2 + ctx.cos(x)), (x, 0, 2 * ctx.const_pi()))

    _bench_pair(
        "DEF 1/(2+cos(x)) [0,2*pi]",
        r_def2,
        lambda: sp.integrate(1 / (2 + sp.cos(sx)), (sx, 0, 2 * sp.pi)),
        verify_fn=_verify_def(2 * sp.pi / sp.sqrt(3)),
    )

    # Non-elementary fast rejection
    for label, src in [
        ("NON-ELEM exp(-x^2)", "exp(-x**2)"),
        ("NON-ELEM sin(x)/x", "sin(x)/x"),
    ]:
        f_sp = sp.sympify(src, locals={"x": sx})

        def r_ne(s=src):
            ctx = rsym.Context()
            x = ctx.symbol("x")
            return ctx.integrate(ctx.parse(s), x)

        _bench_pair(label, r_ne, lambda f=f_sp: sp.integrate(f, sx), verify_fn=_verify_nonelem)


if __name__ == "__main__":
    main()
