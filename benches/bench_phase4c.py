"""Phase 4C Honest Cold-Context Benchmark: `rsym.dsolve` vs SymPy 1.14.

Every timed `rsym` iteration runs in a fresh `rsym.Context()`, every SymPy iteration
clears `@cacheit`. All outputs are verified via `checkodesol` before timing.
"""

from __future__ import annotations

import statistics
import time
import rsym
import sympy as sp
from sympy.core.cache import clear_cache


def _bench_pair(name: str, rsym_fn, sympy_fn, verify_fn=None, min_window_s: float = 0.20, min_iters: int = 5):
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
        if len(s_times) >= 12:
            break

    rm = statistics.median(r_times)
    sm = statistics.median(s_times)
    speedup = sm / rm if rm > 0 else float("inf")
    print(f"{name:<34} | {rm:9.3f} ms | {sm:9.3f} ms | {speedup:8.1f}x")
    return rm, sm, speedup


def main():
    sx = sp.Symbol("x")
    sy = sp.Function("y")(sx)
    syp = sy.diff(sx)
    sy2 = sy.diff(sx, 2)
    sy3 = sy.diff(sx, 3)
    sy4 = sy.diff(sx, 4)

    print(f"{'Benchmark':<34} | {'rsym (ms)':>12} | {'SymPy (ms)':>12} | {'Speedup':>9}")
    print("-" * 76)

    cases = [
        (
            "1st separable y'=x*y^2",
            lambda c, x, y, yp, y2, y3, y4: yp - x * y**2,
            syp - sx * sy**2,
            None,
        ),
        (
            "1st linear y'+2xy=x*exp(-x^2)",
            lambda c, x, y, yp, y2, y3, y4: yp + 2 * x * y - x * c.exp(-(x**2)),
            syp + 2 * sx * sy - sx * sp.exp(-(sx**2)),
            None,
        ),
        (
            "1st Bernoulli y'+y/x=y^2",
            lambda c, x, y, yp, y2, y3, y4: yp + y / x - y**2,
            syp + sy / sx - sy**2,
            None,
        ),
        (
            "1st exact (2xy+3x^2)+(x^2+2y)y'=0",
            lambda c, x, y, yp, y2, y3, y4: (2 * x * y + 3 * x**2) + (x**2 + 2 * y) * yp,
            (2 * sx * sy + 3 * sx**2) + (sx**2 + 2 * sy) * syp,
            "exact_hint",
        ),
        (
            "2nd resonant + ICS y''+y=cos(x)",
            lambda c, x, y, yp, y2, y3, y4: y2 + y - c.cos(x),
            sy2 + sy - sp.cos(sx),
            "ivp",
        ),
        (
            "2nd VOP y''+y=tan(x)",
            lambda c, x, y, yp, y2, y3, y4: y2 + y - c.tan(x),
            sy2 + sy - sp.tan(sx),
            None,
        ),
        (
            "2nd VOP y''+y=1/cos(x)",
            lambda c, x, y, yp, y2, y3, y4: y2 + y - 1 / c.cos(x),
            sy2 + sy - 1 / sp.cos(sx),
            None,
        ),
        (
            "3rd triple res y'''-3y''+3y'-y=e^x",
            lambda c, x, y, yp, y2, y3, y4: y3 - 3 * y2 + 3 * yp - y - c.exp(x),
            sy3 - 3 * sy2 + 3 * syp - sy - sp.exp(sx),
            None,
        ),
        (
            "4th const coeff y''''-y=cos(x)",
            lambda c, x, y, yp, y2, y3, y4: y4 - y - c.cos(x),
            sy4 - sy - sp.cos(sx),
            None,
        ),
        (
            "Cauchy-Euler x^2y''-2xy'+2y=x^3",
            lambda c, x, y, yp, y2, y3, y4: x**2 * y2 - 2 * x * yp + 2 * y - x**3,
            sx**2 * sy2 - 2 * sx * syp + 2 * sy - sx**3,
            None,
        ),
    ]

    for label, r_builder, s_ode, mode in cases:
        def r_run(b=r_builder, m=mode):
            ctx = rsym.Context()
            x = ctx.symbol("x")
            y_fn = ctx.Function("y")
            y = y_fn(x)
            yp = y.diff(x)
            y2 = y.diff(x, 2)
            y3 = y.diff(x, 3)
            y4 = y.diff(x, 4)
            ode = b(ctx, x, y, yp, y2, y3, y4)
            if m == "ivp":
                return ctx.dsolve(ode, y, ics={y_fn(0): 1, yp.subs(x, 0): 0})
            return ctx.dsolve(ode, y)

        def s_run(o=s_ode, m=mode):
            if m == "ivp":
                return sp.dsolve(o, sy, ics={sy.subs(sx, 0): 1, syp.subs(sx, 0): 0})
            if m == "exact_hint":
                return sp.dsolve(o, sy, hint="1st_exact")
            return sp.dsolve(o, sy)

        def verify(r_out, s_out, o=s_ode, m=mode):
            r_sp = r_out.to_sympy()
            chk_r = sp.checkodesol(o, r_sp)
            ok_r = chk_r[0][0] if isinstance(chk_r[0], tuple) else chk_r[0]
            assert ok_r is True, f"rsym failed checkodesol on {label}: {r_sp}, chk={chk_r}"
            chk_s = sp.checkodesol(o, s_out)
            if isinstance(chk_s, list):
                assert all((c[0] if isinstance(c, tuple) else c) is True for c in chk_s), chk_s
            else:
                ok_s = chk_s[0][0] if isinstance(chk_s[0], tuple) else chk_s[0]
                assert ok_s is True, f"sympy failed checkodesol on {label}: {s_out}, chk={chk_s}"
            if m == "ivp":
                assert sp.simplify(r_sp.rhs.subs(sx, 0) - 1) == 0
                assert sp.simplify(sp.diff(r_sp.rhs, sx).subs(sx, 0)) == 0

        _bench_pair(label, r_run, s_run, verify_fn=verify)


if __name__ == "__main__":
    main()
