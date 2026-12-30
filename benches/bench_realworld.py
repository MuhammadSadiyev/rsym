"""Phase 5 Real-World End-to-End Benchmarks: `rsym` vs `SymPy 1.14` / `SymPy + NumPy`.

1. DoS-safe AI Math Verifier pipeline (210 equivalence pairs + 5 adversarial DoS payloads).
2. 3-DOF Planar Robot Euler–Lagrange Dynamics (symbolic FK -> T, V -> M, G -> simplify ->
   inv -> compile -> 100,000 trajectory evaluations, 1T & multi-thread).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import sympy as sp
from sympy.core.cache import clear_cache

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))

import ai_math_verifier as ai  # noqa: E402
import robot_3dof_dynamics as rob  # noqa: E402


def verify_pair_sympy(kind: str, lhs_s: str, rhs_s: str) -> bool:
    sx, sy = sp.symbols("x y")
    loc = {"x": sx, "y": sy}
    lhs = sp.sympify(lhs_s, locals=loc)
    rhs = sp.sympify(rhs_s, locals=loc)
    diff_e = (sp.diff(lhs, sx) - rhs) if kind == "diff" else (lhs - rhs)
    if kind in ("alg", "mv"):
        return sp.expand(diff_e) == 0
    if kind == "rat":
        return sp.cancel(diff_e) == 0
    if kind == "trig":
        return sp.simplify(diff_e) == 0 or sp.trigsimp(diff_e) == 0
    return sp.simplify(diff_e) == 0


def bench_ai_verifier() -> None:
    print("=== Real-World #1: DoS-Safe AI Math Verifier (210 pairs + 5 DoS payloads) ===")
    pairs = ai.build_pairs()

    # rsym cold-Context per pair
    t0 = time.perf_counter()
    r_ok = sum(1 for k, l, r, exp in pairs if ai.verify_pair_rsym(k, l, r) == exp)
    t_rsym = time.perf_counter() - t0
    assert r_ok == len(pairs)

    # SymPy with cleared cache
    clear_cache()
    t0 = time.perf_counter()
    s_ok = sum(1 for k, l, r, exp in pairs if verify_pair_sympy(k, l, r) == exp)
    t_sympy = time.perf_counter() - t0

    print(
        f"  210 pairs: rsym = {t_rsym*1000:7.2f} ms ({len(pairs)/t_rsym:7,.0f} pairs/s, {r_ok}/{len(pairs)}) | "
        f"SymPy = {t_sympy*1000:8.2f} ms ({len(pairs)/t_sympy:6,.0f} pairs/s, {s_ok}/{len(pairs)}) | "
        f"Speedup = {t_sympy/t_rsym:.1f}x"
    )
    print("  5 adversarial DoS payloads (rsym Context(max_nodes=50_000, max_pool_entries=200_000)):")
    for name, payload in ai.adversarial_payloads():
        ok, ms, status = ai.run_adversarial_rsym(name, payload)
        assert ok, f"DoS not contained: {name}"
        print(f"    {name:<18} | {ms:6.2f} ms | {status}")


def bench_robot_3dof() -> None:
    print("\n=== Real-World #2: 3-DOF Planar Robot Euler–Lagrange Dynamics (100,000 pts) ===")
    rng = np.random.default_rng(42)
    q_arr = np.ascontiguousarray(rng.uniform(-np.pi, np.pi, size=(3, 100_000)), dtype=np.float64)

    # Warmup / correctness check first
    r_mt = rob.build_and_run_rsym(q_arr, parallel=True)
    r_1t = rob.build_and_run_rsym(q_arr, parallel=False)
    clear_cache()
    s_res = rob.build_and_run_sympy(q_arr)

    max_err = max(
        float(np.max(np.abs(a - b)))
        for a, b in list(zip(r_mt["inv_vals"], s_res["inv_vals"]))
        + list(zip(r_mt["g_vals"], s_res["g_vals"]))
    )
    assert max_err <= 1e-10, f"max_err too large: {max_err}"

    print(f"  Verification: max_abs_err = {max_err:.3e} (<= 1e-10)")
    print(f"  {'Stage':<20} | {'rsym (1T)':>10} | {'rsym (MT)':>10} | {'SymPy+NP':>10} | {'MT Speedup':>10}")
    print("  " + "-" * 72)
    for key, label in [
        ("t_sym_ms", "Symbolic + inv"),
        ("t_cmp_ms", "Compile / lambdify"),
        ("t_eval_ms", "100K eval"),
        ("t_total_ms", "End-to-end total"),
    ]:
        v1 = r_1t[key]
        vm = r_mt[key]
        vs = s_res[key]
        sp_up = vs / vm if vm > 0 else float("inf")
        print(f"  {label:<20} | {v1:7.2f} ms | {vm:7.2f} ms | {vs:7.2f} ms | {sp_up:9.1f}x")


def main() -> None:
    bench_ai_verifier()
    bench_robot_3dof()


if __name__ == "__main__":
    main()
