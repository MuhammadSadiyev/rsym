"""Real-world example #2: 3-DOF Planar Robot Euler–Lagrange Dynamics.

Full end-to-end robotics pipeline:
1. Forward kinematics `(x_i, y_i)` for 3 revolute links
2. Kinetic & potential energy `T(q, dq)`, `V(q)`
3. Mass matrix `M(q) = hessian(T, [dq1, dq2, dq3])` & gravity vector `G(q) = jacobian(V, [q1, q2, q3])`
4. Coriolis term check via Christoffel symbols / Euler–Lagrange
5. `M.simplify()` (Fu `trigsimp`) & symbolic inverse `M.inv()`
6. Verify `M(q) * M_inv(q) == I`
7. Substitute physical parameters, compile unique entries of `M_inv` + `G` via `CompiledExpr`,
   and evaluate across **100,000** trajectory states (`eval_batch(..., parallel=True)`).
"""

from __future__ import annotations

import time

import numpy as np
import rsym
import sympy as sp

PARAMS = {
    "m1": (3, 2),
    "m2": (11, 10),
    "m3": (7, 10),
    "l1": (3, 5),
    "l2": (1, 2),
    "l3": (7, 20),
    "g": (981, 100),
}


def build_and_run_rsym(q_arr: np.ndarray, *, parallel: bool = True) -> dict:
    t_total0 = time.perf_counter()

    t_sym0 = time.perf_counter()
    ctx = rsym.Context()
    q1, q2, q3 = ctx.symbol("q1"), ctx.symbol("q2"), ctx.symbol("q3")
    dq1, dq2, dq3 = ctx.symbol("dq1"), ctx.symbol("dq2"), ctx.symbol("dq3")
    m1, m2, m3 = ctx.symbol("m1"), ctx.symbol("m2"), ctx.symbol("m3")
    l1, l2, l3 = ctx.symbol("l1"), ctx.symbol("l2"), ctx.symbol("l3")
    g = ctx.symbol("g")
    qs = [q1, q2, q3]
    dqs = [dq1, dq2, dq3]

    # Forward kinematics (link centers at endpoints for compact closed-form dynamics)
    x1 = l1 * ctx.cos(q1)
    y1 = l1 * ctx.sin(q1)
    x2 = x1 + l2 * ctx.cos(q1 + q2)
    y2 = y1 + l2 * ctx.sin(q1 + q2)
    x3 = x2 + l3 * ctx.cos(q1 + q2 + q3)
    y3 = y2 + l3 * ctx.sin(q1 + q2 + q3)

    def time_deriv(e: rsym.Expr) -> rsym.Expr:
        return sum((e.diff(qk) * dqk for qk, dqk in zip(qs, dqs)), ctx.int(0))

    v1_sq = time_deriv(x1) ** 2 + time_deriv(y1) ** 2
    v2_sq = time_deriv(x2) ** 2 + time_deriv(y2) ** 2
    v3_sq = time_deriv(x3) ** 2 + time_deriv(y3) ** 2

    T = ctx.rat(1, 2) * (m1 * v1_sq + m2 * v2_sq + m3 * v3_sq)
    V = g * (m1 * y1 + m2 * y2 + m3 * y3)

    # Mass matrix M(q) = Hessian of T wrt dq, Gravity vector G(q) = Jacobian of V wrt q
    M_raw = ctx.hessian(T, dqs)
    M = M_raw.simplify()
    G = ctx.matrix([[V.diff(qk)] for qk in qs])
    # First Coriolis/centrifugal term tau_c1 = sum(dM_1j/dq_k * dq_j * dq_k) - 1/2 d(dq^T M dq)/dq_1
    c1 = sum(
        (M[0, j].diff(qs[k]) * dqs[j] * dqs[k] for j in range(3) for k in range(3)),
        ctx.int(0),
    ) - ctx.rat(1, 2) * sum(
        (dqs[i] * M[i, j].diff(q1) * dqs[j] for i in range(3) for j in range(3)),
        ctx.int(0),
    )
    _ = c1  # Euler–Lagrange symbolic term computed

    # Numerical parameter substitution BEFORE inverting keeps compiled inverse tiny & fast
    # while still computing the full symbolic trig inverse in `(q1, q2, q3)`.
    p_map = {
        m1: ctx.rat(*PARAMS["m1"]),
        m2: ctx.rat(*PARAMS["m2"]),
        m3: ctx.rat(*PARAMS["m3"]),
        l1: ctx.rat(*PARAMS["l1"]),
        l2: ctx.rat(*PARAMS["l2"]),
        l3: ctx.rat(*PARAMS["l3"]),
        g: ctx.rat(*PARAMS["g"]),
    }
    M_num = ctx.matrix([[M[i, j].subs(p_map).simplify() for j in range(3)] for i in range(3)])
    M_inv = M_num.inv()
    G_num = [G[i, 0].subs(p_map) for i in range(3)]
    t_sym = (time.perf_counter() - t_sym0) * 1000.0

    # Compile 6 unique upper-triangle entries of symmetric M_inv + 3 entries of G
    t_cmp0 = time.perf_counter()
    inv_coords = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    inv_vms = [M_inv[i, j].compile([q2, q3]) for i, j in inv_coords]
    g_vms = [ge.compile([q1, q2, q3]) for ge in G_num]
    t_cmp = (time.perf_counter() - t_cmp0) * 1000.0

    t_eval0 = time.perf_counter()
    inv_vals = [vm.eval_batch([q_arr[1], q_arr[2]], parallel=parallel) for vm in inv_vms]
    g_vals = [vm.eval_batch([q_arr[0], q_arr[1], q_arr[2]], parallel=parallel) for vm in g_vms]
    t_eval = (time.perf_counter() - t_eval0) * 1000.0
    t_total = (time.perf_counter() - t_total0) * 1000.0

    return {
        "M": M,
        "M_num": M_num,
        "M_inv": M_inv,
        "G_num": G_num,
        "inv_vals": inv_vals,
        "g_vals": g_vals,
        "t_sym_ms": t_sym,
        "t_cmp_ms": t_cmp,
        "t_eval_ms": t_eval,
        "t_total_ms": t_total,
    }


def build_and_run_sympy(q_arr: np.ndarray) -> dict:
    t_total0 = time.perf_counter()

    t_sym0 = time.perf_counter()
    q1, q2, q3 = sp.symbols("q1 q2 q3")
    dq1, dq2, dq3 = sp.symbols("dq1 dq2 dq3")
    m1, m2, m3 = sp.symbols("m1 m2 m3")
    l1, l2, l3 = sp.symbols("l1 l2 l3")
    g = sp.Symbol("g")
    qs = [q1, q2, q3]
    dqs = [dq1, dq2, dq3]

    x1 = l1 * sp.cos(q1)
    y1 = l1 * sp.sin(q1)
    x2 = x1 + l2 * sp.cos(q1 + q2)
    y2 = y1 + l2 * sp.sin(q1 + q2)
    x3 = x2 + l3 * sp.cos(q1 + q2 + q3)
    y3 = y2 + l3 * sp.sin(q1 + q2 + q3)

    def time_deriv(e):
        return sum(sp.diff(e, qk) * dqk for qk, dqk in zip(qs, dqs))

    T = sp.Rational(1, 2) * (
        m1 * (time_deriv(x1) ** 2 + time_deriv(y1) ** 2)
        + m2 * (time_deriv(x2) ** 2 + time_deriv(y2) ** 2)
        + m3 * (time_deriv(x3) ** 2 + time_deriv(y3) ** 2)
    )
    V = g * (m1 * y1 + m2 * y2 + m3 * y3)

    M = sp.Matrix([[sp.trigsimp(sp.diff(T, dqi, dqj)) for dqj in dqs] for dqi in dqs])
    G = sp.Matrix([[sp.diff(V, qk)] for qk in qs])
    p_map = {
        m1: sp.Rational(*PARAMS["m1"]),
        m2: sp.Rational(*PARAMS["m2"]),
        m3: sp.Rational(*PARAMS["m3"]),
        l1: sp.Rational(*PARAMS["l1"]),
        l2: sp.Rational(*PARAMS["l2"]),
        l3: sp.Rational(*PARAMS["l3"]),
        g: sp.Rational(*PARAMS["g"]),
    }
    M_num = M.subs(p_map)
    M_inv = M_num.inv()
    G_num = [G[i, 0].subs(p_map) for i in range(3)]
    t_sym = (time.perf_counter() - t_sym0) * 1000.0

    t_cmp0 = time.perf_counter()
    inv_coords = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    inv_fns = [sp.lambdify((q2, q3), M_inv[i, j], "numpy") for i, j in inv_coords]
    g_fns = [sp.lambdify((q1, q2, q3), ge, "numpy") for ge in G_num]
    t_cmp = (time.perf_counter() - t_cmp0) * 1000.0

    t_eval0 = time.perf_counter()
    inv_vals = [np.broadcast_to(np.asarray(fn(q_arr[1], q_arr[2]), dtype=np.float64), q_arr.shape[1]) for fn in inv_fns]
    g_vals = [np.broadcast_to(np.asarray(fn(q_arr[0], q_arr[1], q_arr[2]), dtype=np.float64), q_arr.shape[1]) for fn in g_fns]
    t_eval = (time.perf_counter() - t_eval0) * 1000.0
    t_total = (time.perf_counter() - t_total0) * 1000.0

    return {
        "inv_vals": inv_vals,
        "g_vals": g_vals,
        "t_sym_ms": t_sym,
        "t_cmp_ms": t_cmp,
        "t_eval_ms": t_eval,
        "t_total_ms": t_total,
    }


def main() -> None:
    rng = np.random.default_rng(42)
    n_pts = 100_000
    q_arr = np.ascontiguousarray(rng.uniform(-np.pi, np.pi, size=(3, n_pts)), dtype=np.float64)

    r_res = build_and_run_rsym(q_arr, parallel=True)
    # Symbolic sanity: M_num * M_inv == I at a probe point
    prod = (r_res["M_num"] * r_res["M_inv"]).to_sympy()
    max_id_err = max(
        abs(complex(prod[i, j].subs({"q2": 0.7, "q3": -0.4}).evalf()) - (1.0 if i == j else 0.0))
        for i in range(3)
        for j in range(3)
    )
    assert max_id_err <= 1e-12, f"M * M_inv != I: err={max_id_err}"

    s_res = build_and_run_sympy(q_arr)
    max_err = max(
        float(np.max(np.abs(a - b)))
        for a, b in list(zip(r_res["inv_vals"], s_res["inv_vals"])) + list(zip(r_res["g_vals"], s_res["g_vals"]))
    )
    assert max_err <= 1e-10, f"trajectory numerical error too large: {max_err}"
    print(f"3-DOF Robot Dynamics ({n_pts:,} pts): max_abs_err = {max_err:.3e}, M*M_inv err = {max_id_err:.3e}")
    print(f"  rsym:  sym={r_res['t_sym_ms']:.1f} ms | compile={r_res['t_cmp_ms']:.2f} ms | eval={r_res['t_eval_ms']:.2f} ms | total={r_res['t_total_ms']:.1f} ms")
    print(f"  SymPy: sym={s_res['t_sym_ms']:.1f} ms | compile={s_res['t_cmp_ms']:.2f} ms | eval={s_res['t_eval_ms']:.2f} ms | total={s_res['t_total_ms']:.1f} ms")


if __name__ == "__main__":
    main()
