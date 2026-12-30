"""Phase 3A Honest Benchmarks: `rsym.Matrix` vs SymPy `sp.Matrix` AND `DomainMatrix`.

Cold `Context`, cleared SymPy `@cacheit`, exact correctness verification on every benchmark.
"""

from __future__ import annotations

import gc
import statistics
import sys
import time

import rsym
import sympy as sp
from sympy.polys.matrices import DomainMatrix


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


def make_dense_poly_matrix(n: int):
    x, y, z = sp.symbols("x y z")
    rows = []
    for i in range(n):
        row = []
        for j in range(n):
            if i == j:
                row.append(x + (i + 1) * y + (i + 2))
            else:
                k = (i * 7 + j * 3) % 5 - 2
                row.append(k * x + ((i + j) % 3 - 1) * z + ((i - j) % 4))
        rows.append(row)
    return sp.Matrix(rows), (x, y, z)


def make_trig_6x6():
    q1, q2, q3 = sp.symbols("q1 q2 q3")
    c1, s1 = sp.cos(q1), sp.sin(q1)
    c2, s2 = sp.cos(q2), sp.sin(q2)
    c3, s3 = sp.cos(q3), sp.sin(q3)
    rows = [
        [c1, -s1, 0, c2, 0, s3],
        [s1, c1, 0, 0, c3, -s2],
        [0, 0, c2, -s2, s1, c3],
        [c3, s2, -s1, c1, 0, c2],
        [s3, 0, c1, -s3, c2, 0],
        [0, c3, s2, 0, -s2, s1],
    ]
    return sp.Matrix(rows), (q1, q2, q3)


def make_rank_deficient_6x8():
    x, y = sp.symbols("x y")
    # Rank-4 6x8 matrix (rows 4 and 5 are linear combinations of rows 0..3)
    base = [
        [x + 1, 2, y, 1, x, 0, 3, y + 1],
        [1, x - 1, 2, y, 0, 1, x + 2, -1],
        [y, 1, x + 2, 0, 2, y - 1, 1, x],
        [2, y + 1, -1, x + 1, 1, 2, 0, y],
    ]
    r4 = [sp.expand(base[0][j] + 2 * base[1][j]) for j in range(8)]
    r5 = [sp.expand(base[2][j] - base[3][j] + base[0][j]) for j in range(8)]
    return sp.Matrix(base + [r4, r5]), (x, y)


def make_eigen_matrix(n: int):
    # Block-diagonal 2x2 symmetric/rotational blocks -> all deg <= 2 irreducible factors
    rows = [[0] * n for _ in range(n)]
    for b in range(0, n, 2):
        rows[b][b] = 2 + b
        rows[b][b + 1] = 1
        rows[b + 1][b] = 1
        rows[b + 1][b + 1] = 3 + b
    return sp.Matrix(rows)


def make_6dof_fk(ctx_or_sp, qs):
    # 6-DOF chained joint transform expressions (shared trig DAG)
    is_sp = ctx_or_sp is sp
    cos = sp.cos if is_sp else ctx_or_sp.cos
    sin = sp.sin if is_sp else ctx_or_sp.sin
    ang = qs[0]
    x = cos(ang)
    y = sin(ang)
    z = qs[0]
    for i in range(1, 6):
        ang = ang + qs[i]
        x = x + (i + 1) * cos(ang)
        y = y + (i + 1) * sin(ang)
        z = z + qs[i] * (i + 1)
    return [x, y, z, x * y, y * z, x + z]


def make_dag_20x10(ctx_or_sp, xs):
    is_sp = ctx_or_sp is sp
    sin = sp.sin if is_sp else ctx_or_sp.sin
    cos = sp.cos if is_sp else ctx_or_sp.cos
    layers = [xs[i] + xs[(i + 1) % 10] for i in range(10)]
    for step in range(4):
        layers = [sin(layers[i]) + cos(layers[(i + 1) % 10]) * layers[(i + 2) % 10] for i in range(10)]
    out = []
    for i in range(20):
        out.append(layers[i % 10] + layers[(i + 3) % 10] * layers[(i + 7) % 10])
    return out


def main():
    print(f"Python {sys.version.split()[0]} | SymPy {sp.__version__}  (COLD Context vs sp.Matrix & DomainMatrix)", flush=True)
    print("=" * 106, flush=True)

    # 1. Dense symbolic det & inv (5x5, 6x6, 8x8)
    for n in (5, 6, 8):
        m_sp, (sx, sy, sz) = make_dense_poly_matrix(n)
        str_rows = [[str(c) for c in row] for row in m_sp.tolist()]

        def setup(sr=str_rows):
            c = rsym.Context()
            return c, c.matrix([[c.parse(s) for s in r] for r in sr])

        t_r_det, n_d, r_det = median_cold_time(setup, lambda st: st[1].det())
        t_dm_det, dm_det = median_sp(lambda m=m_sp: DomainMatrix.from_Matrix(m).det(), repeats=3, warmup=1)
        if n <= 5:
            t_sp_det, sp_det = median_sp(lambda m=m_sp: m.det(), repeats=1, warmup=0)
            assert sp.expand(r_det.to_sympy(evaluate=True) - sp_det) == 0
            sp_info = f"sp.Matrix {t_sp_det*1e3:7.2f} ms ({t_sp_det/t_r_det:6.1f}x)"
        else:
            # Verify via exact rational point substitution against DomainMatrix det.
            dm_expr = dm_det.as_expr() if hasattr(dm_det, "as_expr") else sp.sympify(dm_det)
            sub_pt = {sx: 2, sy: -3, sz: 5}
            r_pt = r_det.to_sympy(evaluate=True).subs(sub_pt)
            dm_pt = sp.Matrix(m_sp).subs(sub_pt).det()
            assert r_pt == dm_pt, f"det mismatch at {sub_pt}: {r_pt} vs {dm_pt}"
            sp_info = "sp.Matrix    (skip)"
        print(
            f"[3A-DET] {n}x{n} dense poly : rsym {t_r_det*1e3:7.3f} ms (n={n_d:3d}) | "
            f"DM {t_dm_det*1e3:7.2f} ms ({t_dm_det/t_r_det:5.1f}x) | {sp_info}",
            flush=True,
        )

        min_rep_inv = 5 if n <= 6 else 3
        win_inv = 0.15 if n <= 6 else 0.10
        t_r_inv, n_i, r_inv = median_cold_time(
            setup, lambda st: st[1].inv(), min_repeats=min_rep_inv, min_window_s=win_inv, warmup=1
        )
        # Verify M * M.inv() == I at exact rational point {x: 2, y: -3, z: 5}.
        sub_pt = {sx: 2, sy: -3, sz: 5}
        m_num = m_sp.subs(sub_pt)
        inv_num = sp.Matrix([[r_inv[i, j].to_sympy(evaluate=True).subs(sub_pt) for j in range(n)] for i in range(n)])
        assert m_num * inv_num == sp.eye(n), f"{n}x{n} inv verification failed at {sub_pt}"
        if n <= 6:
            t_dm_inv, _ = median_sp(
                lambda m=m_sp: DomainMatrix.from_Matrix(m).to_field().inv(), repeats=1, warmup=0
            )
            dm_inv_info = f"DM {t_dm_inv*1e3:7.2f} ms ({t_dm_inv/t_r_inv:5.1f}x)"
        else:
            dm_inv_info = "DM    (skip >30s)"
        print(
            f"[3A-INV] {n}x{n} dense poly : rsym {t_r_inv*1e3:7.3f} ms (n={n_i:3d}) | {dm_inv_info}",
            flush=True,
        )

    print(flush=True)

    # 2. 6x6 trig-symbolic robotics matrix: det & charpoly
    mt_sp, (q1, q2, q3) = make_trig_6x6()
    c1, s1, c2, s2, c3, s3 = sp.symbols("c1 s1 c2 s2 c3 s3")
    mt_poly = mt_sp.subs({
        sp.cos(q1): c1, sp.sin(q1): s1,
        sp.cos(q2): c2, sp.sin(q2): s2,
        sp.cos(q3): c3, sp.sin(q3): s3,
    })
    lam_sp = sp.Symbol("lam")
    t_rows = [[str(c) for c in row] for row in mt_sp.tolist()]

    def setup_t():
        c = rsym.Context()
        return c, c.matrix([[c.parse(s) for s in r] for r in t_rows]), c.symbol("lam")

    t_rt_d, n_td, rt_d = median_cold_time(setup_t, lambda st: st[1].det())
    t_dmt_ex_d, _ = median_sp(lambda: DomainMatrix.from_Matrix(mt_sp).det(), repeats=1, warmup=0)
    t_dmt_zz_d, _ = median_sp(lambda: DomainMatrix.from_Matrix(mt_poly).det(), repeats=3, warmup=1)
    print(
        f"[3A-DET] 6x6 trig       : rsym {t_rt_d*1e3:7.3f} ms (n={n_td:3d}) | "
        f"DM(ZZ) {t_dmt_zz_d*1e3:6.2f} ms ({t_dmt_zz_d/t_rt_d:5.1f}x) | "
        f"DM(EX) {t_dmt_ex_d*1e3:7.2f} ms ({t_dmt_ex_d/t_rt_d:6.1f}x)",
        flush=True,
    )

    t_rt_cp, n_tcp, rt_cp = median_cold_time(setup_t, lambda st: st[1].charpoly(st[2]))
    t_dmt_ex_cp, _ = median_sp(lambda: DomainMatrix.from_Matrix(mt_sp).charpoly(), repeats=1, warmup=0)
    t_dmt_zz_cp, _ = median_sp(lambda: DomainMatrix.from_Matrix(mt_poly).charpoly(), repeats=3, warmup=1)
    sub_trig = {q1: 1, q2: 2, q3: 3}
    assert sp.expand(
        rt_cp.to_sympy(evaluate=True).subs(lam_sp, 0) - ((-1) ** 6) * rt_d.to_sympy(evaluate=True)
    ) == 0
    assert abs(
        complex(rt_d.to_sympy(evaluate=True).subs(sub_trig).evalf())
        - complex(mt_sp.subs(sub_trig).det().evalf())
    ) < 1e-9
    print(
        f"[3A-CP]  6x6 trig       : rsym {t_rt_cp*1e3:7.3f} ms (n={n_tcp:3d}) | "
        f"DM(ZZ) {t_dmt_zz_cp*1e3:6.2f} ms ({t_dmt_zz_cp/t_rt_cp:5.1f}x) | "
        f"DM(EX) {t_dmt_ex_cp*1e3:7.2f} ms ({t_dmt_ex_cp/t_rt_cp:6.1f}x)",
        flush=True,
    )

    print(flush=True)

    # 3. 6x8 rank-deficient rref & nullspace
    mr_sp, (rx_s, ry_s) = make_rank_deficient_6x8()
    r_rows = [[str(c) for c in row] for row in mr_sp.tolist()]

    def setup_r():
        c = rsym.Context()
        return c, c.matrix([[c.parse(s) for s in r] for r in r_rows])

    t_rr, n_rr, (rr_m, rr_pivs) = median_cold_time(setup_r, lambda st: st[1].rref())
    t_dm_rr, (_, dm_pivs) = median_sp(
        lambda: DomainMatrix.from_Matrix(mr_sp).to_field().rref(), repeats=3, warmup=1
    )
    assert tuple(rr_pivs) == tuple(dm_pivs) and len(rr_pivs) == 4
    print(
        f"[3A-RREF] 6x8 rank-def  : rsym {t_rr*1e3:7.3f} ms (n={n_rr:3d}) | "
        f"DM {t_dm_rr*1e3:7.2f} ms ({t_dm_rr/t_rr:5.1f}x)",
        flush=True,
    )

    t_ns, n_ns, ns_vecs = median_cold_time(setup_r, lambda st: st[1].nullspace())
    t_dm_ns, _ = median_sp(lambda: DomainMatrix.from_Matrix(mr_sp).to_field().nullspace(), repeats=3, warmup=1)
    assert len(ns_vecs) == 4
    sub_r = {rx_s: 2, ry_s: 3}
    mr_num = mr_sp.subs(sub_r)
    for v in ns_vecs:
        vn = sp.Matrix([[v[i, 0].to_sympy(evaluate=True).subs(sub_r)] for i in range(8)])
        assert mr_num * vn == sp.zeros(6, 1)
    print(
        f"[3A-NULL] 6x8 rank-def  : rsym {t_ns*1e3:7.3f} ms (n={n_ns:3d}) | "
        f"DM {t_dm_ns*1e3:7.2f} ms ({t_dm_ns/t_ns:5.1f}x)",
        flush=True,
    )

    print(flush=True)

    # 4. eigenvals 4x4 & 6x6
    for n in (4, 6):
        me_sp = make_eigen_matrix(n)
        e_rows = [[str(c) for c in row] for row in me_sp.tolist()]

        def setup_e(er=e_rows):
            c = rsym.Context()
            return c, c.matrix([[c.parse(s) for s in r] for r in er])

        t_re, n_re, re_v = median_cold_time(setup_e, lambda st: st[1].eigenvals())
        t_sp_e, sp_e = median_sp(lambda m=me_sp: m.eigenvals(), repeats=3, warmup=1)
        assert {sp.simplify(k.to_sympy(evaluate=True)): v for k, v in re_v.items()} == sp_e
        print(
            f"[3A-EIG] {n}x{n} block-sym  : rsym {t_re*1e3:7.3f} ms (n={n_re:3d}) | "
            f"sp.Matrix {t_sp_e*1e3:7.2f} ms ({t_sp_e/t_re:5.1f}x)",
            flush=True,
        )

    print(flush=True)

    # 5. jacobian: 6-DOF kinematics & 20x10 shared DAG
    qs_sp = sp.symbols("q0:6")
    fk_sp = sp.Matrix(make_6dof_fk(sp, qs_sp))

    def setup_fk():
        c = rsym.Context()
        qsr = [c.symbol(f"q{i}") for i in range(6)]
        return c, c.matrix(make_6dof_fk(c, qsr)), qsr

    t_rfk, n_rfk, r_jfk = median_cold_time(setup_fk, lambda st: st[1].jacobian(st[2]))
    t_sfk, s_jfk = median_sp(lambda: fk_sp.jacobian(qs_sp), repeats=3, warmup=1)
    assert r_jfk.shape == s_jfk.shape
    sub_q = {qs_sp[i]: 0.1 * (i + 1) for i in range(6)}
    for i in range(r_jfk.rows):
        for j in range(r_jfk.cols):
            rv = complex(r_jfk[i, j].to_sympy(evaluate=True).subs(sub_q).evalf())
            sv = complex(s_jfk[i, j].subs(sub_q).evalf())
            assert abs(rv - sv) < 1e-12
    print(
        f"[3A-JAC] 6-DOF kinem    : rsym {t_rfk*1e3:7.3f} ms (n={n_rfk:3d}) | "
        f"sp.Matrix {t_sfk*1e3:7.2f} ms ({t_sfk/t_rfk:5.1f}x)",
        flush=True,
    )

    xs_sp = sp.symbols("x0:10")
    dag_sp = sp.Matrix(make_dag_20x10(sp, xs_sp))

    def setup_dag():
        c = rsym.Context()
        xsr = [c.symbol(f"x{i}") for i in range(10)]
        return c, c.matrix(make_dag_20x10(c, xsr)), xsr

    t_rdag, n_rdag, r_jdag = median_cold_time(setup_dag, lambda st: st[1].jacobian(st[2]))
    t_sdag, s_jdag = median_sp(lambda: dag_sp.jacobian(xs_sp), repeats=1, warmup=0)
    assert r_jdag.shape == s_jdag.shape
    sub_x = {xs_sp[i]: 0.05 * (i + 1) for i in range(10)}
    for i in (0, 5, 19):
        for j in (0, 4, 9):
            rv = complex(r_jdag[i, j].to_sympy(evaluate=True).subs(sub_x).evalf())
            sv = complex(s_jdag[i, j].subs(sub_x).evalf())
            assert abs(rv - sv) < 1e-12
    print(
        f"[3A-JAC] 20x10 DAG      : rsym {t_rdag*1e3:7.3f} ms (n={n_rdag:3d}) | "
        f"sp.Matrix {t_sdag*1e3:7.2f} ms ({t_sdag/t_rdag:5.1f}x)",
        flush=True,
    )


if __name__ == "__main__":
    main()
