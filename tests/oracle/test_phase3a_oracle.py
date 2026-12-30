"""Phase 3A Strict Oracle Tests: Domain-Backed Symbolic Matrices (`rsym.Matrix`, `SparseMatrix`).

Tests algebraic invariants and exact agreement against SymPy 1.14:
- `det`, `inv` (`M * M.inv() == I` via `cancel`), `rref`, `rank`, `nullspace`, `columnspace`, `lu_solve`
- `charpoly` (Berkowitz), `eigenvals`, `eigenvects` (including complex `±I`, radical `sqrt(d)`, cubic `NotImplementedError`)
- Hidden zero pivot `(x+1)^2 - x^2 - 2*x - 1`
- Robotics DH / trig rotation matrix & `jacobian` / `hessian`
- `SparseMatrix` CSR ops
- `Expr` fallback (`Float64`, complex `I`)
- `Matrix` + `ctx.gc()` torture test
- 150+ Hypothesis random rational & symbolic matrices
"""

from __future__ import annotations

import os
import pytest
import rsym
import sympy as sp
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sympy.polys.matrices import DomainMatrix


def _assert_mat_cancel_eq(r_mat: rsym.Matrix, sp_mat: sp.Matrix):
    assert r_mat.shape == sp_mat.shape, f"shape mismatch: {r_mat.shape} vs {sp_mat.shape}"
    for i in range(r_mat.rows):
        for j in range(r_mat.cols):
            r_sym = r_mat[i, j].to_sympy(evaluate=True)
            if r_sym == sp_mat[i, j]:
                continue
            diff = r_sym - sp_mat[i, j]
            assert sp.cancel(diff) == 0, (
                f"entry ({i},{j}) mismatch:\n  rsym:  {r_mat[i, j]}\n  sympy: {sp_mat[i, j]}"
            )


def _assert_mat_zero(r_mat: rsym.Matrix):
    for i in range(r_mat.rows):
        for j in range(r_mat.cols):
            assert sp.simplify(r_mat[i, j].to_sympy(evaluate=True)) == 0, (
                f"expected 0 at ({i},{j}), got {r_mat[i, j]}"
            )


def test_hidden_zero_pivot_singular_and_inconsistent():
    sx, sy = sp.symbols("x y")
    ctx = rsym.Context()
    rx, ry = ctx.symbol("x"), ctx.symbol("y")

    # Hidden zero pivot: (x+1)^2 - (x^2 + 2*x + 1) == 0
    m = ctx.matrix([[(rx + 1) ** 2 - (rx**2 + 2 * rx + 1), rx], [1, rx + 1]])
    assert sp.expand(m.det().to_sympy(evaluate=True) - (-sx)) == 0
    r_m, pivs = m.rref()
    assert tuple(pivs) == (0, 1)
    _assert_mat_cancel_eq(r_m, sp.eye(2))
    inv_m = m.inv()
    _assert_mat_cancel_eq(m * inv_m, sp.eye(2))

    # Singular matrix: inv() raises ValueError, rank < n
    sing = ctx.matrix([[rx, rx + 1, rx + 2], [rx + 3, rx + 4, rx + 5], [rx + 6, rx + 7, rx + 8]])
    assert sp.expand(sing.det().to_sympy(evaluate=True)) == 0
    assert sing.rank() == 2
    with pytest.raises(ValueError):
        sing.inv()

    # Inconsistent system raises ValueError
    a_inc = ctx.matrix([[1, 1], [1, 1]])
    b_inc = ctx.matrix([[1], [2]])
    with pytest.raises(ValueError):
        a_inc.lu_solve(b_inc)

    # det(A*B) == det(A)*det(B)
    a = ctx.matrix([[rx + 1, ry], [2, rx - ry]])
    b = ctx.matrix([[rx, 3], [ry + 1, 2 * rx]])
    d_ab = (a * b).det().to_sympy(evaluate=True)
    d_prod = (a.det() * b.det()).to_sympy(evaluate=True)
    assert sp.expand(d_ab - d_prod) == 0

    # Indexing / slicing / hstack / vstack / trace / diag / eye / zeros / ones
    assert m[0, 1] == rx
    assert m[-1, -1] == rx + 1
    assert m[:, 0].shape == (2, 1)
    assert m[0, :].shape == (1, 2)
    assert sp.expand(m.trace().to_sympy(evaluate=True) - (sx + 1)) == 0
    assert m.hstack(ctx.eye(2)).shape == (2, 4)
    assert m.vstack(ctx.zeros(2, 2)).shape == (4, 2)
    assert ctx.diag([rx, ry]).det() == rx * ry
    assert ctx.ones(2, 3).shape == (2, 3)


def test_rank_deficient_rref_nullspace_columnspace():
    sx, sy = sp.symbols("x y")
    ctx = rsym.Context()
    rx, ry = ctx.symbol("x"), ctx.symbol("y")

    m_sp = sp.Matrix([[sx, sx * sy, 1, 0], [2 * sx, 2 * sx * sy, 2, 0], [0, 0, sy, sy + 1]])
    m_r = ctx.matrix(m_sp)
    r_rref, r_pivs = m_r.rref()
    s_rref, s_pivs = m_sp.rref()
    assert tuple(r_pivs) == s_pivs
    _assert_mat_cancel_eq(r_rref, s_rref)
    assert m_r.rank() == m_sp.rank()

    ns = m_r.nullspace()
    assert len(ns) == m_r.cols - m_r.rank()
    for v in ns:
        _assert_mat_zero(m_r * v)

    cs = m_r.columnspace()
    assert len(cs) == m_r.rank()
    for c_r, c_s in zip(cs, m_sp.columnspace()):
        _assert_mat_cancel_eq(c_r, c_s)


def test_charpoly_eigenvals_eigenvects_and_cubic_error():
    slam = sp.Symbol("lam")
    ctx = rsym.Context()
    lam = ctx.symbol("lam")

    # 1. Symmetric rational with repeated eigenvalue
    m1_sp = sp.Matrix([[2, 1, 1], [1, 2, 1], [1, 1, 2]])
    m1_r = ctx.matrix(m1_sp)
    cp1 = m1_r.charpoly(lam).to_sympy(evaluate=True)
    assert sp.expand(cp1 - m1_sp.charpoly(slam).as_expr()) == 0
    assert sp.expand(cp1.subs(slam, 0) - ((-1) ** 3) * m1_sp.det()) == 0
    ev1 = {k.to_sympy(evaluate=True): v for k, v in m1_r.eigenvals().items()}
    assert ev1 == m1_sp.eigenvals()
    for val, mult, vecs in m1_r.eigenvects():
        assert len(vecs) == mult
        for v in vecs:
            _assert_mat_zero(m1_r * v - val * v)

    # 2. Complex eigenvalues (±I)
    m2_r = ctx.matrix([[0, -1], [1, 0]])
    ev2 = {k.to_sympy(evaluate=True): v for k, v in m2_r.eigenvals().items()}
    assert ev2 == {-sp.I: 1, sp.I: 1}
    for val, mult, vecs in m2_r.eigenvects():
        assert len(vecs) == mult
        for v in vecs:
            _assert_mat_zero(m2_r * v - val * v)

    # 3. Irrational quadratic eigenvalues (sqrt(5))
    m3_sp = sp.Matrix([[1, 1], [1, 2]])
    m3_r = ctx.matrix(m3_sp)
    for val, mult, vecs in m3_r.eigenvects():
        assert len(vecs) == mult
        for v in vecs:
            _assert_mat_zero(m3_r * v - val * v)

    # 4. Symbolic 2x2 matrix with parameter
    x = ctx.symbol("x")
    m4_r = ctx.matrix([[x, 1], [0, x + 2]])
    ev4 = {sp.expand(k.to_sympy(evaluate=True)): v for k, v in m4_r.eigenvals().items()}
    assert ev4 == {sp.Symbol("x"): 1, sp.Symbol("x") + 2: 1}
    for val, mult, vecs in m4_r.eigenvects():
        assert len(vecs) == mult
        for v in vecs:
            _assert_mat_zero(m4_r * v - val * v)

    # 5. General parametric 2x2 matrix [[a, b], [c, d]]
    sa, sb, sc, sd = sp.symbols("a b c d")
    ra, rb, rc, rd = ctx.symbol("a"), ctx.symbol("b"), ctx.symbol("c"), ctx.symbol("d")
    mp_r = ctx.matrix([[ra, rb], [rc, rd]])
    mp_s = sp.Matrix([[sa, sb], [sc, sd]])
    ev_p_r = [(k.to_sympy(evaluate=True), v) for k, v in mp_r.eigenvals().items()]
    ev_p_s = list(mp_s.eigenvals().items())
    assert len(ev_p_r) == len(ev_p_s) == 2
    used = set()
    for rk, rv in ev_p_r:
        matched = False
        for idx, (sk, sv) in enumerate(ev_p_s):
            if idx not in used and rv == sv and sp.expand(rk - sk) == 0:
                used.add(idx)
                matched = True
                break
        assert matched, f"parametric eigenvalue {rk} (mult {rv}) did not match SymPy {ev_p_s}"

    # 6. Irreducible cubic companion matrix (x^3 - 2) -> NotImplementedError
    cubic = ctx.matrix([[0, 0, 2], [1, 0, 0], [0, 1, 0]])
    with pytest.raises(NotImplementedError):
        cubic.eigenvals()


def test_trig_kinematics_jacobian_and_hessian():
    q1, q2, q3 = sp.symbols("q1 q2 q3")
    ctx = rsym.Context()
    rq1, rq2, rq3 = ctx.symbol("q1"), ctx.symbol("q2"), ctx.symbol("q3")

    # 3D Rotation matrix Rz(q1) * Ry(q2)
    c1, s1 = ctx.cos(rq1), ctx.sin(rq1)
    c2, s2 = ctx.cos(rq2), ctx.sin(rq2)
    rz = ctx.matrix([[c1, -s1, 0], [s1, c1, 0], [0, 0, 1]])
    ry = ctx.matrix([[c2, 0, s2], [0, 1, 0], [-s2, 0, c2]])
    rot = rz * ry
    assert sp.trigsimp(rot.det().to_sympy(evaluate=True)) == 1
    _assert_mat_zero(rot * rot.T - ctx.eye(3))

    # 3-DOF planar manipulator forward kinematics Jacobian
    l1, l2, l3 = 2, 3, 1
    fk_r = ctx.matrix([
        [l1 * ctx.cos(rq1) + l2 * ctx.cos(rq1 + rq2) + l3 * ctx.cos(rq1 + rq2 + rq3)],
        [l1 * ctx.sin(rq1) + l2 * ctx.sin(rq1 + rq2) + l3 * ctx.sin(rq1 + rq2 + rq3)],
    ])
    fk_s = sp.Matrix([
        [l1 * sp.cos(q1) + l2 * sp.cos(q1 + q2) + l3 * sp.cos(q1 + q2 + q3)],
        [l1 * sp.sin(q1) + l2 * sp.sin(q1 + q2) + l3 * sp.sin(q1 + q2 + q3)],
    ])
    jac_r = fk_r.jacobian([rq1, rq2, rq3])
    jac_s = fk_s.jacobian([q1, q2, q3])
    _assert_mat_cancel_eq(jac_r, jac_s)

    # Hessian
    f_r = rq1**3 + rq1 * ctx.sin(rq2) + rq2**2 * rq3
    f_s = q1**3 + q1 * sp.sin(q2) + q2**2 * q3
    _assert_mat_cancel_eq(ctx.hessian(f_r, [rq1, rq2, rq3]), sp.hessian(f_s, [q1, q2, q3]))


def test_sparse_matrix_and_expr_fallbacks():
    sx, sy = sp.symbols("x y")
    ctx = rsym.Context()
    rx, ry = ctx.symbol("x"), ctx.symbol("y")

    s = rsym.SparseMatrix(3, 3, [(0, 0, rx), (0, 2, 1), (1, 1, ry), (2, 2, 2), (0, 2, -1)])
    assert s.nnz == 3
    assert s[0, 2] == ctx.int(0) or str(s[0, 2]) == "0"
    d = s.to_dense()
    assert sp.expand(s.det().to_sympy(evaluate=True) - 2 * sx * sy) == 0
    assert sp.expand((s * s.T).det().to_sympy(evaluate=True) - 4 * sx**2 * sy**2) == 0
    assert sp.expand(((s @ s.T).det()).to_sympy(evaluate=True) - 4 * sx**2 * sy**2) == 0
    _assert_mat_cancel_eq((rx * s).to_dense(), (s * rx).to_dense().to_sympy())
    _assert_mat_cancel_eq((-s).to_dense(), (-1 * s).to_dense().to_sympy())
    _assert_mat_cancel_eq(d * s.inv(), sp.eye(3))
    rhs = ctx.matrix([[1], [2], [4]])
    _assert_mat_cancel_eq(d * s.lu_solve(rhs), rhs.to_sympy())

    # Float64 fallback
    mf = ctx.matrix([[1.5, 2.0], [3.0, 5.0]])
    assert abs(float(mf.det().to_sympy()) - 1.5) < 1e-12
    assert mf.rank() == 2

    # Complex I fallback
    ci = ctx.const_i()
    mi = ctx.matrix([[1 + ci, 2], [0, 1 - ci]])
    assert sp.expand(mi.det().to_sympy(evaluate=True) - 2) == 0
    _assert_mat_zero(mi * mi.inv() - ctx.eye(2))


def test_matrix_gc_torture_no_root_leak():
    ctx = rsym.Context()
    x, y = ctx.symbol("x"), ctx.symbol("y")
    live_m = ctx.matrix([[x + y, x**2], [1, y - x]])
    live_s = live_m.to_sparse()
    expected_det = sp.expand(live_m.det().to_sympy(evaluate=True))

    ctx.gc()
    nodes_base = ctx.node_count()

    for k in range(100):
        tmp = ctx.matrix([[(x + k) ** 3, (y - k) ** 2], [x * y + k, (x + y + k) ** 2]])
        tmp.det()
        del tmp
    ctx.gc()
    nodes_after = ctx.node_count()
    assert nodes_after == nodes_base
    assert sp.expand(live_m.det().to_sympy(evaluate=True) - expected_det) == 0
    assert sp.expand(live_s.det().to_sympy(evaluate=True) - expected_det) == 0


_rat_entry = st.tuples(st.integers(-4, 4), st.integers(1, 3)).map(lambda t: (t[0], t[1]))
_sym_entry = st.tuples(st.integers(-3, 3), st.integers(-2, 2), st.integers(-2, 2))


_ENV_FUZZ_3A = os.environ.get("RSYM_FUZZ_EXAMPLES")
_FUZZ_3A_RAT = max(90, int(_ENV_FUZZ_3A) // 4) if _ENV_FUZZ_3A else 6
_FUZZ_3A_SYM = max(70, int(_ENV_FUZZ_3A) // 5) if _ENV_FUZZ_3A else 4


@settings(max_examples=_FUZZ_3A_RAT, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    n=st.integers(2, 4),
    entries=st.lists(_rat_entry, min_size=16, max_size=16),
)
def test_fuzz_rational_matrices(n, entries):
    ctx = rsym.Context()
    rows_r = []
    rows_s = []
    for i in range(n):
        rr, rs = [], []
        for j in range(n):
            p, q = entries[i * n + j]
            rr.append(ctx.rat(p, q))
            rs.append(sp.Rational(p, q))
        rows_r.append(rr)
        rows_s.append(rs)

    mr = ctx.matrix(rows_r)
    ms = sp.Matrix(rows_s)

    assert mr.det().to_sympy(evaluate=True) == ms.det()
    assert mr.rank() == ms.rank()
    rr_m, rr_p = mr.rref()
    sr_m, sr_p = ms.rref()
    assert tuple(rr_p) == sr_p
    _assert_mat_cancel_eq(rr_m, sr_m)

    ns = mr.nullspace()
    assert len(ns) == n - mr.rank()
    for v in ns:
        _assert_mat_zero(mr * v)

    slam = sp.Symbol("lam")
    cp = mr.charpoly(ctx.symbol("lam")).to_sympy(evaluate=True)
    assert sp.expand(cp - ms.charpoly(slam).as_expr()) == 0

    if ms.det() != 0:
        inv_r = mr.inv()
        _assert_mat_cancel_eq(mr * inv_r, sp.eye(n))
        rhs = ctx.matrix([[i + 1] for i in range(n)])
        sol = mr.lu_solve(rhs)
        _assert_mat_cancel_eq(mr * sol, rhs.to_sympy())


@settings(max_examples=_FUZZ_3A_SYM, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    n=st.integers(2, 3),
    entries=st.lists(_sym_entry, min_size=9, max_size=9),
)
def test_fuzz_symbolic_matrices(n, entries):
    sx, sy = sp.symbols("x y")
    ctx = rsym.Context()
    rx, ry = ctx.symbol("x"), ctx.symbol("y")
    rows_r, rows_s = [], []
    for i in range(n):
        rr, rs = [], []
        for j in range(n):
            c0, cx, cy = entries[i * n + j]
            rr.append(ctx.int(c0) + ctx.int(cx) * rx + ctx.int(cy) * ry)
            rs.append(sp.Integer(c0) + sp.Integer(cx) * sx + sp.Integer(cy) * sy)
        rows_r.append(rr)
        rows_s.append(rs)

    mr = ctx.matrix(rows_r)
    ms = sp.Matrix(rows_s)

    assert sp.expand(mr.det().to_sympy(evaluate=True) - ms.det()) == 0
    assert mr.rank() == ms.rank()
    rr_m, rr_p = mr.rref()
    sr_dm, sr_p = DomainMatrix.from_Matrix(ms).to_field().rref()
    sr_m = sr_dm.to_Matrix()
    assert tuple(rr_p) == tuple(sr_p)
    _assert_mat_cancel_eq(rr_m, sr_m)

    if sp.expand(ms.det()) != 0:
        _assert_mat_cancel_eq(mr * mr.inv(), sp.eye(n))

    slam = sp.Symbol("lam")
    cp = mr.charpoly(ctx.symbol("lam")).to_sympy(evaluate=True)
    assert sp.expand(cp - ms.charpoly(slam).as_expr()) == 0
