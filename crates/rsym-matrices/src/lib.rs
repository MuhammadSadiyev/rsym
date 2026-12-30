//! Domain-backed symbolic matrix engine for `rsym` (Phase 3A).
//!
//! Architecture:
//! - `DenseMatrix` (row-major flat `Vec<ExprId>`) and `SparseMatrix` (CSR sorted-row).
//! - `DomainLift`: clears per-row common denominators and lifts rational + transcendental
//!   entries (`sin(q)`, `cos(q)`, `exp(x)`, ...) into exact `IBig` or `PolyZZ` matrices.
//!   Note: transcendental/trig atoms (`sin(x)`, `cos(x)`, ...) are treated as algebraically
//!   independent polynomial generators inside `DomainLift` (identities like
//!   `sin(x)**2 + cos(x)**2 - 1 == 0` are not reduced until Phase 3C `trigsimp`).
//! - Fraction-free Bareiss (`det`, `rank`, `rref`, `inv`, `nullspace`, `lu_solve`).
//! - Division-free Berkowitz (`charpoly`).
//! - Safe `Expr` fallback for `Const(I)`, radicals, and `Float64`.
//! - Exact `eigenvals`/`eigenvects` (deg 1 & 2 factors; `NotImplemented` for irreducible deg >= 3).
//! - Shared-DAG `jacobian` and symmetric `hessian` via `Arena::diff_many`.

pub mod bareiss;
pub mod berkowitz;
pub mod calculus;
pub mod dense;
pub mod domain;
pub mod eigen;
pub mod error;
pub mod expr_fallback;
pub mod ring;
pub mod sparse;

pub use calculus::{hessian, jacobian};
pub use dense::DenseMatrix;
pub use domain::{LiftedMatrix, RingQuot, charpoly_coeffs_to_expr, collect_domain_gens, try_lift_matrix};
pub use eigen::{eigenvals, eigenvects};
pub use error::MatrixError;
pub use sparse::SparseMatrix;

use rsym_core::{Arena, ExprId};

/// Exact determinant using `DomainLift` + Bareiss (with safe `Expr` fallback).
pub fn det(arena: &mut Arena, mat: &DenseMatrix) -> Result<ExprId, MatrixError> {
    if mat.rows != mat.cols {
        return Err(MatrixError::NotSquare {
            rows: mat.rows,
            cols: mat.cols,
        });
    }
    if let Some(lifted) = try_lift_matrix(arena, mat.rows, mat.cols, &mat.data, &[]) {
        let rq = lifted.det()?;
        let gens = lifted.gens().to_vec();
        return rq.into_expr(arena, &gens);
    }
    expr_fallback::expr_det(arena, mat)
}

/// Exact matrix rank using `DomainLift` + forward Bareiss (with safe `Expr` fallback).
pub fn rank(arena: &mut Arena, mat: &DenseMatrix) -> Result<usize, MatrixError> {
    if let Some(lifted) = try_lift_matrix(arena, mat.rows, mat.cols, &mat.data, &[]) {
        return Ok(lifted.rank());
    }
    let (_, pivots) = expr_fallback::expr_rref(arena, mat, mat.cols)?;
    Ok(pivots.len())
}

/// Reduced row echelon form `(R, pivot_cols)`.
pub fn rref(
    arena: &mut Arena,
    mat: &DenseMatrix,
) -> Result<(DenseMatrix, Vec<usize>), MatrixError> {
    if let Some(lifted) = try_lift_matrix(arena, mat.rows, mat.cols, &mat.data, &[]) {
        let (rows, cols, rqs, pivots) = lifted.rref();
        let gens = lifted.gens().to_vec();
        let mut data = Vec::with_capacity(rqs.len());
        for rq in rqs {
            data.push(rq.into_expr(arena, &gens)?);
        }
        return Ok((DenseMatrix { rows, cols, data }, pivots));
    }
    expr_fallback::expr_rref(arena, mat, mat.cols)
}

/// Exact matrix inverse (`Err(MatrixError::SingularMatrix)` if singular).
pub fn inv(arena: &mut Arena, mat: &DenseMatrix) -> Result<DenseMatrix, MatrixError> {
    if mat.rows != mat.cols {
        return Err(MatrixError::NotSquare {
            rows: mat.rows,
            cols: mat.cols,
        });
    }
    if let Some(lifted) = try_lift_matrix(arena, mat.rows, mat.cols, &mat.data, &[]) {
        let (n, rqs) = lifted.inv()?;
        let gens = lifted.gens().to_vec();
        let mut data = Vec::with_capacity(rqs.len());
        for rq in rqs {
            data.push(rq.into_expr(arena, &gens)?);
        }
        return Ok(DenseMatrix {
            rows: n,
            cols: n,
            data,
        });
    }
    expr_fallback::expr_inv(arena, mat)
}

/// Basis vectors for the right nullspace `{v : M * v = 0}`.
pub fn nullspace(arena: &mut Arena, mat: &DenseMatrix) -> Result<Vec<DenseMatrix>, MatrixError> {
    if let Some(lifted) = try_lift_matrix(arena, mat.rows, mat.cols, &mat.data, &[]) {
        let vecs = lifted.nullspace();
        let gens = lifted.gens().to_vec();
        let mut out = Vec::with_capacity(vecs.len());
        for v in vecs {
            let mut data = Vec::with_capacity(v.len());
            for rq in v {
                data.push(rq.into_expr(arena, &gens)?);
            }
            out.push(DenseMatrix {
                rows: mat.cols,
                cols: 1,
                data,
            });
        }
        return Ok(out);
    }
    expr_fallback::expr_nullspace(arena, mat)
}

/// Basis vectors for the column space (pivot columns of `mat`).
pub fn columnspace(arena: &mut Arena, mat: &DenseMatrix) -> Result<Vec<DenseMatrix>, MatrixError> {
    let (_, pivots) = rref(arena, mat)?;
    let mut out = Vec::with_capacity(pivots.len());
    for col in pivots {
        out.push(DenseMatrix {
            rows: mat.rows,
            cols: 1,
            data: mat.col(col)?,
        });
    }
    Ok(out)
}

/// Solves `mat * X = rhs` exactly (`Err(SingularMatrix)` or `Err(IncompatibleSystem)`).
pub fn lu_solve(
    arena: &mut Arena,
    mat: &DenseMatrix,
    rhs: &DenseMatrix,
) -> Result<DenseMatrix, MatrixError> {
    if mat.rows != rhs.rows {
        return Err(MatrixError::ShapeMismatch {
            expected: format!("{} rows", mat.rows),
            got: format!("{} rows", rhs.rows),
        });
    }
    let aug = mat.hstack(rhs)?;
    if let Some(lifted) = try_lift_matrix(arena, aug.rows, aug.cols, &aug.data, &[]) {
        let (rows, cols, rqs) = lifted.solve_augmented(mat.cols)?;
        let gens = lifted.gens().to_vec();
        let mut data = Vec::with_capacity(rqs.len());
        for rq in rqs {
            data.push(rq.into_expr(arena, &gens)?);
        }
        return Ok(DenseMatrix { rows, cols, data });
    }
    expr_fallback::expr_lu_solve(arena, mat, rhs)
}

/// Characteristic polynomial `det(var * I - mat)` via division-free Berkowitz.
pub fn charpoly(
    arena: &mut Arena,
    mat: &DenseMatrix,
    var: ExprId,
) -> Result<ExprId, MatrixError> {
    if mat.rows != mat.cols {
        return Err(MatrixError::NotSquare {
            rows: mat.rows,
            cols: mat.cols,
        });
    }
    if let Some(lifted) = try_lift_matrix(arena, mat.rows, mat.cols, &mat.data, &[]) {
        let coeffs = lifted.charpoly_coeffs()?;
        let gens = lifted.gens().to_vec();
        return charpoly_coeffs_to_expr(arena, coeffs, &gens, var);
    }
    expr_fallback::expr_charpoly(arena, mat, var)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsym_core::{AssumptionBits, parser};
    use rsym_polys::expand;

    fn pm(arena: &mut Arena, rows: &[&[&str]]) -> DenseMatrix {
        let mut out = Vec::with_capacity(rows.len());
        for r in rows {
            let mut row = Vec::with_capacity(r.len());
            for s in *r {
                row.push(parser::parse_expr(arena, s).unwrap());
            }
            out.push(row);
        }
        DenseMatrix::from_rows(out).unwrap()
    }

    #[test]
    fn bareiss_and_hidden_zero_pivot() {
        let mut arena = Arena::new();
        // Hidden zero: (x+1)^2 - x^2 - 2*x - 1 == 0
        let m = pm(
            &mut arena,
            &[&["(x+1)**2 - x**2 - 2*x - 1", "x"], &["1", "x + 1"]],
        );
        let d = det(&mut arena, &m).unwrap();
        let expected = parser::parse_expr(&mut arena, "-x").unwrap();
        assert_eq!(d, expected);

        let inv_m = inv(&mut arena, &m).unwrap();
        let prod = m.matmul(&mut arena, &inv_m).unwrap();
        let eye = DenseMatrix::eye(&mut arena, 2).unwrap();
        for i in 0..4 {
            let diff = arena.sub(prod.data[i], eye.data[i]).unwrap();
            let c = rsym_polys::expr_cancel(&mut arena, diff).unwrap();
            assert_eq!(c, arena.intern_int(0).unwrap());
        }
    }

    #[test]
    fn eigen_complex_radical_and_cubic_error() {
        let mut arena = Arena::new();
        let rot90 = pm(&mut arena, &[&["0", "-1"], &["1", "0"]]);
        let evs = eigenvals(&mut arena, &rot90).unwrap();
        assert_eq!(evs.len(), 2);
        let evec = eigenvects(&mut arena, &rot90).unwrap();
        for (val, mult, basis) in evec {
            assert_eq!(mult, 1);
            assert_eq!(basis.len(), 1);
            let mv = rot90.matmul(&mut arena, &basis[0]).unwrap();
            let lv = basis[0].scale(&mut arena, val).unwrap();
            for i in 0..2 {
                let diff = arena.sub(mv.data[i], lv.data[i]).unwrap();
                assert_eq!(expand(&mut arena, diff).unwrap(), arena.intern_int(0).unwrap());
            }
        }

        // Companion matrix of x^3 - 2 (irreducible cubic -> NotImplemented)
        let cubic = pm(
            &mut arena,
            &[&["0", "0", "2"], &["1", "0", "0"], &["0", "1", "0"]],
        );
        assert!(matches!(
            eigenvals(&mut arena, &cubic),
            Err(MatrixError::NotImplemented(_))
        ));
    }

    #[test]
    fn sparse_csr_and_calculus() {
        let mut arena = Arena::new();
        let m = pm(&mut arena, &[&["x", "0", "1"], &["0", "y", "0"], &["0", "0", "2"]]);
        let sp = m.to_sparse(&arena);
        assert_eq!(sp.nnz(), 4);
        assert_eq!(sp.to_dense(&mut arena).unwrap(), m);
        let sp_t = sp.transpose();
        assert_eq!(sp_t.to_dense(&mut arena).unwrap(), m.transpose());

        let x = arena.intern_symbol("x", AssumptionBits::default_symbol()).unwrap();
        let y = arena.intern_symbol("y", AssumptionBits::default_symbol()).unwrap();
        let f = parser::parse_expr(&mut arena, "x**3 + x*y + y**2").unwrap();
        let h = hessian(&mut arena, f, &[x, y]).unwrap();
        assert_eq!(h.data[0], parser::parse_expr(&mut arena, "6*x").unwrap());
        assert_eq!(h.data[1], arena.intern_int(1).unwrap());
        assert_eq!(h.data[2], arena.intern_int(1).unwrap());
        assert_eq!(h.data[3], arena.intern_int(2).unwrap());

        let v = DenseMatrix::new(2, 1, vec![parser::parse_expr(&mut arena, "x*y").unwrap(), f]).unwrap();
        let j = jacobian(&mut arena, &v, &[x, y]).unwrap();
        assert_eq!(j.shape(), (2, 2));
        assert_eq!(j.data[0], y);
        assert_eq!(j.data[1], x);
    }
}
