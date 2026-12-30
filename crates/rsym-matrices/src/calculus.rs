//! Shared-DAG symbolic calculus bridge (`jacobian` and symmetric `hessian`).

use rsym_core::{Arena, ExprId};

use crate::dense::DenseMatrix;
use crate::error::MatrixError;

/// Computes the Jacobian matrix `J[i, j] = d(f_i)/d(x_j)` using shared-DAG `Arena::diff_many`.
///
/// Requires `mat` to be a row or column vector (`rows == 1 || cols == 1`).
pub fn jacobian(
    arena: &mut Arena,
    mat: &DenseMatrix,
    vars: &[ExprId],
) -> Result<DenseMatrix, MatrixError> {
    if mat.rows != 1 && mat.cols != 1 {
        return Err(MatrixError::ShapeMismatch {
            expected: "vector (1 x m) or (m x 1)".into(),
            got: format!("{:?}", mat.shape()),
        });
    }
    let m = mat.data.len();
    let k = vars.len();
    let mut data = vec![arena.intern_int(0)?; m * k];
    for (j, &v) in vars.iter().enumerate() {
        let col_derivs = arena.diff_many(&mat.data, v)?;
        for (i, d) in col_derivs.into_iter().enumerate() {
            data[i * k + j] = d;
        }
    }
    Ok(DenseMatrix {
        rows: m,
        cols: k,
        data,
    })
}

/// Computes the symmetric Hessian matrix `H[i, j] = d^2(expr)/(dx_i dx_j)`.
/// Computes only the upper triangle using `Arena::diff_many` and mirrors `H[j, i] = H[i, j]`.
pub fn hessian(
    arena: &mut Arena,
    expr: ExprId,
    vars: &[ExprId],
) -> Result<DenseMatrix, MatrixError> {
    let k = vars.len();
    let mut grad = Vec::with_capacity(k);
    for &v in vars {
        grad.push(arena.diff(expr, v)?);
    }
    let mut data = vec![arena.intern_int(0)?; k * k];
    for j in 0..k {
        let upper = arena.diff_many(&grad[..=j], vars[j])?;
        for (i, d) in upper.into_iter().enumerate() {
            data[i * k + j] = d;
            data[j * k + i] = d;
        }
    }
    Ok(DenseMatrix {
        rows: k,
        cols: k,
        data,
    })
}
