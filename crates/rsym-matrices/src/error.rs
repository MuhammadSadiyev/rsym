use std::fmt;

use rsym_core::ArenaError;
use rsym_polys::PolyError;

/// Errors returned by `rsym-matrices` symbolic linear algebra operations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MatrixError {
    ShapeMismatch { expected: String, got: String },
    NotSquare { rows: usize, cols: usize },
    IndexOutOfBounds { row: usize, col: usize, rows: usize, cols: usize },
    SingularMatrix,
    IncompatibleSystem,
    NotImplemented(String),
    Poly(PolyError),
    Arena(ArenaError),
}

impl fmt::Display for MatrixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MatrixError::ShapeMismatch { expected, got } => {
                write!(f, "matrix shape mismatch: expected {expected}, got {got}")
            }
            MatrixError::NotSquare { rows, cols } => {
                write!(f, "matrix must be square, got ({rows}, {cols})")
            }
            MatrixError::IndexOutOfBounds {
                row,
                col,
                rows,
                cols,
            } => write!(
                f,
                "matrix index ({row}, {col}) out of bounds for shape ({rows}, {cols})"
            ),
            MatrixError::SingularMatrix => write!(f, "matrix is singular (not invertible)"),
            MatrixError::IncompatibleSystem => write!(f, "linear system has no solution"),
            MatrixError::NotImplemented(msg) => write!(f, "{msg}"),
            MatrixError::Poly(e) => write!(f, "{e}"),
            MatrixError::Arena(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for MatrixError {}

impl From<ArenaError> for MatrixError {
    fn from(e: ArenaError) -> Self {
        MatrixError::Arena(e)
    }
}

impl From<PolyError> for MatrixError {
    fn from(e: PolyError) -> Self {
        MatrixError::Poly(e)
    }
}
