//! Error types for `rsym-solvers`.

use rsym_core::ArenaError;
use rsym_matrices::MatrixError;
use rsym_polys::PolyError;
use rsym_simplify::SimplifyError;

#[derive(Debug, Clone)]
pub enum SolverError {
    Arena(ArenaError),
    Poly(PolyError),
    Matrix(MatrixError),
    Simplify(SimplifyError),
    BudgetExceeded { kind: &'static str, limit: usize },
    InvalidArgument(String),
    NotImplemented(String),
}

impl From<ArenaError> for SolverError {
    fn from(e: ArenaError) -> Self {
        Self::Arena(e)
    }
}

impl From<PolyError> for SolverError {
    fn from(e: PolyError) -> Self {
        match e {
            PolyError::BudgetExceeded { limit } => Self::BudgetExceeded { kind: "poly", limit },
            other => Self::Poly(other),
        }
    }
}

impl From<MatrixError> for SolverError {
    fn from(e: MatrixError) -> Self {
        Self::Matrix(e)
    }
}

impl From<SimplifyError> for SolverError {
    fn from(e: SimplifyError) -> Self {
        match e {
            SimplifyError::BudgetExceeded { kind, limit } => Self::BudgetExceeded { kind, limit },
            other => Self::Simplify(other),
        }
    }
}

impl std::fmt::Display for SolverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Arena(e) => write!(f, "{e}"),
            Self::Poly(e) => write!(f, "{e}"),
            Self::Matrix(e) => write!(f, "{e}"),
            Self::Simplify(e) => write!(f, "{e}"),
            Self::BudgetExceeded { kind, limit } => {
                write!(f, "solver budget exceeded ({kind}, limit: {limit})")
            }
            Self::InvalidArgument(msg) => write!(f, "{msg}"),
            Self::NotImplemented(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for SolverError {}
