use std::fmt;

use rsym_core::ArenaError;
use rsym_polys::PolyError;

/// Errors returned by `rsym-simplify` operations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SimplifyError {
    BudgetExceeded { kind: &'static str, limit: usize },
    InvalidArgument(String),
    Poly(PolyError),
    Arena(ArenaError),
}

impl fmt::Display for SimplifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimplifyError::BudgetExceeded { kind, limit } => {
                write!(f, "simplify budget exceeded ({kind}, limit: {limit})")
            }
            SimplifyError::InvalidArgument(msg) => write!(f, "{msg}"),
            SimplifyError::Poly(e) => write!(f, "{e}"),
            SimplifyError::Arena(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for SimplifyError {}

impl From<ArenaError> for SimplifyError {
    fn from(e: ArenaError) -> Self {
        SimplifyError::Arena(e)
    }
}

impl From<PolyError> for SimplifyError {
    fn from(e: PolyError) -> Self {
        SimplifyError::Poly(e)
    }
}
