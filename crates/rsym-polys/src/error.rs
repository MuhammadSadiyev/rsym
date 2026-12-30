use std::fmt;

use rsym_core::ArenaError;

/// Errors returned by `rsym-polys` polynomial operations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PolyError {
    DivisionByZero,
    DomainError(String),
    BudgetExceeded { limit: usize },
    Arena(ArenaError),
}

impl fmt::Display for PolyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PolyError::DivisionByZero => write!(f, "polynomial division by zero"),
            PolyError::DomainError(msg) => write!(f, "polynomial domain error: {msg}"),
            PolyError::BudgetExceeded { limit } => {
                write!(f, "polynomial factorization work budget exceeded (limit: {limit})")
            }
            PolyError::Arena(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for PolyError {}

impl From<ArenaError> for PolyError {
    fn from(e: ArenaError) -> Self {
        PolyError::Arena(e)
    }
}
