use std::fmt;

use rsym_core::ArenaError;
use rsym_polys::PolyError;

/// Errors returned by `rsym-calculus` (formal series & Gruntz limits).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CalculusError {
    BudgetExceeded { kind: &'static str, limit: usize },
    NotImplemented(String),
    PoleError(String),
    LimitDoesNotExist(String),
    IndeterminateSign(String),
    InvalidArgument(String),
    Poly(PolyError),
    Arena(ArenaError),
}

impl fmt::Display for CalculusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CalculusError::BudgetExceeded { kind, limit } => {
                write!(f, "calculus budget exceeded ({kind}, limit: {limit})")
            }
            CalculusError::NotImplemented(msg) => write!(f, "{msg}"),
            CalculusError::PoleError(msg) => write!(f, "pole error: {msg}"),
            CalculusError::LimitDoesNotExist(msg) => write!(f, "{msg}"),
            CalculusError::IndeterminateSign(msg) => write!(f, "indeterminate sign: {msg}"),
            CalculusError::InvalidArgument(msg) => write!(f, "{msg}"),
            CalculusError::Poly(e) => write!(f, "{e}"),
            CalculusError::Arena(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for CalculusError {}

impl From<ArenaError> for CalculusError {
    fn from(e: ArenaError) -> Self {
        CalculusError::Arena(e)
    }
}

impl From<PolyError> for CalculusError {
    fn from(e: PolyError) -> Self {
        CalculusError::Poly(e)
    }
}
