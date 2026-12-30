use std::fmt;

/// Errors returned by [`Arena`](crate::Arena) operations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ArenaError {
    /// Adding a new unique node would exceed the configured `max_nodes` budget.
    NodeBudgetExceeded { limit: usize },
    /// Attempted to construct a rational number with a zero denominator.
    DivisionByZero,
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ArenaError::NodeBudgetExceeded { limit } => {
                write!(f, "arena node budget exceeded (limit: {limit})")
            }
            ArenaError::DivisionByZero => write!(f, "rational denominator cannot be zero"),
        }
    }
}

impl std::error::Error for ArenaError {}
