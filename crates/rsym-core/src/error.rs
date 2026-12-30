use std::fmt;

/// Errors returned by [`Arena`](crate::Arena) and parser operations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ArenaError {
    /// Adding a new unique node would exceed the configured `max_nodes` budget.
    NodeBudgetExceeded { limit: usize },
    /// Adding pool entries (`add_terms`/`pow_terms`/`expr_args`) would exceed `max_pool_entries`.
    PoolBudgetExceeded { limit: usize },
    /// Internal `u32` handle or pool index space exhausted.
    PoolOverflow,
    /// Attempted to construct a rational number with a zero denominator.
    DivisionByZero,
    /// Invalid argument passed to a symbolic operation (e.g. non-symbol diff variable).
    InvalidArgument(String),
    /// Syntax or structural error while parsing an expression string.
    ParseError { message: String, position: usize },
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ArenaError::NodeBudgetExceeded { limit } => {
                write!(f, "arena node budget exceeded (limit: {limit})")
            }
            ArenaError::PoolBudgetExceeded { limit } => {
                write!(f, "arena pool budget exceeded (limit: {limit})")
            }
            ArenaError::PoolOverflow => write!(f, "arena u32 index or pool overflow"),
            ArenaError::DivisionByZero => write!(f, "rational denominator cannot be zero"),
            ArenaError::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            ArenaError::ParseError { message, position } => {
                write!(f, "parse error at byte {position}: {message}")
            }
        }
    }
}

impl std::error::Error for ArenaError {}
