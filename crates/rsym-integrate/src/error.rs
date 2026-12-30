use std::fmt;

use rsym_calculus::CalculusError;
use rsym_core::ArenaError;
use rsym_matrices::MatrixError;
use rsym_polys::PolyError;
use rsym_simplify::SimplifyError;
use rsym_solvers::SolverError;

/// Configurable DoS budgets for symbolic integration.
#[derive(Copy, Clone, Debug)]
pub struct IntegrateBudget {
    pub max_steps: usize,
    pub max_depth: usize,
    pub max_heurisch_terms: usize,
    pub max_heurisch_dim: usize,
}

impl Default for IntegrateBudget {
    fn default() -> Self {
        Self {
            max_steps: 2_000,
            max_depth: 8,
            max_heurisch_terms: 64,
            max_heurisch_dim: 80,
        }
    }
}

impl IntegrateBudget {
    pub fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }
}

#[derive(Clone, Debug)]
pub enum IntegrateError {
    Arena(ArenaError),
    Poly(PolyError),
    Matrix(MatrixError),
    Calculus(CalculusError),
    Simplify(SimplifyError),
    Solver(SolverError),
    BudgetExceeded(String),
    InvalidArgument(String),
}

impl fmt::Display for IntegrateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IntegrateError::Arena(e) => write!(f, "{e}"),
            IntegrateError::Poly(e) => write!(f, "{e}"),
            IntegrateError::Matrix(e) => write!(f, "{e}"),
            IntegrateError::Calculus(e) => write!(f, "{e}"),
            IntegrateError::Simplify(e) => write!(f, "{e}"),
            IntegrateError::Solver(e) => write!(f, "{e}"),
            IntegrateError::BudgetExceeded(msg) => write!(f, "integration budget exceeded: {msg}"),
            IntegrateError::InvalidArgument(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for IntegrateError {}

impl From<ArenaError> for IntegrateError {
    fn from(e: ArenaError) -> Self {
        IntegrateError::Arena(e)
    }
}
impl From<PolyError> for IntegrateError {
    fn from(e: PolyError) -> Self {
        IntegrateError::Poly(e)
    }
}
impl From<MatrixError> for IntegrateError {
    fn from(e: MatrixError) -> Self {
        IntegrateError::Matrix(e)
    }
}
impl From<CalculusError> for IntegrateError {
    fn from(e: CalculusError) -> Self {
        IntegrateError::Calculus(e)
    }
}
impl From<SimplifyError> for IntegrateError {
    fn from(e: SimplifyError) -> Self {
        IntegrateError::Simplify(e)
    }
}
impl From<SolverError> for IntegrateError {
    fn from(e: SolverError) -> Self {
        IntegrateError::Solver(e)
    }
}
