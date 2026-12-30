use std::fmt;

use rsym_core::ArenaError;
use rsym_integrate::IntegrateError;
use rsym_matrices::MatrixError;
use rsym_polys::PolyError;
use rsym_simplify::SimplifyError;
use rsym_solvers::SolverError;

#[derive(Clone, Debug)]
pub enum OdeError {
    Arena(ArenaError),
    Poly(PolyError),
    Matrix(MatrixError),
    Simplify(SimplifyError),
    Solver(SolverError),
    Integrate(IntegrateError),
    NotImplemented(String),
    InvalidArgument(String),
    BudgetExceeded(String),
}

impl fmt::Display for OdeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OdeError::Arena(e) => write!(f, "{e}"),
            OdeError::Poly(e) => write!(f, "{e}"),
            OdeError::Matrix(e) => write!(f, "{e}"),
            OdeError::Simplify(e) => write!(f, "{e}"),
            OdeError::Solver(e) => write!(f, "{e}"),
            OdeError::Integrate(e) => write!(f, "{e}"),
            OdeError::NotImplemented(msg) => write!(f, "ODE not implemented: {msg}"),
            OdeError::InvalidArgument(msg) => write!(f, "{msg}"),
            OdeError::BudgetExceeded(msg) => write!(f, "ODE budget exceeded: {msg}"),
        }
    }
}

impl std::error::Error for OdeError {}

impl From<ArenaError> for OdeError {
    fn from(e: ArenaError) -> Self {
        OdeError::Arena(e)
    }
}
impl From<PolyError> for OdeError {
    fn from(e: PolyError) -> Self {
        OdeError::Poly(e)
    }
}
impl From<MatrixError> for OdeError {
    fn from(e: MatrixError) -> Self {
        OdeError::Matrix(e)
    }
}
impl From<SimplifyError> for OdeError {
    fn from(e: SimplifyError) -> Self {
        OdeError::Simplify(e)
    }
}
impl From<SolverError> for OdeError {
    fn from(e: SolverError) -> Self {
        OdeError::Solver(e)
    }
}
impl From<IntegrateError> for OdeError {
    fn from(e: IntegrateError) -> Self {
        OdeError::Integrate(e)
    }
}
