//! Core arena-backed symbolic expression engine for `rsym`.

pub mod arena;
pub mod assumptions;
pub mod diff;
pub mod error;
pub mod funcs;
pub mod gc;
pub mod node;
pub mod num;
pub mod ops;
pub mod parser;
pub mod printer;
pub mod subs;
pub mod vm;

pub use arena::{Arena, SymbolData};
pub use assumptions::{AssumptionBits, TriBool};
pub use error::ArenaError;
pub use gc::GcStats;
pub use node::{
    AddTerm, BigIntId, BigRatId, ExprId, ExprMeta, ExprNode, FLAG_ATOM, FLAG_COMMUTATIVE,
    FLAG_HAS_FLOAT, FLAG_HAS_NONFINITE, FLAG_NUMBER, FuncId, MathConst, NaryOp, PowTerm, Span,
    SymId, UnaryOp,
};
pub use vm::{CompiledExpr, VM_TILE};
