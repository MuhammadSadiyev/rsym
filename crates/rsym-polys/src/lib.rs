//! Sparse multivariate polynomial engine over `ZZ`/`QQ` for `rsym`.
//!
//! Week 3 scope (ADR-001 Rev 6): `poly_mul`, `poly_pow`, exact `poly_div`,
//! and `Expr <-> Poly` `expand`. (`poly_gcd` is deferred past Week 4.)

pub use rsym_core::{Arena, ArenaError, ExprId};
