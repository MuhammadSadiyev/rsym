//! Unified Rust facade for **rsym** — a high-performance, arena-backed symbolic CAS.
//!
//! All eight sub-crates are re-exported directly (`rsym::core`, `rsym::polys`,
//! `rsym::matrices`, `rsym::calculus`, `rsym::simplify`, `rsym::solvers`,
//! `rsym::integrate`, `rsym::ode`). For ergonomic usage without juggling raw
//! [`Arena`] borrows, import [`prelude::*`] and use [`Context`], [`Expr`],
//! [`Function`], and [`Matrix`].
//!
//! # Quick Start
//! ```
//! use rsym::prelude::*;
//!
//! let ctx = Context::new();
//! let x = ctx.symbol("x");
//! let expr = ctx.parse("(x + 1)**3").unwrap().expand().unwrap();
//! let deriv = expr.diff(&x).unwrap().factor().unwrap();
//! assert_eq!(deriv.to_string(), "3*(x + 1)**2");
//! ```
//!
//! # Calculus (Series, Limits & Integration)
//! ```
//! use rsym::prelude::*;
//!
//! let ctx = Context::new();
//! let x = ctx.symbol("x");
//! let zero = ctx.int(0);
//! let f = ctx.parse("(tan(sin(x)) - sin(tan(x))) / x**7").unwrap();
//! let lim = f.limit(&x, &zero, "+").unwrap();
//! assert_eq!(lim.to_string(), "1/30");
//!
//! let int_res = ctx.parse("1 / (x**2 + 1)").unwrap().integrate(&x).unwrap();
//! assert_eq!(int_res.to_string(), "atan(x)");
//! ```
//!
//! # Symbolic Linear Algebra
//! ```
//! use rsym::prelude::*;
//!
//! let ctx = Context::new();
//! let a = ctx.symbol("a");
//! let m = ctx.matrix(2, 2, vec![a.clone(), ctx.int(1), ctx.int(0), a]).unwrap();
//! assert_eq!(m.det().unwrap().to_string(), "a**2");
//! let inv = m.inv().unwrap();
//! let prod = m.mul_mat(&inv).unwrap().simplify().unwrap();
//! assert_eq!(prod.get(0, 0).to_string(), "1");
//! assert_eq!(prod.get(0, 1).to_string(), "0");
//! ```
//!
//! # Ordinary Differential Equations (`dsolve` + `checkodesol`)
//! ```
//! use rsym::prelude::*;
//!
//! let ctx = Context::new();
//! let x = ctx.symbol("x");
//! let y_fn = ctx.function("y");
//! let y = y_fn.call(&[&x]).unwrap();
//! let yp = ctx.derivative(&y, &[&x]).unwrap();
//! let y2 = ctx.derivative(&y, &[&x, &x]).unwrap();
//! let ode = &(&y2 + &y) - &x.cos().unwrap();
//! let (lhs, rhs) = ctx
//!     .dsolve(&ode, Some(&y), Some(&[(&y_fn.call(&[&ctx.int(0)]).unwrap(), &ctx.int(1)), (&ctx.subs_node(&yp, &x, &ctx.int(0)).unwrap(), &ctx.int(0))]))
//!     .unwrap();
//! assert!(ctx.checkodesol(&ode, &lhs, &rhs, &y, &x).unwrap());
//! ```
//!
//! # Deterministic DoS Node Budget
//! ```
//! use rsym::prelude::*;
//!
//! let ctx = Context::with_limits(Some(500), Some(2_000));
//! let expr = ctx.parse("(x + y + z + 1)**30").unwrap();
//! assert!(expr.expand().is_err());
//! ```

pub use rsym_calculus as calculus;
pub use rsym_core as core;
pub use rsym_integrate as integrate;
pub use rsym_matrices as matrices;
pub use rsym_ode as ode;
pub use rsym_polys as polys;
pub use rsym_simplify as simplify;
pub use rsym_solvers as solvers;

use std::cell::RefCell;
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::rc::Rc;

use rsym_calculus::{LimitBudget, SeriesBudget};
use rsym_core::{
    Arena, ArenaError, AssumptionBits, CompiledExpr, ExprId, FuncId, MathConst, parser,
};
use rsym_integrate::IntegrateBudget;
use rsym_matrices::DenseMatrix;
use rsym_polys::{GroebnerConfig, MonomialOrder};
use rsym_simplify::{PowCombine, SimplifyConfig};
use rsym_solvers::SymSet;

/// Common imports for Rust callers.
pub mod prelude {
    pub use crate::{Context, Expr, Function, Matrix, RsymError};
    pub use rsym_core::{Arena, AssumptionBits, ExprId, MathConst};
    pub use rsym_polys::{GroebnerConfig, MonomialOrder};
    pub use rsym_simplify::SimplifyConfig;
    pub use rsym_solvers::SymSet;
}

/// Unified error type returned by the [`rsym`](crate) facade crate.
#[derive(Debug)]
pub enum RsymError {
    ContextMismatch,
    Arena(ArenaError),
    Poly(rsym_polys::PolyError),
    Matrix(rsym_matrices::MatrixError),
    Calculus(rsym_calculus::CalculusError),
    Simplify(rsym_simplify::SimplifyError),
    Solver(rsym_solvers::SolverError),
    Integrate(rsym_integrate::IntegrateError),
    Ode(rsym_ode::OdeError),
}

impl fmt::Display for RsymError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ContextMismatch => {
                write!(f, "cannot combine rsym expressions from different Contexts")
            }
            Self::Arena(e) => write!(f, "{e}"),
            Self::Poly(e) => write!(f, "{e}"),
            Self::Matrix(e) => write!(f, "{e}"),
            Self::Calculus(e) => write!(f, "{e}"),
            Self::Simplify(e) => write!(f, "{e}"),
            Self::Solver(e) => write!(f, "{e}"),
            Self::Integrate(e) => write!(f, "{e}"),
            Self::Ode(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for RsymError {}

macro_rules! impl_from_err {
    ($src:ty, $variant:ident) => {
        impl From<$src> for RsymError {
            fn from(err: $src) -> Self {
                Self::$variant(err)
            }
        }
    };
}

impl_from_err!(ArenaError, Arena);
impl_from_err!(rsym_polys::PolyError, Poly);
impl_from_err!(rsym_matrices::MatrixError, Matrix);
impl_from_err!(rsym_calculus::CalculusError, Calculus);
impl_from_err!(rsym_simplify::SimplifyError, Simplify);
impl_from_err!(rsym_solvers::SolverError, Solver);
impl_from_err!(rsym_integrate::IntegrateError, Integrate);
impl_from_err!(rsym_ode::OdeError, Ode);

/// Single-threaded, zero-atomic-overhead symbolic computation context owning an [`Arena`].
#[derive(Clone)]
pub struct Context {
    arena: Rc<RefCell<Arena>>,
}

impl Default for Context {
    fn default() -> Self {
        Self::new()
    }
}

impl Context {
    /// Creates an unbounded context.
    pub fn new() -> Self {
        Self {
            arena: Rc::new(RefCell::new(Arena::new())),
        }
    }

    /// Creates a context with deterministic DoS budgets (`max_nodes`, `max_pool_entries`).
    pub fn with_limits(max_nodes: Option<usize>, max_pool_entries: Option<usize>) -> Self {
        Self {
            arena: Rc::new(RefCell::new(Arena::with_limits(max_nodes, max_pool_entries))),
        }
    }

    /// Number of hash-consed nodes currently stored in the arena.
    pub fn node_count(&self) -> usize {
        self.arena.borrow().len()
    }

    /// Borrows the underlying [`Arena`] immutably for low-level access.
    pub fn borrow_arena(&self) -> std::cell::Ref<'_, Arena> {
        self.arena.borrow()
    }

    /// Borrows the underlying [`Arena`] mutably for low-level access.
    pub fn borrow_arena_mut(&self) -> std::cell::RefMut<'_, Arena> {
        self.arena.borrow_mut()
    }

    #[inline]
    fn wrap(&self, id: ExprId) -> Expr {
        Expr {
            ctx: Rc::clone(&self.arena),
            id,
        }
    }

    #[inline]
    fn check_same(&self, other: &Rc<RefCell<Arena>>) -> Result<(), RsymError> {
        if Rc::ptr_eq(&self.arena, other) {
            Ok(())
        } else {
            Err(RsymError::ContextMismatch)
        }
    }

    /// Interns a symbol with default assumptions.
    pub fn symbol(&self, name: &str) -> Expr {
        let id = self
            .arena
            .borrow_mut()
            .intern_symbol(name, AssumptionBits::default_symbol())
            .expect("symbol interning failed");
        self.wrap(id)
    }

    /// Interns a symbol with explicit [`AssumptionBits`].
    pub fn symbol_with(&self, name: &str, assumptions: AssumptionBits) -> Result<Expr, RsymError> {
        let id = self.arena.borrow_mut().intern_symbol(name, assumptions)?;
        Ok(self.wrap(id))
    }

    /// Declares an undefined symbolic function (e.g., `y` for ODEs).
    pub fn function(&self, name: &str) -> Function {
        let fid = self
            .arena
            .borrow_mut()
            .intern_func_name(name)
            .expect("function name interning failed");
        Function {
            ctx: Rc::clone(&self.arena),
            fid,
        }
    }

    /// Interns a 64-bit integer constant.
    pub fn int(&self, value: i64) -> Expr {
        let id = self
            .arena
            .borrow_mut()
            .intern_int(value)
            .expect("int interning failed");
        self.wrap(id)
    }

    /// Interns an exact rational constant `num / den`.
    pub fn rat(&self, num: i64, den: i64) -> Result<Expr, RsymError> {
        let id = self.arena.borrow_mut().intern_rat(num, den)?;
        Ok(self.wrap(id))
    }

    /// Interns a normalized IEEE-754 `f64` constant.
    pub fn float64(&self, value: f64) -> Result<Expr, RsymError> {
        let id = self.arena.borrow_mut().intern_float64(value)?;
        Ok(self.wrap(id))
    }

    /// Interns a built-in mathematical constant (`Pi`, `E`, `I`, `Inf`, `NegInf`, `Zoo`, `NaN`).
    pub fn constant(&self, c: MathConst) -> Expr {
        let id = self
            .arena
            .borrow_mut()
            .intern_const(c)
            .expect("const interning failed");
        self.wrap(id)
    }

    /// Parses a mathematical expression string into this context.
    pub fn parse(&self, src: &str) -> Result<Expr, RsymError> {
        let id = parser::parse_expr(&mut self.arena.borrow_mut(), src)?;
        Ok(self.wrap(id))
    }

    /// Builds an unevaluated `Derivative(expr, vars...)` node.
    pub fn derivative(&self, expr: &Expr, vars: &[&Expr]) -> Result<Expr, RsymError> {
        self.check_same(&expr.ctx)?;
        let mut vids = Vec::with_capacity(vars.len());
        for v in vars {
            self.check_same(&v.ctx)?;
            vids.push(v.id);
        }
        let id = self.arena.borrow_mut().derivative(expr.id, &vids)?;
        Ok(self.wrap(id))
    }

    /// Builds an unevaluated `Subs(expr, var, point)` node.
    pub fn subs_node(&self, expr: &Expr, var: &Expr, point: &Expr) -> Result<Expr, RsymError> {
        self.check_same(&expr.ctx)?;
        self.check_same(&var.ctx)?;
        self.check_same(&point.ctx)?;
        let id = self
            .arena
            .borrow_mut()
            .subs_node(expr.id, var.id, point.id)?;
        Ok(self.wrap(id))
    }

    /// Constructs a dense symbolic matrix from row-major entries.
    pub fn matrix(&self, rows: usize, cols: usize, entries: Vec<Expr>) -> Result<Matrix, RsymError> {
        if rows * cols != entries.len() {
            return Err(RsymError::Matrix(
                rsym_matrices::MatrixError::ShapeMismatch {
                    expected: format!("({rows}, {cols})"),
                    got: format!("(1, {})", entries.len()),
                },
            ));
        }
        let mut data = Vec::with_capacity(entries.len());
        for e in entries {
            self.check_same(&e.ctx)?;
            data.push(e.id);
        }
        Ok(Matrix {
            ctx: Rc::clone(&self.arena),
            inner: DenseMatrix::new(rows, cols, data)?,
        })
    }

    /// Computes the reduced monic Gröbner basis over `QQ`.
    pub fn groebner(
        &self,
        polys: &[&Expr],
        gens: &[&Expr],
        order: MonomialOrder,
        config: GroebnerConfig,
    ) -> Result<Vec<Expr>, RsymError> {
        let pids = self.collect_ids(polys)?;
        let gids = self.collect_ids(gens)?;
        let out = rsym_polys::groebner::expr_groebner(
            &mut self.arena.borrow_mut(),
            &pids,
            &gids,
            order,
            config,
        )?;
        Ok(out.into_iter().map(|id| self.wrap(id)).collect())
    }

    /// Solves a linear system `eqs == 0` for `vars`.
    pub fn linsolve(&self, eqs: &[&Expr], vars: &[&Expr]) -> Result<SymSet, RsymError> {
        let eids = self.collect_ids(eqs)?;
        let vids = self.collect_ids(vars)?;
        Ok(rsym_solvers::linsolve(
            &mut self.arena.borrow_mut(),
            &eids,
            &vids,
        )?)
    }

    /// Solves a nonlinear polynomial system `eqs == 0` for `vars` using a Lex Gröbner basis.
    pub fn nonlinsolve(
        &self,
        eqs: &[&Expr],
        vars: &[&Expr],
        config: GroebnerConfig,
    ) -> Result<SymSet, RsymError> {
        let eids = self.collect_ids(eqs)?;
        let vids = self.collect_ids(vars)?;
        Ok(rsym_solvers::nonlinsolve(
            &mut self.arena.borrow_mut(),
            &eids,
            &vids,
            config,
        )?)
    }

    /// Solves an ordinary differential equation `ode == 0` for `func` with optional `ics`.
    pub fn dsolve(
        &self,
        ode: &Expr,
        func: Option<&Expr>,
        ics: Option<&[(&Expr, &Expr)]>,
    ) -> Result<(Expr, Expr), RsymError> {
        self.check_same(&ode.ctx)?;
        let fid = match func {
            Some(f) => {
                self.check_same(&f.ctx)?;
                Some(f.id)
            }
            None => None,
        };
        let ic_ids = match ics {
            Some(list) => {
                let mut v = Vec::with_capacity(list.len());
                for (k, val) in list {
                    self.check_same(&k.ctx)?;
                    self.check_same(&val.ctx)?;
                    v.push((k.id, val.id));
                }
                Some(v)
            }
            None => None,
        };
        let (lhs, rhs) = rsym_ode::dsolve(
            &mut self.arena.borrow_mut(),
            ode.id,
            fid,
            ic_ids.as_deref(),
        )?;
        Ok((self.wrap(lhs), self.wrap(rhs)))
    }

    /// Verifies whether `sol_lhs == sol_rhs` satisfies `ode == 0` for `func(var)`.
    pub fn checkodesol(
        &self,
        ode: &Expr,
        sol_lhs: &Expr,
        sol_rhs: &Expr,
        func: &Expr,
        var: &Expr,
    ) -> Result<bool, RsymError> {
        self.check_same(&ode.ctx)?;
        self.check_same(&sol_lhs.ctx)?;
        self.check_same(&sol_rhs.ctx)?;
        self.check_same(&func.ctx)?;
        self.check_same(&var.ctx)?;
        Ok(rsym_ode::checkodesol(
            &mut self.arena.borrow_mut(),
            ode.id,
            sol_lhs.id,
            sol_rhs.id,
            func.id,
            var.id,
        )?)
    }

    fn collect_ids(&self, exprs: &[&Expr]) -> Result<Vec<ExprId>, RsymError> {
        let mut out = Vec::with_capacity(exprs.len());
        for e in exprs {
            self.check_same(&e.ctx)?;
            out.push(e.id);
        }
        Ok(out)
    }
}

/// Undefined symbolic function handle (e.g., `y` for `y(x)` in ODEs).
#[derive(Clone)]
pub struct Function {
    ctx: Rc<RefCell<Arena>>,
    fid: FuncId,
}

impl Function {
    /// Applies this function to `args` (e.g., `y.call(&[&x])`).
    pub fn call(&self, args: &[&Expr]) -> Result<Expr, RsymError> {
        let mut ids = Vec::with_capacity(args.len());
        for a in args {
            if !Rc::ptr_eq(&self.ctx, &a.ctx) {
                return Err(RsymError::ContextMismatch);
            }
            ids.push(a.id);
        }
        let id = self.ctx.borrow_mut().apply_user_fn(self.fid, &ids)?;
        Ok(Expr {
            ctx: Rc::clone(&self.ctx),
            id,
        })
    }
}

/// Ergonomic handle to a hash-consed expression node inside a [`Context`].
#[derive(Clone)]
pub struct Expr {
    ctx: Rc<RefCell<Arena>>,
    id: ExprId,
}

impl Expr {
    /// Raw hash-consed [`ExprId`] (`O(1)` equality key within the same [`Context`]).
    #[inline]
    pub fn id(&self) -> ExprId {
        self.id
    }

    #[inline]
    fn wrap(&self, id: ExprId) -> Self {
        Self {
            ctx: Rc::clone(&self.ctx),
            id,
        }
    }

    #[inline]
    fn ensure_same(&self, other: &Self) -> Result<(), RsymError> {
        if Rc::ptr_eq(&self.ctx, &other.ctx) {
            Ok(())
        } else {
            Err(RsymError::ContextMismatch)
        }
    }

    pub fn pow(&self, exp: &Expr) -> Result<Self, RsymError> {
        self.ensure_same(exp)?;
        Ok(self.wrap(self.ctx.borrow_mut().pow(self.id, exp.id)?))
    }

    pub fn sin(&self) -> Result<Self, RsymError> {
        Ok(self.wrap(self.ctx.borrow_mut().sin(self.id)?))
    }

    pub fn cos(&self) -> Result<Self, RsymError> {
        Ok(self.wrap(self.ctx.borrow_mut().cos(self.id)?))
    }

    pub fn tan(&self) -> Result<Self, RsymError> {
        Ok(self.wrap(self.ctx.borrow_mut().tan(self.id)?))
    }

    pub fn exp(&self) -> Result<Self, RsymError> {
        Ok(self.wrap(self.ctx.borrow_mut().exp(self.id)?))
    }

    pub fn log(&self) -> Result<Self, RsymError> {
        Ok(self.wrap(self.ctx.borrow_mut().log(self.id)?))
    }

    pub fn sqrt(&self) -> Result<Self, RsymError> {
        Ok(self.wrap(self.ctx.borrow_mut().sqrt(self.id)?))
    }

    pub fn diff(&self, var: &Expr) -> Result<Self, RsymError> {
        self.ensure_same(var)?;
        Ok(self.wrap(self.ctx.borrow_mut().diff(self.id, var.id)?))
    }

    pub fn subs(&self, pairs: &[(&Expr, &Expr)], simultaneous: bool) -> Result<Self, RsymError> {
        let mut ids = Vec::with_capacity(pairs.len());
        for (k, v) in pairs {
            self.ensure_same(k)?;
            self.ensure_same(v)?;
            ids.push((k.id, v.id));
        }
        Ok(self.wrap(self.ctx.borrow_mut().subs(self.id, &ids, simultaneous)?))
    }

    pub fn expand(&self) -> Result<Self, RsymError> {
        Ok(self.wrap(rsym_polys::expand(&mut self.ctx.borrow_mut(), self.id)?))
    }

    pub fn factor(&self) -> Result<Self, RsymError> {
        Ok(self.wrap(rsym_polys::expr_factor(
            &mut self.ctx.borrow_mut(),
            self.id,
        )?))
    }

    pub fn gcd(&self, other: &Expr) -> Result<Self, RsymError> {
        self.ensure_same(other)?;
        Ok(self.wrap(rsym_polys::expr_gcd(
            &mut self.ctx.borrow_mut(),
            self.id,
            other.id,
        )?))
    }

    pub fn cancel(&self) -> Result<Self, RsymError> {
        Ok(self.wrap(rsym_polys::expr_cancel(
            &mut self.ctx.borrow_mut(),
            self.id,
        )?))
    }

    pub fn apart(&self, var: &Expr) -> Result<Self, RsymError> {
        self.ensure_same(var)?;
        Ok(self.wrap(rsym_polys::expr_apart(
            &mut self.ctx.borrow_mut(),
            self.id,
            Some(var.id),
        )?))
    }

    pub fn simplify(&self) -> Result<Self, RsymError> {
        Ok(self.wrap(rsym_simplify::simplify(
            &mut self.ctx.borrow_mut(),
            self.id,
            SimplifyConfig::default(),
        )?))
    }

    pub fn trigsimp(&self) -> Result<Self, RsymError> {
        Ok(self.wrap(rsym_simplify::trigsimp(
            &mut self.ctx.borrow_mut(),
            self.id,
        )?))
    }

    pub fn powsimp(&self, combine: PowCombine, force: bool) -> Result<Self, RsymError> {
        Ok(self.wrap(rsym_simplify::powsimp(
            &mut self.ctx.borrow_mut(),
            self.id,
            combine,
            force,
        )?))
    }

    pub fn series(&self, var: &Expr, x0: &Expr, n: usize, dir: &str) -> Result<Self, RsymError> {
        self.ensure_same(var)?;
        self.ensure_same(x0)?;
        Ok(self.wrap(rsym_calculus::series(
            &mut self.ctx.borrow_mut(),
            self.id,
            var.id,
            x0.id,
            n,
            dir,
            SeriesBudget::default(),
        )?))
    }

    pub fn limit(&self, var: &Expr, z0: &Expr, dir: &str) -> Result<Self, RsymError> {
        self.ensure_same(var)?;
        self.ensure_same(z0)?;
        Ok(self.wrap(rsym_calculus::limit(
            &mut self.ctx.borrow_mut(),
            self.id,
            var.id,
            z0.id,
            dir,
            LimitBudget::default(),
        )?))
    }

    pub fn solve(&self, var: &Expr) -> Result<Vec<Self>, RsymError> {
        self.ensure_same(var)?;
        let roots = rsym_solvers::solve(&mut self.ctx.borrow_mut(), self.id, var.id)?;
        Ok(roots.into_iter().map(|id| self.wrap(id)).collect())
    }

    pub fn integrate(&self, var: &Expr) -> Result<Self, RsymError> {
        self.ensure_same(var)?;
        Ok(self.wrap(rsym_integrate::integrate(
            &mut self.ctx.borrow_mut(),
            self.id,
            var.id,
            IntegrateBudget::default(),
        )?))
    }

    pub fn integrate_definite(&self, var: &Expr, lo: &Expr, hi: &Expr) -> Result<Self, RsymError> {
        self.ensure_same(var)?;
        self.ensure_same(lo)?;
        self.ensure_same(hi)?;
        Ok(self.wrap(rsym_integrate::integrate_definite(
            &mut self.ctx.borrow_mut(),
            self.id,
            var.id,
            lo.id,
            hi.id,
            IntegrateBudget::default(),
        )?))
    }

    pub fn doit(&self) -> Result<Self, RsymError> {
        Ok(self.wrap(rsym_ode::doit(&mut self.ctx.borrow_mut(), self.id)?))
    }

    pub fn compile(&self, vars: &[&Expr]) -> Result<CompiledExpr, RsymError> {
        let mut vids = Vec::with_capacity(vars.len());
        for v in vars {
            self.ensure_same(v)?;
            vids.push(v.id);
        }
        Ok(self.ctx.borrow().compile(self.id, &vids)?)
    }
}

impl PartialEq for Expr {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.ctx, &other.ctx) && self.id == other.id
    }
}

impl Eq for Expr {}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.ctx.borrow().display_expr(self.id))
    }
}

impl fmt::Debug for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Expr({:?}, {})", self.id, self)
    }
}

impl Add for &Expr {
    type Output = Expr;
    fn add(self, rhs: Self) -> Expr {
        assert!(Rc::ptr_eq(&self.ctx, &rhs.ctx), "mismatched Context");
        let id = self
            .ctx
            .borrow_mut()
            .add(self.id, rhs.id)
            .expect("add failed");
        self.wrap(id)
    }
}

impl Sub for &Expr {
    type Output = Expr;
    fn sub(self, rhs: Self) -> Expr {
        assert!(Rc::ptr_eq(&self.ctx, &rhs.ctx), "mismatched Context");
        let id = self
            .ctx
            .borrow_mut()
            .sub(self.id, rhs.id)
            .expect("sub failed");
        self.wrap(id)
    }
}

impl Mul for &Expr {
    type Output = Expr;
    fn mul(self, rhs: Self) -> Expr {
        assert!(Rc::ptr_eq(&self.ctx, &rhs.ctx), "mismatched Context");
        let id = self
            .ctx
            .borrow_mut()
            .mul(self.id, rhs.id)
            .expect("mul failed");
        self.wrap(id)
    }
}

impl Div for &Expr {
    type Output = Expr;
    fn div(self, rhs: Self) -> Expr {
        assert!(Rc::ptr_eq(&self.ctx, &rhs.ctx), "mismatched Context");
        let id = self
            .ctx
            .borrow_mut()
            .div(self.id, rhs.id)
            .expect("div failed");
        self.wrap(id)
    }
}

impl Neg for &Expr {
    type Output = Expr;
    fn neg(self) -> Expr {
        let id = self.ctx.borrow_mut().neg(self.id).expect("neg failed");
        self.wrap(id)
    }
}

impl Add for Expr {
    type Output = Expr;
    fn add(self, rhs: Self) -> Expr {
        &self + &rhs
    }
}

impl Sub for Expr {
    type Output = Expr;
    fn sub(self, rhs: Self) -> Expr {
        &self - &rhs
    }
}

impl Mul for Expr {
    type Output = Expr;
    fn mul(self, rhs: Self) -> Expr {
        &self * &rhs
    }
}

impl Div for Expr {
    type Output = Expr;
    fn div(self, rhs: Self) -> Expr {
        &self / &rhs
    }
}

impl Neg for Expr {
    type Output = Expr;
    fn neg(self) -> Expr {
        -&self
    }
}

/// Dense symbolic matrix bound to a [`Context`].
#[derive(Clone)]
pub struct Matrix {
    ctx: Rc<RefCell<Arena>>,
    inner: DenseMatrix,
}

impl Matrix {
    pub fn rows(&self) -> usize {
        self.inner.rows
    }

    pub fn cols(&self) -> usize {
        self.inner.cols
    }

    pub fn get(&self, r: usize, c: usize) -> Expr {
        Expr {
            ctx: Rc::clone(&self.ctx),
            id: self.inner.get(r, c).expect("matrix index out of bounds"),
        }
    }

    pub fn det(&self) -> Result<Expr, RsymError> {
        let id = rsym_matrices::det(&mut self.ctx.borrow_mut(), &self.inner)?;
        Ok(Expr {
            ctx: Rc::clone(&self.ctx),
            id,
        })
    }

    pub fn inv(&self) -> Result<Self, RsymError> {
        let m = rsym_matrices::inv(&mut self.ctx.borrow_mut(), &self.inner)?;
        Ok(Self {
            ctx: Rc::clone(&self.ctx),
            inner: m,
        })
    }

    pub fn rank(&self) -> Result<usize, RsymError> {
        Ok(rsym_matrices::rank(&mut self.ctx.borrow_mut(), &self.inner)?)
    }

    pub fn rref(&self) -> Result<(Self, Vec<usize>), RsymError> {
        let (m, pivots) = rsym_matrices::rref(&mut self.ctx.borrow_mut(), &self.inner)?;
        Ok((
            Self {
                ctx: Rc::clone(&self.ctx),
                inner: m,
            },
            pivots,
        ))
    }

    pub fn charpoly(&self, var: &Expr) -> Result<Expr, RsymError> {
        if !Rc::ptr_eq(&self.ctx, &var.ctx) {
            return Err(RsymError::ContextMismatch);
        }
        let id = rsym_matrices::charpoly(&mut self.ctx.borrow_mut(), &self.inner, var.id)?;
        Ok(Expr {
            ctx: Rc::clone(&self.ctx),
            id,
        })
    }

    pub fn mul_mat(&self, other: &Self) -> Result<Self, RsymError> {
        if !Rc::ptr_eq(&self.ctx, &other.ctx) {
            return Err(RsymError::ContextMismatch);
        }
        let m = self
            .inner
            .matmul(&mut self.ctx.borrow_mut(), &other.inner)?;
        Ok(Self {
            ctx: Rc::clone(&self.ctx),
            inner: m,
        })
    }

    pub fn simplify(&self) -> Result<Self, RsymError> {
        let mut arena = self.ctx.borrow_mut();
        let mut data = Vec::with_capacity(self.inner.data.len());
        for &id in &self.inner.data {
            data.push(rsym_simplify::simplify(
                &mut arena,
                id,
                SimplifyConfig::default(),
            )?);
        }
        Ok(Self {
            ctx: Rc::clone(&self.ctx),
            inner: DenseMatrix::new(self.inner.rows, self.inner.cols, data)?,
        })
    }

    pub fn jacobian(&self, vars: &[&Expr]) -> Result<Self, RsymError> {
        let mut vids = Vec::with_capacity(vars.len());
        for v in vars {
            if !Rc::ptr_eq(&self.ctx, &v.ctx) {
                return Err(RsymError::ContextMismatch);
            }
            vids.push(v.id);
        }
        let m = rsym_matrices::jacobian(&mut self.ctx.borrow_mut(), &self.inner, &vids)?;
        Ok(Self {
            ctx: Rc::clone(&self.ctx),
            inner: m,
        })
    }
}
