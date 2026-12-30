//! PyO3 bindings for `rsym`.
//!
//! Deadlock-free memory & concurrency model (ADR-001 Rev 2 + Week 1/2):
//! - `SharedContext` holds two strictly ordered locks: `state -> pending_frees`.
//! - `Expr::drop` ONLY locks `pending_frees` — it NEVER locks `state`.
//! - ZERO Python C-API calls execute while holding `state`:
//!   - `to_sympy` snapshots the DAG iteratively into an owned `Vec<SnapNode>`, drops `state`, then builds SymPy objects.
//!   - `from_sympy` walks the SymPy tree into an owned `Vec<PyAstNode>`, then locks `state` once to lower.

use std::str::FromStr;
use std::sync::{Arc, Mutex, OnceLock};

use dashu_int::IBig;
use pyo3::exceptions::{
    PyIndexError, PyMemoryError, PyNotImplementedError, PyTypeError, PyValueError,
    PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyDict, PyFloat, PyInt, PyTuple};
use rsym_core::{Arena, ArenaError, AssumptionBits, ExprId, ExprNode, NaryOp, TriBool, num};

pub(crate) fn map_ode_err(err: rsym_ode::OdeError) -> PyErr {
    match err {
        rsym_ode::OdeError::BudgetExceeded(msg) => {
            PyMemoryError::new_err(format!("ODE budget exceeded: {msg}"))
        }
        rsym_ode::OdeError::NotImplemented(msg) => PyNotImplementedError::new_err(msg),
        rsym_ode::OdeError::InvalidArgument(msg) => PyValueError::new_err(msg),
        rsym_ode::OdeError::Arena(e) => map_arena_err(e),
        rsym_ode::OdeError::Poly(e) => map_poly_err(e),
        rsym_ode::OdeError::Matrix(e) => map_matrix_err(e),
        rsym_ode::OdeError::Simplify(e) => map_simplify_err(e),
        rsym_ode::OdeError::Solver(e) => map_solver_err(e),
        rsym_ode::OdeError::Integrate(e) => map_integrate_err(e),
    }
}

pub(crate) fn map_integrate_err(err: rsym_integrate::IntegrateError) -> PyErr {
    match err {
        rsym_integrate::IntegrateError::BudgetExceeded(msg) => {
            PyMemoryError::new_err(format!("integration budget exceeded: {msg}"))
        }
        rsym_integrate::IntegrateError::InvalidArgument(msg) => PyValueError::new_err(msg),
        rsym_integrate::IntegrateError::Arena(e) => map_arena_err(e),
        rsym_integrate::IntegrateError::Poly(e) => map_poly_err(e),
        rsym_integrate::IntegrateError::Matrix(e) => map_matrix_err(e),
        rsym_integrate::IntegrateError::Calculus(e) => map_calculus_err(e),
        rsym_integrate::IntegrateError::Simplify(e) => map_simplify_err(e),
        rsym_integrate::IntegrateError::Solver(e) => map_solver_err(e),
    }
}

pub(crate) fn map_solver_err(err: rsym_solvers::SolverError) -> PyErr {
    match err {
        rsym_solvers::SolverError::BudgetExceeded { kind, limit } => {
            PyMemoryError::new_err(format!("solver budget exceeded ({kind}, limit: {limit})"))
        }
        rsym_solvers::SolverError::NotImplemented(msg) => PyNotImplementedError::new_err(msg),
        rsym_solvers::SolverError::InvalidArgument(msg) => PyValueError::new_err(msg),
        rsym_solvers::SolverError::Arena(e) => map_arena_err(e),
        rsym_solvers::SolverError::Poly(e) => map_poly_err(e),
        rsym_solvers::SolverError::Matrix(e) => map_matrix_err(e),
        rsym_solvers::SolverError::Simplify(e) => map_simplify_err(e),
    }
}

pub(crate) fn map_simplify_err(err: rsym_simplify::SimplifyError) -> PyErr {
    match err {
        rsym_simplify::SimplifyError::BudgetExceeded { kind, limit } => {
            PyMemoryError::new_err(format!("simplify budget exceeded ({kind}, limit: {limit})"))
        }
        rsym_simplify::SimplifyError::InvalidArgument(msg) => PyValueError::new_err(msg),
        rsym_simplify::SimplifyError::Poly(e) => map_poly_err(e),
        rsym_simplify::SimplifyError::Arena(e) => map_arena_err(e),
    }
}

pub(crate) fn map_calculus_err(err: rsym_calculus::CalculusError) -> PyErr {
    match err {
        rsym_calculus::CalculusError::BudgetExceeded { kind, limit } => {
            PyMemoryError::new_err(format!("calculus budget exceeded ({kind}, limit: {limit})"))
        }
        rsym_calculus::CalculusError::NotImplemented(msg) => PyNotImplementedError::new_err(msg),
        rsym_calculus::CalculusError::PoleError(msg) => PyValueError::new_err(format!("pole error: {msg}")),
        rsym_calculus::CalculusError::LimitDoesNotExist(msg) => PyValueError::new_err(msg),
        rsym_calculus::CalculusError::IndeterminateSign(msg) => {
            PyValueError::new_err(format!("indeterminate sign: {msg}"))
        }
        rsym_calculus::CalculusError::InvalidArgument(msg) => PyValueError::new_err(msg),
        rsym_calculus::CalculusError::Poly(e) => map_poly_err(e),
        rsym_calculus::CalculusError::Arena(e) => map_arena_err(e),
    }
}

pub(crate) fn find_free_symbols(arena: &Arena, root: ExprId) -> Vec<ExprId> {
    let mut visited = rustc_hash::FxHashSet::default();
    let mut syms = Vec::new();
    let mut seen_syms = rustc_hash::FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Symbol(_) => {
                if seen_syms.insert(id) {
                    syms.push(id);
                }
            }
            ExprNode::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
            }
            ExprNode::UnaryFn { arg, .. } => stack.push(arg),
            ExprNode::NaryFn {
                op: NaryOp::RootOf, ..
            } => {}
            ExprNode::NaryFn {
                op: NaryOp::Subs,
                args,
            } => {
                let slice = arena.expr_args(args);
                if slice.len() == 3 {
                    let (e, v, pt) = (slice[0], slice[1], slice[2]);
                    for sym in find_free_symbols(arena, e) {
                        if sym != v && seen_syms.insert(sym) {
                            syms.push(sym);
                        }
                    }
                    stack.push(pt);
                } else {
                    stack.extend_from_slice(slice);
                }
            }
            ExprNode::NaryFn {
                op: NaryOp::Integral,
                args,
            } => {
                let slice = arena.expr_args(args);
                if slice.len() == 4 {
                    let (f, u, a, b) = (slice[0], slice[1], slice[2], slice[3]);
                    for sym in find_free_symbols(arena, f) {
                        if sym != u && seen_syms.insert(sym) {
                            syms.push(sym);
                        }
                    }
                    stack.push(a);
                    stack.push(b);
                } else {
                    stack.extend_from_slice(slice);
                }
            }
            ExprNode::NaryFn { args, .. } => stack.extend_from_slice(arena.expr_args(args)),
            ExprNode::Add { coeff, terms } => {
                stack.push(coeff);
                for t in arena.add_terms(terms) {
                    stack.push(t.coeff);
                    stack.push(t.term);
                }
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                stack.push(coeff);
                for p in arena.pow_terms(comm) {
                    stack.push(p.base);
                    stack.push(p.exp);
                }
                stack.extend_from_slice(arena.expr_args(noncomm));
            }
            _ => {}
        }
    }
    syms
}

pub(crate) fn map_arena_err(err: ArenaError) -> PyErr {
    match err {
        ArenaError::NodeBudgetExceeded { limit } => {
            PyMemoryError::new_err(format!("rsym arena node budget exceeded (limit: {limit})"))
        }
        ArenaError::PoolBudgetExceeded { limit } => {
            PyMemoryError::new_err(format!("rsym arena pool budget exceeded (limit: {limit})"))
        }
        ArenaError::PoolOverflow => PyMemoryError::new_err("rsym arena u32 index or pool overflow"),
        ArenaError::DivisionByZero => {
            PyZeroDivisionError::new_err("rational denominator cannot be zero")
        }
        ArenaError::InvalidArgument(msg) => PyValueError::new_err(msg),
        ArenaError::ParseError { message, position } => {
            PyValueError::new_err(format!("parse error at byte {position}: {message}"))
        }
    }
}

#[inline]
pub(crate) fn ensure_same_ctx(a: &Arc<SharedContext>, b: &Arc<SharedContext>) -> PyResult<()> {
    if Arc::ptr_eq(a, b) {
        Ok(())
    } else {
        Err(PyValueError::new_err(
            "cannot combine rsym.Expr objects from different Context instances",
        ))
    }
}

pub(crate) struct SharedContext {
    state: Mutex<PyContext>,
    pub(crate) pending_frees: Mutex<Vec<u32>>,
}

impl SharedContext {
    pub(crate) fn new(
        max_nodes: Option<usize>,
        max_pool_entries: Option<usize>,
        gc_threshold: Option<usize>,
    ) -> Self {
        Self {
            state: Mutex::new(PyContext::new(max_nodes, max_pool_entries, gc_threshold)),
            pending_frees: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn lock_state(&self) -> std::sync::MutexGuard<'_, PyContext> {
        self.state.lock().expect("Context mutex poisoned")
    }

    pub(crate) fn lock_and_drain(&self) -> std::sync::MutexGuard<'_, PyContext> {
        let mut guard = self.lock_state();
        guard.drain_pending_frees(&self.pending_frees);
        guard
    }

    pub(crate) fn enqueue_free(&self, slot: u32) {
        if let Ok(mut pending) = self.pending_frees.lock() {
            pending.push(slot);
        }
    }
}

mod inner {
    use std::sync::Mutex;

    use rsym_core::{Arena, ExprId, GcStats};

    /// Batch root registrar that holds only root-table references (never `&mut Arena`).
    pub(crate) struct RootBatch<'a> {
        roots: &'a mut Vec<Option<ExprId>>,
        free_slots: &'a mut Vec<u32>,
        live_roots: &'a mut usize,
    }

    impl RootBatch<'_> {
        #[inline]
        pub(crate) fn push(&mut self, id: ExprId) -> u32 {
            *self.live_roots += 1;
            if let Some(slot) = self.free_slots.pop() {
                self.roots[slot as usize] = Some(id);
                slot
            } else {
                let slot = u32::try_from(self.roots.len()).expect("root slot table overflow");
                self.roots.push(Some(id));
                slot
            }
        }

        pub(crate) fn push_slice(&mut self, ids: &[ExprId]) -> Vec<u32> {
            let mut out = Vec::with_capacity(ids.len());
            for &id in ids {
                out.push(self.push(id));
            }
            out
        }
    }

    pub(crate) struct PyContext {
        pub(crate) arena: Arena,
        roots: Vec<Option<ExprId>>,
        free_slots: Vec<u32>,
        live_roots: usize,
        gc_threshold: Option<usize>,
        next_gc_trigger: usize,
    }

    impl PyContext {
        pub(crate) fn new(
            max_nodes: Option<usize>,
            max_pool_entries: Option<usize>,
            gc_threshold: Option<usize>,
        ) -> Self {
            Self {
                arena: Arena::with_limits(max_nodes, max_pool_entries),
                roots: Vec::new(),
                free_slots: Vec::new(),
                live_roots: 0,
                gc_threshold,
                next_gc_trigger: gc_threshold.unwrap_or(usize::MAX),
            }
        }

        /// Strictly private safepoint GC hook — unreachable outside `mod ctx_state`.
        fn maybe_safepoint_gc(&mut self, pending_mutex: &Mutex<Vec<u32>>) {
            if let Some(base) = self.gc_threshold
                && self.arena.len() >= self.next_gc_trigger
            {
                self.drain_pending_frees(pending_mutex);
                let stats = self.arena.gc(&mut self.roots);
                // Grow next trigger proportionally to live nodes so GC stays amortized O(1).
                self.next_gc_trigger = base.max(stats.nodes_after.saturating_mul(2));
            }
        }

        pub(crate) fn run_gc(&mut self, pending_mutex: &Mutex<Vec<u32>>) -> GcStats {
            self.drain_pending_frees(pending_mutex);
            let stats = self.arena.gc(&mut self.roots);
            if let Some(base) = self.gc_threshold {
                self.next_gc_trigger = base.max(stats.nodes_after.saturating_mul(2));
            }
            stats
        }

        pub(crate) fn drain_pending_frees(&mut self, pending_mutex: &Mutex<Vec<u32>>) {
            let mut pending = pending_mutex
                .lock()
                .expect("pending_frees mutex poisoned");
            for slot in pending.drain(..) {
                if let Some(entry) = self.roots.get_mut(slot as usize)
                    && entry.take().is_some()
                {
                    self.live_roots -= 1;
                    self.free_slots.push(slot);
                }
            }
        }

        pub(crate) fn alloc_root(&mut self, id: ExprId, pending_mutex: &Mutex<Vec<u32>>) -> u32 {
            self.drain_pending_frees(pending_mutex);
            let mut batch = RootBatch {
                roots: &mut self.roots,
                free_slots: &mut self.free_slots,
                live_roots: &mut self.live_roots,
            };
            batch.push(id)
        }

        /// Registers `id` as a live root FIRST, then checks safepoint GC (compile-time safe).
        pub(crate) fn alloc_root_and_gc(
            &mut self,
            id: ExprId,
            pending_mutex: &Mutex<Vec<u32>>,
        ) -> u32 {
            let slot = self.alloc_root(id, pending_mutex);
            self.maybe_safepoint_gc(pending_mutex);
            slot
        }

        /// Registers ALL `ids` as live roots FIRST, then checks safepoint GC (compile-time safe).
        pub(crate) fn alloc_roots_and_gc(
            &mut self,
            ids: &[ExprId],
            pending_mutex: &Mutex<Vec<u32>>,
        ) -> Vec<u32> {
            self.drain_pending_frees(pending_mutex);
            let mut batch = RootBatch {
                roots: &mut self.roots,
                free_slots: &mut self.free_slots,
                live_roots: &mut self.live_roots,
            };
            let slots = batch.push_slice(ids);
            self.maybe_safepoint_gc(pending_mutex);
            slots
        }

        /// Registers an arbitrary structured batch of roots FIRST, then checks safepoint GC.
        pub(crate) fn root_batch_and_gc<R>(
            &mut self,
            pending_mutex: &Mutex<Vec<u32>>,
            f: impl FnOnce(&mut RootBatch<'_>) -> R,
        ) -> R {
            self.drain_pending_frees(pending_mutex);
            let mut batch = RootBatch {
                roots: &mut self.roots,
                free_slots: &mut self.free_slots,
                live_roots: &mut self.live_roots,
            };
            let out = f(&mut batch);
            self.maybe_safepoint_gc(pending_mutex);
            out
        }

        #[inline]
        pub(crate) fn get_root(&self, slot: u32) -> ExprId {
            self.roots[slot as usize].expect("live Expr root slot must contain an ExprId")
        }

        #[inline]
        pub(crate) fn live_roots(&self) -> usize {
            self.live_roots
        }
    }
}

pub(crate) use inner::{PyContext, RootBatch};

pub(crate) fn default_ctx_arc() -> Arc<SharedContext> {
    static DEFAULT_CTX: OnceLock<Arc<SharedContext>> = OnceLock::new();
    Arc::clone(DEFAULT_CTX.get_or_init(|| Arc::new(SharedContext::new(None, None, None))))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_assumptions(
    commutative: Option<bool>,
    real: Option<bool>,
    positive: Option<bool>,
    nonnegative: Option<bool>,
    negative: Option<bool>,
    zero: Option<bool>,
    integer: Option<bool>,
    rational: Option<bool>,
    even: Option<bool>,
    odd: Option<bool>,
    finite: Option<bool>,
    infinite: Option<bool>,
) -> AssumptionBits {
    let mut a = AssumptionBits::default_symbol();
    if let Some(v) = commutative {
        a = a.with_commutative(TriBool::from_bool(v));
    }
    if let Some(v) = real {
        a = a.with_real(TriBool::from_bool(v));
    }
    if let Some(v) = positive {
        a = a.with_positive(TriBool::from_bool(v));
    }
    if let Some(v) = nonnegative {
        a = a.with_nonnegative(TriBool::from_bool(v));
    }
    if let Some(v) = negative {
        a = a.with_negative(TriBool::from_bool(v));
    }
    if let Some(v) = zero {
        a = a.with_zero(TriBool::from_bool(v));
    }
    if let Some(v) = integer {
        a = a.with_integer(TriBool::from_bool(v));
    }
    if let Some(v) = rational {
        a = a.with_rational(TriBool::from_bool(v));
    }
    if let Some(v) = even {
        a = a.with_even(TriBool::from_bool(v));
    }
    if let Some(v) = odd {
        a = a.with_odd(TriBool::from_bool(v));
    }
    if let Some(v) = finite {
        a = a.with_finite(TriBool::from_bool(v));
    }
    if let Some(v) = infinite {
        a = a.with_infinite(TriBool::from_bool(v));
    }
    a.with_closure()
}

/// Owned operand extracted from Python BEFORE acquiring `SharedContext::state`.
#[derive(Clone)]
pub(crate) enum PyOperand {
    Slot(u32),
    SmallInt(i64),
    BigInt(IBig),
    Float64(f64),
}

pub(crate) fn extract_py_operand_opt(
    ctx_arc: &Arc<SharedContext>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<Option<PyOperand>> {
    if let Ok(other_expr) = obj.cast::<Expr>() {
        let oref = other_expr.borrow();
        ensure_same_ctx(ctx_arc, &oref.ctx)?;
        return Ok(Some(PyOperand::Slot(oref.slot)));
    }
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "bool is not a valid rsym numeric operand",
        ));
    }
    if obj.is_instance_of::<PyInt>() {
        if let Ok(small) = obj.extract::<i64>() {
            return Ok(Some(PyOperand::SmallInt(small)));
        }
        let s: String = obj.str()?.to_str()?.to_owned();
        let big =
            IBig::from_str(&s).map_err(|e| PyValueError::new_err(format!("invalid int: {e}")))?;
        return Ok(Some(PyOperand::BigInt(big)));
    }
    if obj.is_instance_of::<PyFloat>() {
        return Ok(Some(PyOperand::Float64(obj.extract::<f64>()?)));
    }
    Ok(None)
}

pub(crate) fn extract_py_operand(
    ctx_arc: &Arc<SharedContext>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<PyOperand> {
    if let Some(op) = extract_py_operand_opt(ctx_arc, obj)? {
        return Ok(op);
    }
    Err(PyTypeError::new_err(format!(
        "unsupported operand type for rsym.Expr: {}",
        obj.get_type().name()?
    )))
}

pub(crate) fn intern_operand(guard: &mut PyContext, op: PyOperand) -> Result<ExprId, ArenaError> {
    match op {
        PyOperand::Slot(slot) => Ok(guard.get_root(slot)),
        PyOperand::SmallInt(v) => guard.arena.intern_int(v),
        PyOperand::BigInt(v) => guard.arena.intern_big_int(v),
        PyOperand::Float64(f) => guard.arena.intern_float64(f),
    }
}

pub(crate) fn extract_pairs(
    ctx_arc: &Arc<SharedContext>,
    mapping: &Bound<'_, PyAny>,
) -> PyResult<Vec<(PyOperand, PyOperand)>> {
    let mut out = Vec::new();
    if let Ok(dict) = mapping.cast::<PyDict>() {
        out.reserve(dict.len());
        for (k, v) in dict.iter() {
            out.push((extract_py_operand(ctx_arc, &k)?, extract_py_operand(ctx_arc, &v)?));
        }
        return Ok(out);
    }
    for item in mapping.try_iter()? {
        let pair = item?;
        let mut it = pair.try_iter()?;
        let k = it
            .next()
            .ok_or_else(|| PyValueError::new_err("substitution pair missing key"))??;
        let v = it
            .next()
            .ok_or_else(|| PyValueError::new_err("substitution pair missing value"))??;
        out.push((extract_py_operand(ctx_arc, &k)?, extract_py_operand(ctx_arc, &v)?));
    }
    Ok(out)
}


use crate::Context;
use crate::expr::Expr;
use crate::functions::default_context;
use crate::sets::{Eq, PySetRepr, Set};

pub(crate) fn map_matrix_err(err: rsym_matrices::MatrixError) -> PyErr {
    match err {
        rsym_matrices::MatrixError::ShapeMismatch { expected, got } => {
            PyValueError::new_err(format!("matrix shape mismatch: expected {expected}, got {got}"))
        }
        rsym_matrices::MatrixError::NotSquare { rows, cols } => {
            PyValueError::new_err(format!("matrix must be square, got ({rows}, {cols})"))
        }
        rsym_matrices::MatrixError::IndexOutOfBounds {
            row,
            col,
            rows,
            cols,
        } => PyIndexError::new_err(format!(
            "matrix index ({row}, {col}) out of bounds for shape ({rows}, {cols})"
        )),
        rsym_matrices::MatrixError::SingularMatrix => {
            PyValueError::new_err("matrix is singular (not invertible)")
        }
        rsym_matrices::MatrixError::IncompatibleSystem => {
            PyValueError::new_err("linear system has no solution")
        }
        rsym_matrices::MatrixError::NotImplemented(msg) => PyNotImplementedError::new_err(msg),
        rsym_matrices::MatrixError::Poly(e) => map_poly_err(e),
        rsym_matrices::MatrixError::Arena(e) => map_arena_err(e),
    }
}


pub(crate) fn map_poly_err(err: rsym_polys::PolyError) -> PyErr {
    match err {
        rsym_polys::PolyError::DivisionByZero => {
            PyZeroDivisionError::new_err("polynomial division by zero")
        }
        rsym_polys::PolyError::DomainError(msg) => PyValueError::new_err(msg),
        rsym_polys::PolyError::BudgetExceeded { limit } => {
            PyMemoryError::new_err(format!("polynomial work budget exceeded (limit: {limit})"))
        }
        rsym_polys::PolyError::Arena(e) => map_arena_err(e),
    }
}

pub(crate) fn extract_gens_arg(ctx: &Arc<SharedContext>, gens: &Bound<'_, PyTuple>) -> PyResult<Vec<u32>> {
    if gens.is_empty() {
        return Ok(Vec::new());
    }
    let items: Vec<Bound<'_, PyAny>> = if gens.len() == 1 {
        let first = gens.get_item(0)?;
        if first.is_instance_of::<Expr>() {
            vec![first]
        } else {
            first.try_iter()?.collect::<PyResult<_>>()?
        }
    } else {
        gens.iter().collect()
    };
    let mut slots = Vec::with_capacity(items.len());
    let mut guard = ctx.lock_state();
    for item in items {
        let e = item.cast::<Expr>()?;
        ensure_same_ctx(ctx, &e.borrow().ctx)?;
        let id = guard.get_root(e.borrow().slot);
        slots.push(guard.alloc_root(id, &ctx.pending_frees));
    }
    Ok(slots)
}

pub(crate) fn collect_expr_gens_py(arena: &Arena, exprs: &[ExprId]) -> Result<Vec<ExprId>, rsym_polys::PolyError> {
    let mut gens = Vec::new();
    let mut seen = rustc_hash::FxHashSet::default();
    let mut visited = rustc_hash::FxHashSet::default();
    let mut stack = exprs.to_vec();
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Int(_)
            | ExprNode::BigInt(_)
            | ExprNode::Rat { .. }
            | ExprNode::BigRat(_) => {}
            ExprNode::Float64(_) => {
                return Err(rsym_polys::PolyError::DomainError(
                    "floating-point coefficients are not supported in exact polynomial ops".into(),
                ));
            }
            ExprNode::Const(c) => {
                if c.is_nonfinite() {
                    return Err(rsym_polys::PolyError::DomainError(
                        "non-finite constants are not supported in polynomial ops".into(),
                    ));
                }
                if seen.insert(id) {
                    gens.push(id);
                }
            }
            ExprNode::Symbol(_) => {
                if !arena.is_commutative(id) {
                    return Err(rsym_polys::PolyError::DomainError(
                        "non-commutative symbols are not supported in groebner/reduced".into(),
                    ));
                }
                if seen.insert(id) {
                    gens.push(id);
                }
            }
            ExprNode::UnaryFn { .. } | ExprNode::NaryFn { .. } => {
                if seen.insert(id) {
                    gens.push(id);
                }
            }
            ExprNode::Add { coeff, terms } => {
                stack.push(coeff);
                for t in arena.add_terms(terms) {
                    stack.push(t.coeff);
                    stack.push(t.term);
                }
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                if !noncomm.is_empty() {
                    return Err(rsym_polys::PolyError::DomainError(
                        "non-commutative product not supported in groebner/reduced".into(),
                    ));
                }
                stack.push(coeff);
                for p in arena.pow_terms(comm) {
                    if let Some(e) = num::as_i64(arena, p.exp)
                        && e >= 0
                    {
                        stack.push(p.base);
                    } else {
                        return Err(rsym_polys::PolyError::DomainError(
                            "negative or non-integer exponent in polynomial op".into(),
                        ));
                    }
                }
            }
            ExprNode::Pow { base, exp } => {
                if let Some(e) = num::as_i64(arena, exp)
                    && e >= 0
                {
                    stack.push(base);
                } else {
                    return Err(rsym_polys::PolyError::DomainError(
                        "negative or non-integer exponent in polynomial op".into(),
                    ));
                }
            }
        }
    }
    Ok(gens)
}


pub(crate) fn extract_eq_or_expr(
    ctx: &Arc<SharedContext>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<(PyOperand, Option<PyOperand>)> {
    if let Ok(eq) = obj.cast::<Eq>() {
        let er = eq.borrow();
        ensure_same_ctx(ctx, &er.ctx)?;
        return Ok((PyOperand::Slot(er.lhs_slot), Some(PyOperand::Slot(er.rhs_slot))));
    }
    Ok((extract_py_operand(ctx, obj)?, None))
}


pub(crate) fn find_ctx_for_integral(expr: &Bound<'_, PyAny>, limits: &Bound<'_, PyTuple>) -> Context {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        };
    }
    for item in limits.iter() {
        if let Ok(e) = item.cast::<Expr>() {
            return Context {
                inner: Arc::clone(&e.borrow().ctx),
            };
        }
        if let Ok(t) = item.cast::<PyTuple>()
            && let Ok(first) = t.get_item(0)
            && let Ok(e) = first.cast::<Expr>()
        {
            return Context {
                inner: Arc::clone(&e.borrow().ctx),
            };
        }
    }
    default_context()
}

#[allow(clippy::type_complexity)]
pub(crate) fn extract_integral_limits(
    ctx: &Arc<SharedContext>,
    limits: &Bound<'_, PyTuple>,
) -> PyResult<Vec<(PyOperand, Option<(PyOperand, PyOperand)>)>> {
    let mut out = Vec::with_capacity(limits.len());
    for item in limits.iter() {
        if let Ok(t) = item.cast::<PyTuple>() {
            match t.len() {
                1 => {
                    let v = t.get_item(0)?;
                    let v_op = extract_py_operand(ctx, &v)?;
                    out.push((v_op, None));
                }
                3 => {
                    let v = t.get_item(0)?;
                    let lo = t.get_item(1)?;
                    let hi = t.get_item(2)?;
                    let v_op = extract_py_operand(ctx, &v)?;
                    let lo_op = extract_py_operand(ctx, &lo)?;
                    let hi_op = extract_py_operand(ctx, &hi)?;
                    out.push((v_op, Some((lo_op, hi_op))));
                }
                _ => {
                    return Err(PyValueError::new_err(
                        "integral limit tuple must be (var,) or (var, lo, hi)",
                    ));
                }
            }
        } else {
            let v_op = extract_py_operand(ctx, &item)?;
            out.push((v_op, None));
        }
    }
    Ok(out)
}


// ---------------------------------------------------------------------------
// Phase 4A: `Eq`, `Set`, `CRootOf`, `linsolve`, `roots`, `real_roots`,
// `solve`, `solveset`, `nonlinsolve`
// ---------------------------------------------------------------------------

pub(crate) enum EqOperand {
    Expr(PyOperand),
    Diff(PyOperand, PyOperand),
}

pub(crate) fn extract_eq_or_expr_item(ctx: &Arc<SharedContext>, obj: &Bound<'_, PyAny>) -> PyResult<EqOperand> {
    if let Ok(eq) = obj.cast::<Eq>() {
        let er = eq.borrow();
        ensure_same_ctx(ctx, &er.ctx)?;
        return Ok(EqOperand::Diff(
            PyOperand::Slot(er.lhs_slot),
            PyOperand::Slot(er.rhs_slot),
        ));
    }
    Ok(EqOperand::Expr(extract_py_operand(ctx, obj)?))
}

pub(crate) fn extract_eq_or_expr_list(
    ctx: &Arc<SharedContext>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<Vec<EqOperand>> {
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        out.push(extract_eq_or_expr_item(ctx, &item?)?);
    }
    Ok(out)
}

pub(crate) fn extract_var_tuple(ctx: &Arc<SharedContext>, vars: &Bound<'_, PyTuple>) -> PyResult<Vec<PyOperand>> {
    if vars.len() == 1 {
        let first = vars.get_item(0)?;
        if !first.is_instance_of::<Expr>() && first.try_iter().is_ok() {
            let mut out = Vec::new();
            for item in first.try_iter()? {
                out.push(extract_py_operand(ctx, &item?)?);
            }
            return Ok(out);
        }
    }
    let mut out = Vec::with_capacity(vars.len());
    for item in vars.iter() {
        out.push(extract_py_operand(ctx, &item)?);
    }
    Ok(out)
}

pub(crate) fn intern_eq_operand(guard: &mut PyContext, op: EqOperand) -> Result<ExprId, ArenaError> {
    match op {
        EqOperand::Expr(o) => intern_operand(guard, o),
        EqOperand::Diff(l, r) => {
            let lid = intern_operand(guard, l)?;
            let rid = intern_operand(guard, r)?;
            guard.arena.sub(lid, rid)
        }
    }
}

pub(crate) fn parse_domain_arg(domain: Option<&Bound<'_, PyAny>>) -> PyResult<rsym_solvers::Domain> {
    let Some(d) = domain else {
        return Ok(rsym_solvers::Domain::Complexes);
    };
    if let Ok(s) = d.cast::<Set>() {
        return match s.borrow().repr {
            PySetRepr::Reals => Ok(rsym_solvers::Domain::Reals),
            PySetRepr::Complexes => Ok(rsym_solvers::Domain::Complexes),
            _ => Err(PyValueError::new_err(
                "solveset domain must be rsym.Reals or rsym.Complexes",
            )),
        };
    }
    if let Ok(name) = d.extract::<String>() {
        return match name.as_str() {
            "Reals" | "R" | "real" => Ok(rsym_solvers::Domain::Reals),
            "Complexes" | "C" | "complex" => Ok(rsym_solvers::Domain::Complexes),
            other => Err(PyValueError::new_err(format!("unknown domain: {other}"))),
        };
    }
    Err(PyTypeError::new_err(
        "solveset domain must be rsym.Reals, rsym.Complexes, or string",
    ))
}

