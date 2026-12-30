//! PyO3 bindings for `rsym`.
//!
//! Deadlock-free memory & concurrency model (ADR-001 Rev 2 + Week 1/2):
//! - `SharedContext` holds two strictly ordered locks: `state -> pending_frees`.
//! - `Expr::drop` ONLY locks `pending_frees` — it NEVER locks `state`.
//! - ZERO Python C-API calls execute while holding `state`:
//!   - `to_sympy` snapshots the DAG iteratively into an owned `Vec<SnapNode>`, drops `state`, then builds SymPy objects.
//!   - `from_sympy` walks the SymPy tree into an owned `Vec<PyAstNode>`, then locks `state` once to lower.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::str::FromStr;
use std::sync::{Arc, Mutex, OnceLock};

use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{
    PyAssertionError, PyIndexError, PyMemoryError, PyNotImplementedError, PyTypeError,
    PyValueError, PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyDict, PyFloat, PyInt, PySlice, PyTuple};
use rsym_core::{
    Arena, ArenaError, AssumptionBits, ExprId, ExprMeta, ExprNode, MathConst, NaryOp, TriBool,
    UnaryOp, num, parser,
};
use rustc_hash::FxHashMap;

fn map_simplify_err(err: rsym_simplify::SimplifyError) -> PyErr {
    match err {
        rsym_simplify::SimplifyError::BudgetExceeded { kind, limit } => {
            PyMemoryError::new_err(format!("simplify budget exceeded ({kind}, limit: {limit})"))
        }
        rsym_simplify::SimplifyError::InvalidArgument(msg) => PyValueError::new_err(msg),
        rsym_simplify::SimplifyError::Poly(e) => map_poly_err(e),
        rsym_simplify::SimplifyError::Arena(e) => map_arena_err(e),
    }
}

fn map_calculus_err(err: rsym_calculus::CalculusError) -> PyErr {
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

fn find_free_symbols(arena: &Arena, root: ExprId) -> Vec<ExprId> {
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

fn map_arena_err(err: ArenaError) -> PyErr {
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
fn ensure_same_ctx(a: &Arc<SharedContext>, b: &Arc<SharedContext>) -> PyResult<()> {
    if Arc::ptr_eq(a, b) {
        Ok(())
    } else {
        Err(PyValueError::new_err(
            "cannot combine rsym.Expr objects from different Context instances",
        ))
    }
}

struct SharedContext {
    state: Mutex<PyContext>,
    pending_frees: Mutex<Vec<u32>>,
}

impl SharedContext {
    fn new(
        max_nodes: Option<usize>,
        max_pool_entries: Option<usize>,
        gc_threshold: Option<usize>,
    ) -> Self {
        Self {
            state: Mutex::new(PyContext::new(max_nodes, max_pool_entries, gc_threshold)),
            pending_frees: Mutex::new(Vec::new()),
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, PyContext> {
        self.state.lock().expect("Context mutex poisoned")
    }

    fn lock_and_drain(&self) -> std::sync::MutexGuard<'_, PyContext> {
        let mut guard = self.lock_state();
        guard.drain_pending_frees(&self.pending_frees);
        guard
    }

    fn enqueue_free(&self, slot: u32) {
        if let Ok(mut pending) = self.pending_frees.lock() {
            pending.push(slot);
        }
    }
}

struct PyContext {
    arena: Arena,
    roots: Vec<Option<ExprId>>,
    free_slots: Vec<u32>,
    live_roots: usize,
    gc_threshold: Option<usize>,
    next_gc_trigger: usize,
}

impl PyContext {
    fn new(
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

    /// Top-level safepoint GC hook (NEVER called inside `intern_*` or Rust algorithms).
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

    fn run_gc(&mut self, pending_mutex: &Mutex<Vec<u32>>) -> rsym_core::GcStats {
        self.drain_pending_frees(pending_mutex);
        let stats = self.arena.gc(&mut self.roots);
        if let Some(base) = self.gc_threshold {
            self.next_gc_trigger = base.max(stats.nodes_after.saturating_mul(2));
        }
        stats
    }

    fn drain_pending_frees(&mut self, pending_mutex: &Mutex<Vec<u32>>) {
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

    fn alloc_root(&mut self, id: ExprId, pending_mutex: &Mutex<Vec<u32>>) -> u32 {
        self.drain_pending_frees(pending_mutex);
        self.live_roots += 1;
        if let Some(slot) = self.free_slots.pop() {
            self.roots[slot as usize] = Some(id);
            slot
        } else {
            let slot = u32::try_from(self.roots.len()).expect("root slot table overflow");
            self.roots.push(Some(id));
            slot
        }
    }

    #[inline]
    fn get_root(&self, slot: u32) -> ExprId {
        self.roots[slot as usize].expect("live Expr root slot must contain an ExprId")
    }
}

fn default_ctx_arc() -> Arc<SharedContext> {
    static DEFAULT_CTX: OnceLock<Arc<SharedContext>> = OnceLock::new();
    Arc::clone(DEFAULT_CTX.get_or_init(|| Arc::new(SharedContext::new(None, None, None))))
}

#[allow(clippy::too_many_arguments)]
fn build_assumptions(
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
enum PyOperand {
    Slot(u32),
    SmallInt(i64),
    BigInt(IBig),
    Float64(f64),
}

fn extract_py_operand_opt(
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

fn extract_py_operand(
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

fn intern_operand(guard: &mut PyContext, op: PyOperand) -> Result<ExprId, ArenaError> {
    match op {
        PyOperand::Slot(slot) => Ok(guard.get_root(slot)),
        PyOperand::SmallInt(v) => guard.arena.intern_int(v),
        PyOperand::BigInt(v) => guard.arena.intern_big_int(v),
        PyOperand::Float64(f) => guard.arena.intern_float64(f),
    }
}

fn extract_pairs(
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

/// Owned snapshot node extracted under `state` lock so SymPy construction runs lock-free.
enum SnapNode {
    Int(i64),
    Rat(i64, u64),
    BigInt(String),
    BigRat(String, String),
    Float64(f64),
    Const(MathConst),
    Symbol { name: String, assumptions: AssumptionBits },
    Pow(u32, u32),
    Mul(Vec<u32>),
    Add(Vec<u32>),
    UnaryFn(UnaryOp, u32),
    NaryFn(NaryOp, Vec<u32>),
}

/// Iterative post-order DAG snapshot (stack-overflow-safe on arbitrarily deep DAGs).
fn snapshot_dag_iter(arena: &Arena, root: ExprId) -> (Vec<SnapNode>, u32) {
    let mut memo: FxHashMap<ExprId, u32> = FxHashMap::default();
    let mut out: Vec<SnapNode> = Vec::new();
    let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];

    while let Some((id, visited)) = stack.pop() {
        if memo.contains_key(&id) {
            continue;
        }
        if !visited {
            match *arena.node(id) {
                ExprNode::Int(_)
                | ExprNode::Rat { .. }
                | ExprNode::BigInt(_)
                | ExprNode::BigRat(_)
                | ExprNode::Float64(_)
                | ExprNode::Const(_)
                | ExprNode::Symbol(_) => {
                    stack.push((id, true));
                }
                ExprNode::Pow { base, exp } => {
                    stack.push((id, true));
                    stack.push((exp, false));
                    stack.push((base, false));
                }
                ExprNode::UnaryFn { arg, .. } => {
                    stack.push((id, true));
                    stack.push((arg, false));
                }
                ExprNode::NaryFn { args, .. } => {
                    stack.push((id, true));
                    for &a in arena.expr_args(args).iter().rev() {
                        stack.push((a, false));
                    }
                }
                ExprNode::Add { coeff, terms } => {
                    stack.push((id, true));
                    for t in arena.add_terms(terms).iter().rev() {
                        stack.push((t.term, false));
                        stack.push((t.coeff, false));
                    }
                    stack.push((coeff, false));
                }
                ExprNode::Mul {
                    coeff,
                    comm,
                    noncomm,
                } => {
                    stack.push((id, true));
                    for &nc in arena.expr_args(noncomm).iter().rev() {
                        stack.push((nc, false));
                    }
                    for p in arena.pow_terms(comm).iter().rev() {
                        stack.push((p.exp, false));
                        stack.push((p.base, false));
                    }
                    stack.push((coeff, false));
                }
            }
            continue;
        }

        let snap = match *arena.node(id) {
            ExprNode::Int(v) => SnapNode::Int(v),
            ExprNode::Rat { num, den } => SnapNode::Rat(num, den.get()),
            ExprNode::BigInt(bid) => SnapNode::BigInt(arena.big_int(bid).to_string()),
            ExprNode::BigRat(rid) => {
                let r = arena.big_rat(rid);
                SnapNode::BigRat(r.numerator().to_string(), r.denominator().to_string())
            }
            ExprNode::Float64(bits) => SnapNode::Float64(f64::from_bits(bits)),
            ExprNode::Const(c) => SnapNode::Const(c),
            ExprNode::Symbol(sid) => {
                let data = arena.symbol_data(sid);
                SnapNode::Symbol {
                    name: data.name.to_string(),
                    assumptions: data.assumptions,
                }
            }
            ExprNode::Pow { base, exp } => SnapNode::Pow(memo[&base], memo[&exp]),
            ExprNode::UnaryFn { op, arg } => SnapNode::UnaryFn(op, memo[&arg]),
            ExprNode::NaryFn { op, args } => {
                let mapped = arena.expr_args(args).iter().map(|a| memo[a]).collect();
                SnapNode::NaryFn(op, mapped)
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } => {
                let mut args = Vec::with_capacity(1 + comm.len as usize + noncomm.len as usize);
                if !num::is_exact_one(arena, coeff) {
                    args.push(memo[&coeff]);
                }
                for p in arena.pow_terms(comm) {
                    if num::is_exact_one(arena, p.exp) {
                        args.push(memo[&p.base]);
                    } else {
                        let pow_idx = out.len() as u32;
                        out.push(SnapNode::Pow(memo[&p.base], memo[&p.exp]));
                        args.push(pow_idx);
                    }
                }
                for &nc in arena.expr_args(noncomm) {
                    args.push(memo[&nc]);
                }
                SnapNode::Mul(args)
            }
            ExprNode::Add { coeff, terms } => {
                let mut args = Vec::with_capacity(1 + terms.len as usize);
                if !num::is_exact_zero(arena, coeff) {
                    args.push(memo[&coeff]);
                }
                for t in arena.add_terms(terms) {
                    if num::is_exact_one(arena, t.coeff) {
                        args.push(memo[&t.term]);
                    } else if let ExprNode::Mul {
                        coeff: mc,
                        comm,
                        noncomm,
                    } = *arena.node(t.term)
                        && num::is_exact_one(arena, mc)
                    {
                        let mut margs =
                            Vec::with_capacity(1 + comm.len as usize + noncomm.len as usize);
                        margs.push(memo[&t.coeff]);
                        for p in arena.pow_terms(comm) {
                            if num::is_exact_one(arena, p.exp) {
                                margs.push(memo[&p.base]);
                            } else {
                                let pow_idx = out.len() as u32;
                                out.push(SnapNode::Pow(memo[&p.base], memo[&p.exp]));
                                margs.push(pow_idx);
                            }
                        }
                        for &nc in arena.expr_args(noncomm) {
                            margs.push(memo[&nc]);
                        }
                        let mul_idx = out.len() as u32;
                        out.push(SnapNode::Mul(margs));
                        args.push(mul_idx);
                    } else {
                        let mul_idx = out.len() as u32;
                        out.push(SnapNode::Mul(vec![memo[&t.coeff], memo[&t.term]]));
                        args.push(mul_idx);
                    }
                }
                SnapNode::Add(args)
            }
        };

        let idx = out.len() as u32;
        out.push(snap);
        memo.insert(id, idx);
    }

    let root_idx = memo[&root];
    (out, root_idx)
}

struct SymPySingletons<'py> {
    add_cls: Bound<'py, PyAny>,
    mul_cls: Bound<'py, PyAny>,
    pow_cls: Bound<'py, PyAny>,
    integer_cls: Bound<'py, PyAny>,
    rational_cls: Bound<'py, PyAny>,
    float_cls: Bound<'py, PyAny>,
    symbol_cls: Bound<'py, PyAny>,
    sin_cls: Bound<'py, PyAny>,
    cos_cls: Bound<'py, PyAny>,
    tan_cls: Bound<'py, PyAny>,
    exp_cls: Bound<'py, PyAny>,
    log_cls: Bound<'py, PyAny>,
    abs_cls: Bound<'py, PyAny>,
    sinh_cls: Bound<'py, PyAny>,
    cosh_cls: Bound<'py, PyAny>,
    tanh_cls: Bound<'py, PyAny>,
    asin_cls: Bound<'py, PyAny>,
    acos_cls: Bound<'py, PyAny>,
    atan_cls: Bound<'py, PyAny>,
    sign_cls: Bound<'py, PyAny>,
    cot_cls: Bound<'py, PyAny>,
    order_cls: Bound<'py, PyAny>,
    accum_bounds_cls: Bound<'py, PyAny>,
    atan2_cls: Bound<'py, PyAny>,
    min_cls: Bound<'py, PyAny>,
    max_cls: Bound<'py, PyAny>,
    deriv_cls: Bound<'py, PyAny>,
    s_i: Bound<'py, PyAny>,
    s_pi: Bound<'py, PyAny>,
    s_e: Bound<'py, PyAny>,
    s_oo: Bound<'py, PyAny>,
    s_neg_oo: Bound<'py, PyAny>,
    s_zoo: Bound<'py, PyAny>,
    s_nan: Bound<'py, PyAny>,
}

impl<'py> SymPySingletons<'py> {
    fn load(py: Python<'py>) -> PyResult<Self> {
        let sympy = py.import("sympy")?;
        let s = sympy.getattr("S")?;
        Ok(Self {
            add_cls: sympy.getattr("Add")?,
            mul_cls: sympy.getattr("Mul")?,
            pow_cls: sympy.getattr("Pow")?,
            integer_cls: sympy.getattr("Integer")?,
            rational_cls: sympy.getattr("Rational")?,
            float_cls: sympy.getattr("Float")?,
            symbol_cls: sympy.getattr("Symbol")?,
            sin_cls: sympy.getattr("sin")?,
            cos_cls: sympy.getattr("cos")?,
            tan_cls: sympy.getattr("tan")?,
            exp_cls: sympy.getattr("exp")?,
            log_cls: sympy.getattr("log")?,
            abs_cls: sympy.getattr("Abs")?,
            sinh_cls: sympy.getattr("sinh")?,
            cosh_cls: sympy.getattr("cosh")?,
            tanh_cls: sympy.getattr("tanh")?,
            asin_cls: sympy.getattr("asin")?,
            acos_cls: sympy.getattr("acos")?,
            atan_cls: sympy.getattr("atan")?,
            sign_cls: sympy.getattr("sign")?,
            cot_cls: sympy.getattr("cot")?,
            order_cls: sympy.getattr("Order")?,
            accum_bounds_cls: sympy.getattr("AccumBounds")?,
            atan2_cls: sympy.getattr("atan2")?,
            min_cls: sympy.getattr("Min")?,
            max_cls: sympy.getattr("Max")?,
            deriv_cls: sympy.getattr("Derivative")?,
            s_i: s.getattr("ImaginaryUnit")?,
            s_pi: s.getattr("Pi")?,
            s_e: s.getattr("Exp1")?,
            s_oo: s.getattr("Infinity")?,
            s_neg_oo: s.getattr("NegativeInfinity")?,
            s_zoo: s.getattr("ComplexInfinity")?,
            s_nan: s.getattr("NaN")?,
        })
    }

    fn unary_cls(&self, op: UnaryOp) -> &Bound<'py, PyAny> {
        match op {
            UnaryOp::Sin => &self.sin_cls,
            UnaryOp::Cos => &self.cos_cls,
            UnaryOp::Tan => &self.tan_cls,
            UnaryOp::Exp => &self.exp_cls,
            UnaryOp::Log => &self.log_cls,
            UnaryOp::Abs => &self.abs_cls,
            UnaryOp::Sinh => &self.sinh_cls,
            UnaryOp::Cosh => &self.cosh_cls,
            UnaryOp::Tanh => &self.tanh_cls,
            UnaryOp::Asin => &self.asin_cls,
            UnaryOp::Acos => &self.acos_cls,
            UnaryOp::Atan => &self.atan_cls,
            UnaryOp::Sign => &self.sign_cls,
        }
    }
}

fn build_sympy_from_snapshot<'py>(
    py: Python<'py>,
    nodes: &[SnapNode],
    root: u32,
    sp: &SymPySingletons<'py>,
    evaluate: bool,
) -> PyResult<Py<PyAny>> {
    let mut built: Vec<Option<Py<PyAny>>> = (0..nodes.len()).map(|_| None).collect();
    for (idx, node) in nodes.iter().enumerate() {
        let obj: Py<PyAny> = match node {
            SnapNode::Int(v) => sp.integer_cls.call1((*v,))?.unbind(),
            SnapNode::Rat(n, d) => sp.rational_cls.call1((*n, *d))?.unbind(),
            SnapNode::BigInt(s) => sp.integer_cls.call1((s.as_str(),))?.unbind(),
            SnapNode::BigRat(n, d) => sp.rational_cls.call1((n.as_str(), d.as_str()))?.unbind(),
            SnapNode::Float64(v) => sp.float_cls.call1((*v,))?.unbind(),
            SnapNode::Const(c) => match c {
                MathConst::Pi => sp.s_pi.clone().unbind(),
                MathConst::E => sp.s_e.clone().unbind(),
                MathConst::I => sp.s_i.clone().unbind(),
                MathConst::Inf => sp.s_oo.clone().unbind(),
                MathConst::NegInf => sp.s_neg_oo.clone().unbind(),
                MathConst::Zoo => sp.s_zoo.clone().unbind(),
                MathConst::NaN => sp.s_nan.clone().unbind(),
            },
            SnapNode::Symbol { name, assumptions } => {
                let kwargs = PyDict::new(py);
                kwargs.set_item("commutative", assumptions.is_commutative())?;
                if let Some(v) = assumptions.real().as_option() {
                    kwargs.set_item("real", v)?;
                }
                if let Some(v) = assumptions.positive().as_option() {
                    kwargs.set_item("positive", v)?;
                }
                if let Some(v) = assumptions.nonnegative().as_option() {
                    kwargs.set_item("nonnegative", v)?;
                }
                if let Some(v) = assumptions.negative().as_option() {
                    kwargs.set_item("negative", v)?;
                }
                if let Some(v) = assumptions.zero().as_option() {
                    kwargs.set_item("zero", v)?;
                }
                if let Some(v) = assumptions.integer().as_option() {
                    kwargs.set_item("integer", v)?;
                }
                if let Some(v) = assumptions.rational().as_option() {
                    kwargs.set_item("rational", v)?;
                }
                if let Some(v) = assumptions.even().as_option() {
                    kwargs.set_item("even", v)?;
                }
                if let Some(v) = assumptions.odd().as_option() {
                    kwargs.set_item("odd", v)?;
                }
                sp.symbol_cls.call((name.as_str(),), Some(&kwargs))?.unbind()
            }
            SnapNode::Pow(b, e) => {
                let bo = built[*b as usize].as_ref().unwrap().clone_ref(py);
                let eo = built[*e as usize].as_ref().unwrap().clone_ref(py);
                let kwargs = PyDict::new(py);
                kwargs.set_item("evaluate", evaluate)?;
                sp.pow_cls.call((bo, eo), Some(&kwargs))?.unbind()
            }
            SnapNode::Mul(args) => {
                let py_args: Vec<Py<PyAny>> = args
                    .iter()
                    .map(|&i| built[i as usize].as_ref().unwrap().clone_ref(py))
                    .collect();
                let tuple = PyTuple::new(py, py_args)?;
                let kwargs = PyDict::new(py);
                kwargs.set_item("evaluate", evaluate)?;
                sp.mul_cls.call(tuple, Some(&kwargs))?.unbind()
            }
            SnapNode::Add(args) => {
                let py_args: Vec<Py<PyAny>> = args
                    .iter()
                    .map(|&i| built[i as usize].as_ref().unwrap().clone_ref(py))
                    .collect();
                let tuple = PyTuple::new(py, py_args)?;
                let kwargs = PyDict::new(py);
                kwargs.set_item("evaluate", evaluate)?;
                sp.add_cls.call(tuple, Some(&kwargs))?.unbind()
            }
            SnapNode::UnaryFn(op, arg) => {
                let ao = built[*arg as usize].as_ref().unwrap().clone_ref(py);
                let kwargs = PyDict::new(py);
                kwargs.set_item("evaluate", evaluate)?;
                sp.unary_cls(*op).call((ao,), Some(&kwargs))?.unbind()
            }
            SnapNode::NaryFn(op, args) => {
                let py_args: Vec<Py<PyAny>> = args
                    .iter()
                    .map(|&i| built[i as usize].as_ref().unwrap().clone_ref(py))
                    .collect();
                match op {
                    NaryOp::Order => match py_args.len() {
                        1 => sp.order_cls.call1((py_args[0].clone_ref(py),))?.unbind(),
                        3 => {
                            let vp = (py_args[1].clone_ref(py), py_args[2].clone_ref(py));
                            sp.order_cls.call1((py_args[0].clone_ref(py), vp))?.unbind()
                        }
                        _ => {
                            return Err(PyValueError::new_err("Order expects 1 or 3 arguments"));
                        }
                    },
                    NaryOp::AccumBounds => sp
                        .accum_bounds_cls
                        .call1((py_args[0].clone_ref(py), py_args[1].clone_ref(py)))?
                        .unbind(),
                    _ => {
                        let tuple = PyTuple::new(py, py_args)?;
                        let kwargs = PyDict::new(py);
                        kwargs.set_item("evaluate", evaluate)?;
                        match op {
                            NaryOp::Atan2 => sp.atan2_cls.call(tuple, Some(&kwargs))?.unbind(),
                            NaryOp::Min => sp.min_cls.call(tuple, Some(&kwargs))?.unbind(),
                            NaryOp::Max => sp.max_cls.call(tuple, Some(&kwargs))?.unbind(),
                            NaryOp::Derivative => sp.deriv_cls.call(tuple, Some(&kwargs))?.unbind(),
                            NaryOp::Order | NaryOp::AccumBounds => unreachable!(),
                            NaryOp::User(_) => {
                                return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                                    "user function export not implemented",
                                ));
                            }
                        }
                    }
                }
            }
        };
        built[idx] = Some(obj);
    }
    Ok(built[root as usize].take().unwrap())
}

enum PyAstNode {
    SmallInt(i64),
    BigInt(IBig),
    SmallRat(i64, i64),
    BigRat(RBig),
    Float64(f64),
    Const(MathConst),
    Symbol { name: String, assumptions: AssumptionBits },
    Add(Vec<u32>),
    Mul(Vec<u32>),
    Pow(u32, u32),
    UnaryFn(UnaryOp, u32),
    NaryFn(NaryOp, Vec<u32>),
}

fn read_opt_bool(obj: &Bound<'_, PyAny>, attr: &str) -> PyResult<Option<bool>> {
    let val = obj.getattr(attr)?;
    if val.is_none() {
        Ok(None)
    } else {
        Ok(Some(val.extract::<bool>()?))
    }
}

fn capture_sympy_ir<'py>(
    obj: &Bound<'py, PyAny>,
    sp: &SymPySingletons<'py>,
    memo: &mut FxHashMap<usize, u32>,
    out: &mut Vec<PyAstNode>,
) -> PyResult<u32> {
    let ptr = obj.as_ptr() as usize;
    if let Some(&idx) = memo.get(&ptr) {
        return Ok(idx);
    }

    let node = if obj.is(&sp.s_i) {
        PyAstNode::Const(MathConst::I)
    } else if obj.is(&sp.s_pi) {
        PyAstNode::Const(MathConst::Pi)
    } else if obj.is(&sp.s_e) {
        PyAstNode::Const(MathConst::E)
    } else if obj.is(&sp.s_oo) {
        PyAstNode::Const(MathConst::Inf)
    } else if obj.is(&sp.s_neg_oo) {
        PyAstNode::Const(MathConst::NegInf)
    } else if obj.is(&sp.s_zoo) {
        PyAstNode::Const(MathConst::Zoo)
    } else if obj.is(&sp.s_nan) {
        PyAstNode::Const(MathConst::NaN)
    } else if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err("cannot convert bool to rsym.Expr"));
    } else if obj.is_instance_of::<PyInt>() || obj.is_instance(&sp.integer_cls)? {
        if let Ok(small) = obj.extract::<i64>() {
            PyAstNode::SmallInt(small)
        } else {
            let s: String = obj.str()?.to_str()?.to_owned();
            let big =
                IBig::from_str(&s).map_err(|e| PyValueError::new_err(format!("invalid int: {e}")))?;
            PyAstNode::BigInt(big)
        }
    } else if obj.is_instance_of::<PyFloat>() {
        PyAstNode::Float64(obj.extract::<f64>()?)
    } else if obj.is_instance(&sp.rational_cls)? {
        let p_obj = obj.getattr("p")?;
        let q_obj = obj.getattr("q")?;
        if let (Ok(p), Ok(q)) = (p_obj.extract::<i64>(), q_obj.extract::<i64>()) {
            PyAstNode::SmallRat(p, q)
        } else {
            let ps: String = p_obj.str()?.to_str()?.to_owned();
            let qs: String = q_obj.str()?.to_str()?.to_owned();
            let p = IBig::from_str(&ps)
                .map_err(|e| PyValueError::new_err(format!("invalid rational p: {e}")))?;
            let q = UBig::from_str(&qs)
                .map_err(|e| PyValueError::new_err(format!("invalid rational q: {e}")))?;
            PyAstNode::BigRat(RBig::from_parts(p, q))
        }
    } else if obj.is_instance(&sp.float_cls)? {
        PyAstNode::Float64(obj.call_method0("__float__")?.extract::<f64>()?)
    } else if obj.is_instance(&sp.symbol_cls)? {
        let name: String = obj.getattr("name")?.extract()?;
        let assumptions = build_assumptions(
            read_opt_bool(obj, "is_commutative")?,
            read_opt_bool(obj, "is_real")?,
            read_opt_bool(obj, "is_positive")?,
            read_opt_bool(obj, "is_nonnegative")?,
            read_opt_bool(obj, "is_negative")?,
            read_opt_bool(obj, "is_zero")?,
            read_opt_bool(obj, "is_integer")?,
            read_opt_bool(obj, "is_rational")?,
            read_opt_bool(obj, "is_even")?,
            read_opt_bool(obj, "is_odd")?,
            read_opt_bool(obj, "is_finite")?,
            read_opt_bool(obj, "is_infinite")?,
        );
        PyAstNode::Symbol { name, assumptions }
    } else if obj.is_instance(&sp.add_cls)? {
        let py_args = obj.getattr("args")?;
        let mut args = Vec::with_capacity(py_args.len()?);
        for item in py_args.try_iter()? {
            args.push(capture_sympy_ir(&item?, sp, memo, out)?);
        }
        PyAstNode::Add(args)
    } else if obj.is_instance(&sp.mul_cls)? {
        let py_args = obj.getattr("args")?;
        let mut args = Vec::with_capacity(py_args.len()?);
        for item in py_args.try_iter()? {
            args.push(capture_sympy_ir(&item?, sp, memo, out)?);
        }
        PyAstNode::Mul(args)
    } else if obj.is_instance(&sp.pow_cls)? {
        let py_args = obj.getattr("args")?;
        let mut it = py_args.try_iter()?;
        let b_obj = it.next().ok_or_else(|| PyValueError::new_err("Pow missing base"))??;
        let e_obj = it.next().ok_or_else(|| PyValueError::new_err("Pow missing exp"))??;
        let b = capture_sympy_ir(&b_obj, sp, memo, out)?;
        let e = capture_sympy_ir(&e_obj, sp, memo, out)?;
        PyAstNode::Pow(b, e)
    } else if obj.is_instance(&sp.atan2_cls)? {
        let py_args = obj.getattr("args")?;
        let mut args = Vec::with_capacity(2);
        for item in py_args.try_iter()? {
            args.push(capture_sympy_ir(&item?, sp, memo, out)?);
        }
        PyAstNode::NaryFn(NaryOp::Atan2, args)
    } else if obj.is_instance(&sp.min_cls)? {
        let py_args = obj.getattr("args")?;
        let mut args = Vec::with_capacity(py_args.len()?);
        for item in py_args.try_iter()? {
            args.push(capture_sympy_ir(&item?, sp, memo, out)?);
        }
        PyAstNode::NaryFn(NaryOp::Min, args)
    } else if obj.is_instance(&sp.max_cls)? {
        let py_args = obj.getattr("args")?;
        let mut args = Vec::with_capacity(py_args.len()?);
        for item in py_args.try_iter()? {
            args.push(capture_sympy_ir(&item?, sp, memo, out)?);
        }
        PyAstNode::NaryFn(NaryOp::Max, args)
    } else if obj.is_instance(&sp.deriv_cls)? {
        let expr_id = capture_sympy_ir(&obj.getattr("expr")?, sp, memo, out)?;
        let mut args = vec![expr_id];
        for vpair in obj.getattr("variable_count")?.try_iter()? {
            let vp = vpair?;
            let var_obj = vp.get_item(0)?;
            let count: usize = vp.get_item(1)?.extract()?;
            let v_id = capture_sympy_ir(&var_obj, sp, memo, out)?;
            for _ in 0..count {
                args.push(v_id);
            }
        }
        PyAstNode::NaryFn(NaryOp::Derivative, args)
    } else if obj.is_instance(&sp.order_cls)? {
        let expr_id = capture_sympy_ir(&obj.getattr("expr")?, sp, memo, out)?;
        let vars = obj.getattr("variables")?;
        let point = obj.getattr("point")?;
        let vars_len: usize = vars.len()?;
        if vars_len == 1 {
            let p0 = point.get_item(0)?;
            let is_zero = p0.eq(0)?;
            if !is_zero {
                let v_id = capture_sympy_ir(&vars.get_item(0)?, sp, memo, out)?;
                let p_id = capture_sympy_ir(&p0, sp, memo, out)?;
                PyAstNode::NaryFn(NaryOp::Order, vec![expr_id, v_id, p_id])
            } else {
                PyAstNode::NaryFn(NaryOp::Order, vec![expr_id])
            }
        } else {
            PyAstNode::NaryFn(NaryOp::Order, vec![expr_id])
        }
    } else if obj.is_instance(&sp.accum_bounds_cls)? {
        let lo = capture_sympy_ir(&obj.getattr("min")?, sp, memo, out)?;
        let hi = capture_sympy_ir(&obj.getattr("max")?, sp, memo, out)?;
        PyAstNode::NaryFn(NaryOp::AccumBounds, vec![lo, hi])
    } else if obj.is_instance(&sp.cot_cls)? {
        let arg_obj = obj.getattr("args")?.get_item(0)?;
        let a = capture_sympy_ir(&arg_obj, sp, memo, out)?;
        let c_idx = out.len() as u32;
        out.push(PyAstNode::UnaryFn(UnaryOp::Cos, a));
        let s_idx = out.len() as u32;
        out.push(PyAstNode::UnaryFn(UnaryOp::Sin, a));
        let neg1_idx = out.len() as u32;
        out.push(PyAstNode::SmallInt(-1));
        let inv_s_idx = out.len() as u32;
        out.push(PyAstNode::Pow(s_idx, neg1_idx));
        PyAstNode::Mul(vec![c_idx, inv_s_idx])
    } else {
        let unary_ops = [
            (UnaryOp::Sin, &sp.sin_cls),
            (UnaryOp::Cos, &sp.cos_cls),
            (UnaryOp::Tan, &sp.tan_cls),
            (UnaryOp::Exp, &sp.exp_cls),
            (UnaryOp::Log, &sp.log_cls),
            (UnaryOp::Abs, &sp.abs_cls),
            (UnaryOp::Sinh, &sp.sinh_cls),
            (UnaryOp::Cosh, &sp.cosh_cls),
            (UnaryOp::Tanh, &sp.tanh_cls),
            (UnaryOp::Asin, &sp.asin_cls),
            (UnaryOp::Acos, &sp.acos_cls),
            (UnaryOp::Atan, &sp.atan_cls),
            (UnaryOp::Sign, &sp.sign_cls),
        ];
        let mut matched = None;
        for (op, cls) in unary_ops {
            if obj.is_instance(cls)? {
                let arg_obj = obj.getattr("args")?.get_item(0)?;
                let a = capture_sympy_ir(&arg_obj, sp, memo, out)?;
                matched = Some(PyAstNode::UnaryFn(op, a));
                break;
            }
        }
        if let Some(n) = matched {
            n
        } else {
            return Err(PyTypeError::new_err(format!(
                "unsupported SymPy expression type: {}",
                obj.get_type().name()?
            )));
        }
    };

    let idx = out.len() as u32;
    out.push(node);
    memo.insert(ptr, idx);
    Ok(idx)
}

fn lower_ir_into_arena(arena: &mut Arena, nodes: &[PyAstNode], root: u32) -> Result<ExprId, ArenaError> {
    let mut ids: Vec<Option<ExprId>> = vec![None; nodes.len()];
    for (idx, node) in nodes.iter().enumerate() {
        let id = match node {
            PyAstNode::SmallInt(v) => arena.intern_int(*v)?,
            PyAstNode::BigInt(v) => arena.intern_big_int(v.clone())?,
            PyAstNode::SmallRat(p, q) => arena.intern_rat(*p, *q)?,
            PyAstNode::BigRat(r) => arena.intern_big_rat(r.clone())?,
            PyAstNode::Float64(f) => arena.intern_float64(*f)?,
            PyAstNode::Const(c) => arena.intern_const(*c)?,
            PyAstNode::Symbol { name, assumptions } => arena.intern_symbol(name, *assumptions)?,
            PyAstNode::Add(args) => {
                let mapped: Vec<ExprId> = args.iter().map(|&i| ids[i as usize].unwrap()).collect();
                arena.add_many(&mapped)?
            }
            PyAstNode::Mul(args) => {
                let mapped: Vec<ExprId> = args.iter().map(|&i| ids[i as usize].unwrap()).collect();
                arena.mul_many(&mapped)?
            }
            PyAstNode::Pow(b, e) => arena.pow(ids[*b as usize].unwrap(), ids[*e as usize].unwrap())?,
            PyAstNode::UnaryFn(op, a) => arena.unary_fn(*op, ids[*a as usize].unwrap())?,
            PyAstNode::NaryFn(op, args) => {
                let mapped: Vec<ExprId> = args.iter().map(|&i| ids[i as usize].unwrap()).collect();
                match op {
                    NaryOp::Atan2 => arena.atan2(mapped[0], mapped[1])?,
                    NaryOp::Min => arena.min_many(&mapped)?,
                    NaryOp::Max => arena.max_many(&mapped)?,
                    NaryOp::Derivative => arena.derivative(mapped[0], &mapped[1..])?,
                    NaryOp::Order => {
                        let vp = if mapped.len() == 3 {
                            Some((mapped[1], mapped[2]))
                        } else {
                            None
                        };
                        arena.order(mapped[0], vp)?
                    }
                    NaryOp::AccumBounds => arena.accum_bounds(mapped[0], mapped[1])?,
                    NaryOp::User(_) => return Err(ArenaError::InvalidArgument("unsupported user func".into())),
                }
            }
        };
        ids[idx] = Some(id);
    }
    Ok(ids[root as usize].unwrap())
}

/// Arena-backed symbolic context holding hash-consed expressions and root handles.
#[pyclass]
#[derive(Clone)]
pub struct Context {
    inner: Arc<SharedContext>,
}

impl Context {
    fn intern_const_expr(&self, c: MathConst) -> PyResult<Expr> {
        let mut guard = self.inner.lock_state();
        let id = guard.arena.intern_const(c).map_err(map_arena_err)?;
        let slot = guard.alloc_root(id, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    fn apply_unary(&self, arg: &Bound<'_, PyAny>, op: UnaryOp) -> PyResult<Expr> {
        let a_op = extract_py_operand(&self.inner, arg)?;
        let mut guard = self.inner.lock_state();
        let a = intern_operand(&mut guard, a_op).map_err(map_arena_err)?;
        let res = guard.arena.unary_fn(op, a).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }
}

#[pymethods]
impl Context {
    #[new]
    #[pyo3(signature = (max_nodes = None, max_pool_entries = None, gc_threshold = None))]
    fn new(
        max_nodes: Option<usize>,
        max_pool_entries: Option<usize>,
        gc_threshold: Option<usize>,
    ) -> Self {
        let pool = max_pool_entries.or_else(|| max_nodes.map(|n| n.saturating_mul(8)));
        Self {
            inner: Arc::new(SharedContext::new(max_nodes, pool, gc_threshold)),
        }
    }

    fn int(&self, value: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let op = extract_py_operand(&self.inner, value)?;
        let mut guard = self.inner.lock_state();
        let id = intern_operand(&mut guard, op).map_err(map_arena_err)?;
        let slot = guard.alloc_root(id, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    fn rat(&self, num: i64, den: i64) -> PyResult<Expr> {
        let mut guard = self.inner.lock_state();
        let id = guard.arena.intern_rat(num, den).map_err(map_arena_err)?;
        let slot = guard.alloc_root(id, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    fn float64(&self, value: f64) -> PyResult<Expr> {
        let mut guard = self.inner.lock_state();
        let id = guard.arena.intern_float64(value).map_err(map_arena_err)?;
        let slot = guard.alloc_root(id, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        name,
        commutative = None,
        real = None,
        positive = None,
        nonnegative = None,
        negative = None,
        zero = None,
        integer = None,
        rational = None,
        even = None,
        odd = None,
        finite = None,
        infinite = None,
    ))]
    fn symbol(
        &self,
        name: &str,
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
    ) -> PyResult<Expr> {
        let assumptions = build_assumptions(
            commutative,
            real,
            positive,
            nonnegative,
            negative,
            zero,
            integer,
            rational,
            even,
            odd,
            finite,
            infinite,
        );
        let mut guard = self.inner.lock_state();
        let id = guard
            .arena
            .intern_symbol(name, assumptions)
            .map_err(map_arena_err)?;
        let slot = guard.alloc_root(id, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    fn sqrt(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let a_op = extract_py_operand(&self.inner, arg)?;
        let mut guard = self.inner.lock_state();
        let a = intern_operand(&mut guard, a_op).map_err(map_arena_err)?;
        let res = guard.arena.sqrt(a).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    fn sin(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Sin)
    }
    fn cos(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Cos)
    }
    fn tan(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Tan)
    }
    fn exp(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Exp)
    }
    fn log(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Log)
    }
    #[pyo3(name = "Abs")]
    fn abs(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Abs)
    }
    fn sinh(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Sinh)
    }
    fn cosh(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Cosh)
    }
    fn tanh(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Tanh)
    }
    fn asin(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Asin)
    }
    fn acos(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Acos)
    }
    fn atan(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Atan)
    }
    fn sign(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Sign)
    }
    fn cot(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let a_op = extract_py_operand(&self.inner, arg)?;
        let mut guard = self.inner.lock_state();
        let a = intern_operand(&mut guard, a_op).map_err(map_arena_err)?;
        let res = guard.arena.cot(a).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    fn atan2(&self, y: &Bound<'_, PyAny>, x: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let y_op = extract_py_operand(&self.inner, y)?;
        let x_op = extract_py_operand(&self.inner, x)?;
        let mut guard = self.inner.lock_state();
        let yi = intern_operand(&mut guard, y_op).map_err(map_arena_err)?;
        let xi = intern_operand(&mut guard, x_op).map_err(map_arena_err)?;
        let res = guard.arena.atan2(yi, xi).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(name = "Min", signature = (*args))]
    fn min(&self, args: &Bound<'_, PyTuple>) -> PyResult<Expr> {
        let ops: Vec<PyOperand> = args
            .iter()
            .map(|a| extract_py_operand(&self.inner, &a))
            .collect::<PyResult<_>>()?;
        let mut guard = self.inner.lock_state();
        let ids: Vec<ExprId> = ops
            .into_iter()
            .map(|o| intern_operand(&mut guard, o))
            .collect::<Result<_, _>>()
            .map_err(map_arena_err)?;
        let res = guard.arena.min_many(&ids).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(name = "Max", signature = (*args))]
    fn max(&self, args: &Bound<'_, PyTuple>) -> PyResult<Expr> {
        let ops: Vec<PyOperand> = args
            .iter()
            .map(|a| extract_py_operand(&self.inner, &a))
            .collect::<PyResult<_>>()?;
        let mut guard = self.inner.lock_state();
        let ids: Vec<ExprId> = ops
            .into_iter()
            .map(|o| intern_operand(&mut guard, o))
            .collect::<Result<_, _>>()
            .map_err(map_arena_err)?;
        let res = guard.arena.max_many(&ids).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Constructs a sparse multivariate polynomial (`ZZ` or `QQ`) over explicit generators.
    #[pyo3(signature = (expr, gens, domain = "ZZ", order = "grevlex"))]
    fn poly(
        &self,
        expr: &Expr,
        gens: &Bound<'_, PyAny>,
        domain: &str,
        order: &str,
    ) -> PyResult<Poly> {
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let ord = rsym_polys::MonomialOrder::parse(order).ok_or_else(|| {
            PyValueError::new_err(format!("unknown monomial order '{order}' (expected lex|grlex|grevlex)"))
        })?;
        let mut gen_slots_in = Vec::new();
        for item in gens.try_iter()? {
            let g_obj = item?;
            let g_expr = g_obj.cast::<Expr>().map_err(|_| {
                PyTypeError::new_err("generators must be rsym.Expr instances")
            })?;
            let gref = g_expr.borrow();
            ensure_same_ctx(&self.inner, &gref.ctx)?;
            gen_slots_in.push(gref.slot);
        }

        let mut guard = self.inner.lock_state();
        let root = guard.get_root(expr.slot);
        let gen_ids: Vec<ExprId> = gen_slots_in.iter().map(|&s| guard.get_root(s)).collect();
        let inner = match domain {
            "ZZ" | "zz" => {
                let p = rsym_polys::expr_to_poly_zz(&guard.arena, root, &gen_ids, ord)
                    .map_err(map_poly_err)?;
                PolyInner::ZZ(p)
            }
            "QQ" | "qq" => {
                let p = rsym_polys::expr_to_poly_qq(&guard.arena, root, &gen_ids, ord)
                    .map_err(map_poly_err)?;
                PolyInner::QQ(p)
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown domain '{domain}' (expected ZZ|QQ)"
                )));
            }
        };
        let mut owned_slots = Vec::with_capacity(gen_ids.len());
        for gid in gen_ids {
            owned_slots.push(guard.alloc_root(gid, &self.inner.pending_frees));
        }
        drop(guard);
        Ok(Poly {
            ctx: Arc::clone(&self.inner),
            gen_slots: owned_slots,
            inner,
        })
    }

    #[pyo3(name = "Derivative", signature = (expr, *vars))]
    fn derivative(&self, expr: &Bound<'_, PyAny>, vars: &Bound<'_, PyTuple>) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let v_ops: Vec<PyOperand> = vars
            .iter()
            .map(|v| extract_py_operand(&self.inner, &v))
            .collect::<PyResult<_>>()?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let vids: Vec<ExprId> = v_ops
            .into_iter()
            .map(|o| intern_operand(&mut guard, o))
            .collect::<Result<_, _>>()
            .map_err(map_arena_err)?;
        let res = guard.arena.derivative(eid, &vids).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(signature = (src, symbols = None))]
    fn parse(&self, src: &str, symbols: Option<&Bound<'_, PyDict>>) -> PyResult<Expr> {
        enum SymHint {
            ExprSlot(u32),
            Comm(bool),
        }
        let hints = if let Some(dict) = symbols {
            let mut vec = Vec::with_capacity(dict.len());
            for (k, v) in dict.iter() {
                let name: String = k.extract()?;
                if let Ok(expr) = v.cast::<Expr>() {
                    let eref = expr.borrow();
                    ensure_same_ctx(&self.inner, &eref.ctx)?;
                    vec.push((name, SymHint::ExprSlot(eref.slot)));
                } else if let Ok(comm) = v.extract::<bool>() {
                    vec.push((name, SymHint::Comm(comm)));
                } else {
                    return Err(PyTypeError::new_err(format!(
                        "symbols['{name}'] must be a Symbol or bool"
                    )));
                }
            }
            Some(vec)
        } else {
            None
        };

        let mut guard = self.inner.lock_state();
        let sym_map = if let Some(hints) = hints {
            let mut map = FxHashMap::default();
            for (name, hint) in hints {
                let bits = match hint {
                    SymHint::ExprSlot(slot) => {
                        let eid = guard.get_root(slot);
                        if let ExprNode::Symbol(sid) = *guard.arena.node(eid) {
                            guard.arena.symbol_data(sid).assumptions
                        } else {
                            return Err(PyValueError::new_err(format!(
                                "symbols['{name}'] must be a Symbol or bool"
                            )));
                        }
                    }
                    SymHint::Comm(comm) => {
                        AssumptionBits::default_symbol().with_commutative(TriBool::from_bool(comm))
                    }
                };
                map.insert(name, bits);
            }
            Some(map)
        } else {
            None
        };
        let id = parser::parse_expr_with_symbols(&mut guard.arena, src, sym_map.as_ref())
            .map_err(map_arena_err)?;
        let slot = guard.alloc_root(id, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    fn from_sympy(&self, py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let sp = SymPySingletons::load(py)?;
        let mut ir = Vec::new();
        let mut memo = FxHashMap::default();
        let root = capture_sympy_ir(obj, &sp, &mut memo, &mut ir)?;

        let mut guard = self.inner.lock_state();
        let id = lower_ir_into_arena(&mut guard.arena, &ir, root).map_err(map_arena_err)?;
        let slot = guard.alloc_root(id, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    fn const_i(&self) -> PyResult<Expr> {
        self.intern_const_expr(MathConst::I)
    }
    fn const_pi(&self) -> PyResult<Expr> {
        self.intern_const_expr(MathConst::Pi)
    }
    fn const_e(&self) -> PyResult<Expr> {
        self.intern_const_expr(MathConst::E)
    }
    fn const_inf(&self) -> PyResult<Expr> {
        self.intern_const_expr(MathConst::Inf)
    }
    fn const_neg_inf(&self) -> PyResult<Expr> {
        self.intern_const_expr(MathConst::NegInf)
    }
    fn const_zoo(&self) -> PyResult<Expr> {
        self.intern_const_expr(MathConst::Zoo)
    }
    fn const_nan(&self) -> PyResult<Expr> {
        self.intern_const_expr(MathConst::NaN)
    }

    fn node_count(&self) -> usize {
        self.inner.lock_state().arena.len()
    }
    fn pool_lens(&self) -> (usize, usize, usize) {
        self.inner.lock_state().arena.pool_lens()
    }
    fn big_pool_lens(&self) -> (usize, usize) {
        self.inner.lock_state().arena.big_pool_lens()
    }
    fn scratch_lens(&self) -> (usize, usize, usize) {
        self.inner.lock_state().arena.scratch_lens()
    }
    fn live_roots(&self) -> usize {
        self.inner.lock_and_drain().live_roots
    }
    fn max_nodes(&self) -> Option<usize> {
        self.inner.lock_state().arena.max_nodes()
    }
    fn max_pool_entries(&self) -> Option<usize> {
        self.inner.lock_state().arena.max_pool_entries()
    }

    /// Explicit safepoint compacting garbage collection across all pools.
    fn gc(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let stats = self.inner.lock_state().run_gc(&self.inner.pending_frees);
        let d = PyDict::new(py);
        d.set_item("nodes_before", stats.nodes_before)?;
        d.set_item("nodes_after", stats.nodes_after)?;
        d.set_item("add_terms_before", stats.add_terms_before)?;
        d.set_item("add_terms_after", stats.add_terms_after)?;
        d.set_item("pow_terms_before", stats.pow_terms_before)?;
        d.set_item("pow_terms_after", stats.pow_terms_after)?;
        d.set_item("expr_args_before", stats.expr_args_before)?;
        d.set_item("expr_args_after", stats.expr_args_after)?;
        d.set_item("big_ints_before", stats.big_ints_before)?;
        d.set_item("big_ints_after", stats.big_ints_after)?;
        d.set_item("big_rats_before", stats.big_rats_before)?;
        d.set_item("big_rats_after", stats.big_rats_after)?;
        Ok(d.unbind())
    }

    /// Compiles a real-valued expression DAG into an L1-tiled chunked bytecode VM.
    fn compile(&self, expr: &Expr, vars: &Bound<'_, PyAny>) -> PyResult<CompiledExpr> {
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let mut var_slots = Vec::new();
        for item in vars.try_iter()? {
            let v_obj = item?;
            let v_expr = v_obj.cast::<Expr>().map_err(|_| {
                PyTypeError::new_err("compile variables must be rsym.Expr symbols")
            })?;
            let vref = v_expr.borrow();
            ensure_same_ctx(&self.inner, &vref.ctx)?;
            var_slots.push(vref.slot);
        }
        let guard = self.inner.lock_state();
        let root = guard.get_root(expr.slot);
        let var_ids: Vec<ExprId> = var_slots.iter().map(|&s| guard.get_root(s)).collect();
        let compiled = guard
            .arena
            .compile(root, &var_ids)
            .map_err(map_arena_err)?;
        Ok(CompiledExpr { inner: compiled })
    }

    /// Univariate polynomial GCD over `ZZ[x]` or `QQ[x]` (Phase 2A).
    fn gcd(&self, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let a_op = extract_py_operand(&self.inner, a)?;
        let b_op = extract_py_operand(&self.inner, b)?;
        let mut guard = self.inner.lock_state();
        let aid = intern_operand(&mut guard, a_op).map_err(map_arena_err)?;
        let bid = intern_operand(&mut guard, b_op).map_err(map_arena_err)?;
        let res = rsym_polys::expr_gcd(&mut guard.arena, aid, bid).map_err(map_poly_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Univariate square-free decomposition matching `sympy.sqf_list`.
    fn sqf_list(&self, expr: &Expr) -> PyResult<(Expr, Vec<(Expr, u32)>)> {
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let mut guard = self.inner.lock_state();
        let root = guard.get_root(expr.slot);
        let (c_id, list) = rsym_polys::expr_sqf_list(&mut guard.arena, root).map_err(map_poly_err)?;
        let c_slot = guard.alloc_root(c_id, &self.inner.pending_frees);
        let mut out = Vec::with_capacity(list.len());
        for (fid, mult) in list {
            let f_slot = guard.alloc_root(fid, &self.inner.pending_frees);
            out.push((
                Expr {
                    ctx: Arc::clone(&self.inner),
                    slot: f_slot,
                },
                mult,
            ));
        }
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok((
            Expr {
                ctx: Arc::clone(&self.inner),
                slot: c_slot,
            },
            out,
        ))
    }

    /// Complete univariate irreducible factorization matching `sympy.factor_list`.
    fn factor_list(&self, expr: &Expr) -> PyResult<(Expr, Vec<(Expr, u32)>)> {
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let mut guard = self.inner.lock_state();
        let root = guard.get_root(expr.slot);
        let (c_id, list) =
            rsym_polys::expr_factor_list(&mut guard.arena, root).map_err(map_poly_err)?;
        let c_slot = guard.alloc_root(c_id, &self.inner.pending_frees);
        let mut out = Vec::with_capacity(list.len());
        for (fid, mult) in list {
            let f_slot = guard.alloc_root(fid, &self.inner.pending_frees);
            out.push((
                Expr {
                    ctx: Arc::clone(&self.inner),
                    slot: f_slot,
                },
                mult,
            ));
        }
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok((
            Expr {
                ctx: Arc::clone(&self.inner),
                slot: c_slot,
            },
            out,
        ))
    }

    /// Complete univariate/multivariate factorization returning a factored `Expr` matching `sympy.factor`.
    fn factor(&self, expr: &Expr) -> PyResult<Expr> {
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let mut guard = self.inner.lock_state();
        let root = guard.get_root(expr.slot);
        let res = rsym_polys::expr_factor(&mut guard.arena, root).map_err(map_poly_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Univariate/multivariate polynomial LCM matching `sympy.lcm`.
    fn lcm(&self, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let a_op = extract_py_operand(&self.inner, a)?;
        let b_op = extract_py_operand(&self.inner, b)?;
        let mut guard = self.inner.lock_state();
        let aid = intern_operand(&mut guard, a_op).map_err(map_arena_err)?;
        let bid = intern_operand(&mut guard, b_op).map_err(map_arena_err)?;
        let res = rsym_polys::expr_lcm(&mut guard.arena, aid, bid).map_err(map_poly_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Cancels common polynomial factors between numerator and denominator (`sympy.cancel`).
    fn cancel(&self, expr: &Expr) -> PyResult<Expr> {
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let mut guard = self.inner.lock_state();
        let root = guard.get_root(expr.slot);
        let res = rsym_polys::expr_cancel(&mut guard.arena, root).map_err(map_poly_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Combines rational terms over a common denominator (`sympy.together`).
    fn together(&self, expr: &Expr) -> PyResult<Expr> {
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let mut guard = self.inner.lock_state();
        let root = guard.get_root(expr.slot);
        let res = rsym_polys::expr_together(&mut guard.arena, root).map_err(map_poly_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Univariate partial fraction decomposition over `QQ` (`sympy.apart`).
    #[pyo3(signature = (expr, var = None))]
    fn apart(&self, expr: &Expr, var: Option<&Expr>) -> PyResult<Expr> {
        if let Some(v) = var {
            ensure_same_ctx(&self.inner, &v.ctx)?;
        }
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let mut guard = self.inner.lock_state();
        let root = guard.get_root(expr.slot);
        let vid = var.map(|v| guard.get_root(v.slot));
        let res = rsym_polys::expr_apart(&mut guard.arena, root, vid).map_err(map_poly_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Computes the unique reduced monic Gröbner basis over `QQ` (matching `sympy.groebner`).
    #[pyo3(signature = (polys, *gens, order = "grevlex", max_steps = rsym_polys::DEFAULT_GROEBNER_MAX_STEPS, max_basis = rsym_polys::DEFAULT_GROEBNER_MAX_BASIS))]
    fn groebner(
        &self,
        polys: &Bound<'_, PyAny>,
        gens: &Bound<'_, PyTuple>,
        order: &str,
        max_steps: usize,
        max_basis: usize,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let py = polys.py();
        let ord = rsym_polys::MonomialOrder::parse(order).ok_or_else(|| {
            PyValueError::new_err(format!("unknown monomial order: {order:?}"))
        })?;
        let config = rsym_polys::GroebnerConfig {
            max_steps,
            max_basis,
        };
        let items: Vec<Bound<'_, PyAny>> = polys.try_iter()?.collect::<PyResult<_>>()?;
        if items.is_empty() {
            return Ok(Vec::new());
        }

        // Fast path: `list[Poly]` -> returns `list[Poly]` over `QQ`.
        if items.iter().all(|it| it.is_instance_of::<Poly>()).then_some(()).is_some() {
            let mut qq_polys = Vec::with_capacity(items.len());
            let first_poly = items[0].cast::<Poly>()?;
            ensure_same_ctx(&self.inner, &first_poly.borrow().ctx)?;
            let ref_gen_slots: Vec<u32> = first_poly.borrow().clone_gen_slots();
            let first_order = match &first_poly.borrow().inner {
                PolyInner::ZZ(p) => p.order,
                PolyInner::QQ(p) => p.order(),
            };
            let ref_ids: Vec<ExprId> = {
                let guard = self.inner.lock_state();
                ref_gen_slots.iter().map(|&s| guard.get_root(s)).collect()
            };
            for it in &items {
                let p_ref = it.cast::<Poly>()?.borrow();
                ensure_same_ctx(&self.inner, &p_ref.ctx)?;
                let g_ids: Vec<ExprId> = {
                    let guard = self.inner.lock_state();
                    p_ref.gen_slots.iter().map(|&s| guard.get_root(s)).collect()
                };
                if g_ids != ref_ids {
                    return Err(PyValueError::new_err(
                        "all Poly inputs to groebner() must share identical generators",
                    ));
                }
                let p_order = match &p_ref.inner {
                    PolyInner::ZZ(p) => p.order,
                    PolyInner::QQ(p) => p.order(),
                };
                if p_order != first_order {
                    return Err(PyValueError::new_err(
                        "all Poly inputs to groebner() must share the same monomial order",
                    ));
                }
                qq_polys.push(match &p_ref.inner {
                    PolyInner::ZZ(p) => rsym_polys::PolyQQ::from_zz(p.clone()),
                    PolyInner::QQ(p) => p.clone(),
                });
            }
            // Compute lock-free!
            let basis = rsym_polys::groebner_basis(&qq_polys, config).map_err(map_poly_err)?;
            let mut out = Vec::with_capacity(basis.len());
            let mut guard = self.inner.lock_state();
            for b in basis {
                let mut slots = Vec::with_capacity(ref_ids.len());
                for &gid in &ref_ids {
                    slots.push(guard.alloc_root(gid, &self.inner.pending_frees));
                }
                drop(guard);
                out.push(
                    Py::new(
                        py,
                        Poly {
                            ctx: Arc::clone(&self.inner),
                            gen_slots: slots,
                            inner: PolyInner::QQ(b),
                        },
                    )?
                    .into_any(),
                );
                guard = self.inner.lock_state();
            }
            drop(guard);
            // Release temporary ref_gen_slots
            for s in ref_gen_slots {
                self.inner.enqueue_free(s);
            }
            return Ok(out);
        }

        // General `Expr` / `int` path: convert to `PolyQQ` under lock, compute lock-free, convert back.
        let gen_slots = extract_gens_arg(&self.inner, gens)?;
        let ops: Vec<PyOperand> = items
            .iter()
            .map(|it| extract_py_operand(&self.inner, it))
            .collect::<PyResult<_>>()?;
        let (qq_polys, gen_ids) = {
            let mut guard = self.inner.lock_state();
            let mut ids = Vec::with_capacity(ops.len());
            for op in ops {
                ids.push(intern_operand(&mut guard, op).map_err(map_arena_err)?);
            }
            let gen_ids: Vec<ExprId> = if gen_slots.is_empty() {
                let mut auto_gens = collect_expr_gens_py(&guard.arena, &ids).map_err(map_poly_err)?;
                auto_gens.sort_by_key(|&id| guard.arena.display_expr(id));
                auto_gens
            } else {
                gen_slots.iter().map(|&s| guard.get_root(s)).collect()
            };
            if gen_ids.is_empty() {
                let mut has_nonzero = false;
                for &id in &ids {
                    let pq = rsym_polys::expr_to_poly_qq(&mut guard.arena, id, &[], ord)
                        .map_err(map_poly_err)?;
                    if !pq.is_zero() {
                        has_nonzero = true;
                        break;
                    }
                }
                if has_nonzero {
                    let one = guard.arena.intern_int(1).map_err(map_arena_err)?;
                    let slot = guard.alloc_root(one, &self.inner.pending_frees);
                    drop(guard);
                    for s in gen_slots {
                        self.inner.enqueue_free(s);
                    }
                    return Ok(vec![
                        Py::new(
                            py,
                            Expr {
                                ctx: Arc::clone(&self.inner),
                                slot,
                            },
                        )?
                        .into_any(),
                    ]);
                }
                drop(guard);
                for s in gen_slots {
                    self.inner.enqueue_free(s);
                }
                return Ok(Vec::new());
            }
            let mut qq_polys = Vec::with_capacity(ids.len());
            for &id in &ids {
                qq_polys.push(
                    rsym_polys::expr_to_poly_qq(&mut guard.arena, id, &gen_ids, ord)
                        .map_err(map_poly_err)?,
                );
            }
            (qq_polys, gen_ids)
        };
        for s in gen_slots {
            self.inner.enqueue_free(s);
        }

        // Compute Gröbner basis completely lock-free!
        let basis = rsym_polys::groebner_basis(&qq_polys, config).map_err(map_poly_err)?;

        let mut out = Vec::with_capacity(basis.len());
        let mut guard = self.inner.lock_state();
        for b in &basis {
            let eid =
                rsym_polys::poly_qq_to_expr(&mut guard.arena, b, &gen_ids).map_err(map_arena_err)?;
            let slot = guard.alloc_root(eid, &self.inner.pending_frees);
            out.push(
                Py::new(
                    py,
                    Expr {
                        ctx: Arc::clone(&self.inner),
                        slot,
                    },
                )?
                .into_any(),
            );
        }
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(out)
    }

    /// Computes multivariate division `(quotients, remainder)` matching `sympy.reduced`.
    #[pyo3(signature = (f, divisors, *gens, order = "grevlex"))]
    fn reduced(
        &self,
        f: &Bound<'_, PyAny>,
        divisors: &Bound<'_, PyAny>,
        gens: &Bound<'_, PyTuple>,
        order: &str,
    ) -> PyResult<(Vec<Expr>, Expr)> {
        let ord = rsym_polys::MonomialOrder::parse(order).ok_or_else(|| {
            PyValueError::new_err(format!("unknown monomial order: {order:?}"))
        })?;
        let f_op = extract_py_operand(&self.inner, f)?;
        let div_items: Vec<Bound<'_, PyAny>> = divisors.try_iter()?.collect::<PyResult<_>>()?;
        let div_ops: Vec<PyOperand> = div_items
            .iter()
            .map(|it| extract_py_operand(&self.inner, it))
            .collect::<PyResult<_>>()?;
        let gen_slots = extract_gens_arg(&self.inner, gens)?;

        let (pf, pd, gen_ids) = {
            let mut guard = self.inner.lock_state();
            let fid = intern_operand(&mut guard, f_op).map_err(map_arena_err)?;
            let mut dids = Vec::with_capacity(div_ops.len());
            for op in div_ops {
                dids.push(intern_operand(&mut guard, op).map_err(map_arena_err)?);
            }
            let gen_ids: Vec<ExprId> = if gen_slots.is_empty() {
                let mut all = Vec::with_capacity(dids.len() + 1);
                all.push(fid);
                all.extend_from_slice(&dids);
                let mut auto_gens =
                    collect_expr_gens_py(&guard.arena, &all).map_err(map_poly_err)?;
                auto_gens.sort_by_key(|&id| guard.arena.display_expr(id));
                auto_gens
            } else {
                gen_slots.iter().map(|&s| guard.get_root(s)).collect()
            };
            let pf = rsym_polys::expr_to_poly_qq(&mut guard.arena, fid, &gen_ids, ord)
                .map_err(map_poly_err)?;
            let mut pd = Vec::with_capacity(dids.len());
            for &did in &dids {
                pd.push(
                    rsym_polys::expr_to_poly_qq(&mut guard.arena, did, &gen_ids, ord)
                        .map_err(map_poly_err)?,
                );
            }
            (pf, pd, gen_ids)
        };
        for s in gen_slots {
            self.inner.enqueue_free(s);
        }

        // Compute lock-free!
        let (qs, r) = rsym_polys::poly_reduced(&pf, &pd).map_err(map_poly_err)?;

        let mut guard = self.inner.lock_state();
        let mut q_exprs = Vec::with_capacity(qs.len());
        for q in &qs {
            let eid =
                rsym_polys::poly_qq_to_expr(&mut guard.arena, q, &gen_ids).map_err(map_arena_err)?;
            let slot = guard.alloc_root(eid, &self.inner.pending_frees);
            q_exprs.push(Expr {
                ctx: Arc::clone(&self.inner),
                slot,
            });
        }
        let r_id =
            rsym_polys::poly_qq_to_expr(&mut guard.arena, &r, &gen_ids).map_err(map_arena_err)?;
        let r_slot = guard.alloc_root(r_id, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok((
            q_exprs,
            Expr {
                ctx: Arc::clone(&self.inner),
                slot: r_slot,
            },
        ))
    }

    #[pyo3(signature = (*args))]
    fn matrix(&self, args: &Bound<'_, PyTuple>) -> PyResult<Matrix> {
        build_matrix_from_args(&self.inner, args)
    }

    #[pyo3(signature = (rows, cols = None))]
    fn zeros(&self, rows: usize, cols: Option<usize>) -> PyResult<Matrix> {
        let c = cols.unwrap_or(rows);
        let mut guard = self.inner.lock_state();
        let m = rsym_matrices::DenseMatrix::zeros(&mut guard.arena, rows, c)
            .map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.inner, &mut guard, m))
    }

    #[pyo3(signature = (rows, cols = None))]
    fn ones(&self, rows: usize, cols: Option<usize>) -> PyResult<Matrix> {
        let c = cols.unwrap_or(rows);
        let mut guard = self.inner.lock_state();
        let m = rsym_matrices::DenseMatrix::ones(&mut guard.arena, rows, c)
            .map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.inner, &mut guard, m))
    }

    fn eye(&self, n: usize) -> PyResult<Matrix> {
        let mut guard = self.inner.lock_state();
        let m = rsym_matrices::DenseMatrix::eye(&mut guard.arena, n).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.inner, &mut guard, m))
    }

    #[pyo3(signature = (*args))]
    fn diag(&self, args: &Bound<'_, PyTuple>) -> PyResult<Matrix> {
        let items: Vec<Bound<'_, PyAny>> = if args.len() == 1 {
            let first = args.get_item(0)?;
            if first.is_instance_of::<Expr>() || first.is_instance_of::<PyInt>() || first.is_instance_of::<PyFloat>() {
                vec![first]
            } else {
                first.try_iter()?.collect::<PyResult<_>>()?
            }
        } else {
            args.iter().collect()
        };
        let ops: Vec<PyOperand> = items
            .iter()
            .map(|it| extract_py_operand(&self.inner, it))
            .collect::<PyResult<_>>()?;
        let mut guard = self.inner.lock_state();
        let mut ids = Vec::with_capacity(ops.len());
        for op in ops {
            ids.push(intern_operand(&mut guard, op).map_err(map_arena_err)?);
        }
        let m = rsym_matrices::DenseMatrix::diag(&mut guard.arena, &ids).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.inner, &mut guard, m))
    }

    fn hessian(&self, expr: &Expr, vars: &Bound<'_, PyAny>) -> PyResult<Matrix> {
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let items: Vec<Bound<'_, PyAny>> = vars.try_iter()?.collect::<PyResult<_>>()?;
        let var_ops: Vec<PyOperand> = items
            .iter()
            .map(|it| extract_py_operand(&self.inner, it))
            .collect::<PyResult<_>>()?;
        let mut guard = self.inner.lock_state();
        let root = guard.get_root(expr.slot);
        let mut var_ids = Vec::with_capacity(var_ops.len());
        for op in var_ops {
            var_ids.push(intern_operand(&mut guard, op).map_err(map_arena_err)?);
        }
        let h = rsym_matrices::hessian(&mut guard.arena, root, &var_ids).map_err(map_matrix_err)?;
        let mat = alloc_matrix_from_dense(&self.inner, &mut guard, h);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        Ok(mat)
    }

    #[pyo3(name = "Order", signature = (expr, *args))]
    fn order(&self, expr: &Bound<'_, PyAny>, args: &Bound<'_, PyTuple>) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let vp_ops = match args.len() {
            0 => None,
            1 => {
                let pair = args.get_item(0)?;
                let mut it = pair.try_iter()?;
                let v = it
                    .next()
                    .ok_or_else(|| PyValueError::new_err("Order point tuple missing variable"))??;
                let p = it
                    .next()
                    .ok_or_else(|| PyValueError::new_err("Order point tuple missing point"))??;
                Some((
                    extract_py_operand(&self.inner, &v)?,
                    extract_py_operand(&self.inner, &p)?,
                ))
            }
            _ => return Err(PyValueError::new_err("Order expects (expr) or (expr, (var, point))")),
        };
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let vp = match vp_ops {
            None => None,
            Some((vo, po)) => Some((
                intern_operand(&mut guard, vo).map_err(map_arena_err)?,
                intern_operand(&mut guard, po).map_err(map_arena_err)?,
            )),
        };
        let res = guard.arena.order(eid, vp).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(name = "AccumBounds")]
    fn accum_bounds(&self, lo: &Bound<'_, PyAny>, hi: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let lo_op = extract_py_operand(&self.inner, lo)?;
        let hi_op = extract_py_operand(&self.inner, hi)?;
        let mut guard = self.inner.lock_state();
        let lo_id = intern_operand(&mut guard, lo_op).map_err(map_arena_err)?;
        let hi_id = intern_operand(&mut guard, hi_op).map_err(map_arena_err)?;
        let res = guard.arena.accum_bounds(lo_id, hi_id).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(signature = (expr, x = None, x0 = None, n = 6, dir = "+"))]
    fn series(
        &self,
        expr: &Bound<'_, PyAny>,
        x: Option<&Expr>,
        x0: Option<&Bound<'_, PyAny>>,
        n: usize,
        dir: &str,
    ) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        if let Some(xs) = x {
            ensure_same_ctx(&self.inner, &xs.ctx)?;
        }
        let x0_op = match x0 {
            Some(v) => Some(extract_py_operand(&self.inner, v)?),
            None => None,
        };
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let var_id = match x {
            Some(xs) => guard.get_root(xs.slot),
            None => {
                let syms = find_free_symbols(&guard.arena, eid);
                match syms.len() {
                    0 => {
                        let slot = guard.alloc_root(eid, &self.inner.pending_frees);
                        drop(guard);
                        return Ok(Expr {
                            ctx: Arc::clone(&self.inner),
                            slot,
                        });
                    }
                    1 => syms[0],
                    _ => {
                        return Err(PyValueError::new_err(
                            "series() requires explicit variable when expression has >1 free symbols",
                        ));
                    }
                }
            }
        };
        let x0_id = match x0_op {
            Some(op) => intern_operand(&mut guard, op).map_err(map_arena_err)?,
            None => guard.arena.intern_int(0).map_err(map_arena_err)?,
        };
        let res = rsym_calculus::series(
            &mut guard.arena,
            eid,
            var_id,
            x0_id,
            n,
            dir,
            rsym_calculus::SeriesBudget::default(),
        )
        .map_err(map_calculus_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    fn leadterm(&self, expr: &Bound<'_, PyAny>, x: &Expr) -> PyResult<(Expr, Expr)> {
        ensure_same_ctx(&self.inner, &x.ctx)?;
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let vid = guard.get_root(x.slot);
        let (c_id, e_id) =
            rsym_calculus::leadterm(&mut guard.arena, eid, vid).map_err(map_calculus_err)?;
        let c_slot = guard.alloc_root(c_id, &self.inner.pending_frees);
        let e_slot = guard.alloc_root(e_id, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok((
            Expr {
                ctx: Arc::clone(&self.inner),
                slot: c_slot,
            },
            Expr {
                ctx: Arc::clone(&self.inner),
                slot: e_slot,
            },
        ))
    }

    #[pyo3(signature = (expr, x, z0, dir = "+"))]
    fn limit(
        &self,
        expr: &Bound<'_, PyAny>,
        x: &Expr,
        z0: &Bound<'_, PyAny>,
        dir: &str,
    ) -> PyResult<Expr> {
        ensure_same_ctx(&self.inner, &x.ctx)?;
        let e_op = extract_py_operand(&self.inner, expr)?;
        let z0_op = extract_py_operand(&self.inner, z0)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let vid = guard.get_root(x.slot);
        let z0_id = intern_operand(&mut guard, z0_op).map_err(map_arena_err)?;
        let res = rsym_calculus::limit(
            &mut guard.arena,
            eid,
            vid,
            z0_id,
            dir,
            rsym_calculus::LimitBudget::default(),
        )
        .map_err(map_calculus_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(signature = (expr, ratio = 1.7, max_steps = 256))]
    fn simplify(&self, expr: &Bound<'_, PyAny>, ratio: f64, max_steps: usize) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_simplify::simplify(
            &mut guard.arena,
            eid,
            rsym_simplify::SimplifyConfig { ratio, max_steps },
        )
        .map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    fn trigsimp(&self, expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_simplify::trigsimp(&mut guard.arena, eid).map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    fn ratsimp(&self, expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_simplify::ratsimp(&mut guard.arena, eid).map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(signature = (expr, combine = "all", force = false))]
    fn powsimp(&self, expr: &Bound<'_, PyAny>, combine: &str, force: bool) -> PyResult<Expr> {
        let comb = rsym_simplify::PowCombine::parse(combine).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown powsimp combine mode '{combine}' (expected all|base|exp)"
            ))
        })?;
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_simplify::powsimp(&mut guard.arena, eid, comb, force)
            .map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(signature = (expr, force = false))]
    fn powdenest(&self, expr: &Bound<'_, PyAny>, force: bool) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_simplify::powdenest(&mut guard.arena, eid, force)
            .map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(signature = (expr, force = false))]
    fn logcombine(&self, expr: &Bound<'_, PyAny>, force: bool) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_simplify::logcombine(&mut guard.arena, eid, force)
            .map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    fn radsimp(&self, expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_simplify::radsimp(&mut guard.arena, eid).map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    fn collect(&self, expr: &Bound<'_, PyAny>, syms: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let sym_ops: Vec<PyOperand> = if syms.is_instance_of::<Expr>() {
            vec![extract_py_operand(&self.inner, syms)?]
        } else {
            syms.try_iter()?
                .map(|it| extract_py_operand(&self.inner, &it?))
                .collect::<PyResult<_>>()?
        };
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let mut sids = Vec::with_capacity(sym_ops.len());
        for op in sym_ops {
            sids.push(intern_operand(&mut guard, op).map_err(map_arena_err)?);
        }
        let res = rsym_simplify::collect(&mut guard.arena, eid, &sids).map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    fn exptrigsimp(&self, expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_simplify::exptrigsimp(&mut guard.arena, eid).map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.inner.pending_frees);
        guard.maybe_safepoint_gc(&self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    fn count_ops(&self, expr: &Expr) -> PyResult<usize> {
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let guard = self.inner.lock_state();
        let id = guard.get_root(expr.slot);
        Ok(rsym_simplify::count_ops(&guard.arena, id))
    }
}

/// Root-handle wrapper around a hash-consed [`ExprId`] in a [`Context`].
#[pyclass]
pub struct Expr {
    ctx: Arc<SharedContext>,
    slot: u32,
}

impl Drop for Expr {
    fn drop(&mut self) {
        self.ctx.enqueue_free(self.slot);
    }
}

impl Expr {
    fn binary_op<F>(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        reverse: bool,
        op: F,
    ) -> PyResult<Py<PyAny>>
    where
        F: FnOnce(&mut Arena, ExprId, ExprId) -> Result<ExprId, ArenaError>,
    {
        let Some(rhs_op) = extract_py_operand_opt(&self.ctx, other)? else {
            return Ok(py.NotImplemented());
        };
        let mut guard = self.ctx.lock_state();
        let a = guard.get_root(self.slot);
        let b = intern_operand(&mut guard, rhs_op).map_err(map_arena_err)?;
        let (lhs, rhs) = if reverse { (b, a) } else { (a, b) };
        let res = op(&mut guard.arena, lhs, rhs).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        drop(guard);
        Ok(Py::new(
            py,
            Expr {
                ctx: Arc::clone(&self.ctx),
                slot,
            },
        )?
        .into_any())
    }
}

#[pymethods]
impl Expr {
    fn expr_id(&self) -> u32 {
        self.ctx.lock_state().get_root(self.slot).raw()
    }

    fn is_commutative(&self) -> bool {
        let guard = self.ctx.lock_state();
        let id = guard.get_root(self.slot);
        guard.arena.is_commutative(id)
    }

    fn verify_invariants(&self) -> PyResult<()> {
        let guard = self.ctx.lock_state();
        let id = guard.get_root(self.slot);
        guard
            .arena
            .verify_invariants(id)
            .map_err(PyAssertionError::new_err)
    }

    fn xreplace(&self, mapping: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let pairs = extract_pairs(&self.ctx, mapping)?;
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let mut map = FxHashMap::default();
        for (k, v) in pairs {
            let ki = intern_operand(&mut guard, k).map_err(map_arena_err)?;
            let vi = intern_operand(&mut guard, v).map_err(map_arena_err)?;
            map.insert(ki, vi);
        }
        let res = guard.arena.xreplace(root, &map).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    #[pyo3(signature = (mapping, simultaneous = false))]
    fn subs(&self, mapping: &Bound<'_, PyAny>, simultaneous: bool) -> PyResult<Expr> {
        let pairs = extract_pairs(&self.ctx, mapping)?;
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let mut id_pairs = Vec::with_capacity(pairs.len());
        for (k, v) in pairs {
            let ki = intern_operand(&mut guard, k).map_err(map_arena_err)?;
            let vi = intern_operand(&mut guard, v).map_err(map_arena_err)?;
            id_pairs.push((ki, vi));
        }
        let res = guard
            .arena
            .subs(root, &id_pairs, simultaneous)
            .map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    #[pyo3(signature = (var, n = 1))]
    fn diff(&self, var: &Bound<'_, PyAny>, n: usize) -> PyResult<Expr> {
        let v_op = extract_py_operand(&self.ctx, var)?;
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let vid = intern_operand(&mut guard, v_op).map_err(map_arena_err)?;
        let res = guard.arena.diff_n(root, vid, n).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    /// Expands products and integer powers, routing commutative exact subtrees through
    /// `rsym-polys` (`PolyZZ`/`PolyQQ`) and non-commutative subtrees through `NcPoly`.
    fn expand(&self) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let res = rsym_polys::expand(&mut guard.arena, root).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    /// Compiles this expression DAG into an L1-tiled chunked bytecode VM over `vars`.
    fn compile(&self, vars: &Bound<'_, PyAny>) -> PyResult<CompiledExpr> {
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .compile(self, vars)
    }

    fn sqf_list(&self) -> PyResult<(Expr, Vec<(Expr, u32)>)> {
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .sqf_list(self)
    }

    fn factor_list(&self) -> PyResult<(Expr, Vec<(Expr, u32)>)> {
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .factor_list(self)
    }

    fn factor(&self) -> PyResult<Expr> {
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .factor(self)
    }

    fn cancel(&self) -> PyResult<Expr> {
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .cancel(self)
    }

    fn together(&self) -> PyResult<Expr> {
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .together(self)
    }

    #[pyo3(signature = (var = None))]
    fn apart(&self, var: Option<&Expr>) -> PyResult<Expr> {
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .apart(self, var)
    }

    #[pyo3(name = "removeO")]
    fn remove_o(&self) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let res = guard.arena.remove_o(root).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    #[pyo3(signature = (x = None, x0 = None, n = 6, dir = "+"))]
    fn series(
        &self,
        py: Python<'_>,
        x: Option<&Expr>,
        x0: Option<&Bound<'_, PyAny>>,
        n: usize,
        dir: &str,
    ) -> PyResult<Expr> {
        let self_obj = Py::new(
            py,
            Expr {
                ctx: Arc::clone(&self.ctx),
                slot: {
                    let mut guard = self.ctx.lock_state();
                    let id = guard.get_root(self.slot);
                    guard.alloc_root(id, &self.ctx.pending_frees)
                },
            },
        )?;
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .series(self_obj.bind(py), x, x0, n, dir)
    }

    fn leadterm(&self, py: Python<'_>, x: &Expr) -> PyResult<(Expr, Expr)> {
        let self_obj = Py::new(
            py,
            Expr {
                ctx: Arc::clone(&self.ctx),
                slot: {
                    let mut guard = self.ctx.lock_state();
                    let id = guard.get_root(self.slot);
                    guard.alloc_root(id, &self.ctx.pending_frees)
                },
            },
        )?;
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .leadterm(self_obj.bind(py), x)
    }

    #[pyo3(signature = (x, z0, dir = "+"))]
    fn limit(&self, py: Python<'_>, x: &Expr, z0: &Bound<'_, PyAny>, dir: &str) -> PyResult<Expr> {
        let self_obj = Py::new(
            py,
            Expr {
                ctx: Arc::clone(&self.ctx),
                slot: {
                    let mut guard = self.ctx.lock_state();
                    let id = guard.get_root(self.slot);
                    guard.alloc_root(id, &self.ctx.pending_frees)
                },
            },
        )?;
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .limit(self_obj.bind(py), x, z0, dir)
    }

    #[pyo3(signature = (ratio = 1.7, max_steps = 256))]
    fn simplify(&self, ratio: f64, max_steps: usize) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let res = rsym_simplify::simplify(
            &mut guard.arena,
            root,
            rsym_simplify::SimplifyConfig { ratio, max_steps },
        )
        .map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn trigsimp(&self) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let res = rsym_simplify::trigsimp(&mut guard.arena, root).map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn ratsimp(&self) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let res = rsym_simplify::ratsimp(&mut guard.arena, root).map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    #[pyo3(signature = (combine = "all", force = false))]
    fn powsimp(&self, combine: &str, force: bool) -> PyResult<Expr> {
        let comb = rsym_simplify::PowCombine::parse(combine).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown powsimp combine mode '{combine}' (expected all|base|exp)"
            ))
        })?;
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let res = rsym_simplify::powsimp(&mut guard.arena, root, comb, force)
            .map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    #[pyo3(signature = (force = false))]
    fn powdenest(&self, force: bool) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let res = rsym_simplify::powdenest(&mut guard.arena, root, force)
            .map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    #[pyo3(signature = (force = false))]
    fn logcombine(&self, force: bool) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let res = rsym_simplify::logcombine(&mut guard.arena, root, force)
            .map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn radsimp(&self) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let res = rsym_simplify::radsimp(&mut guard.arena, root).map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn collect(&self, syms: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let sym_ops: Vec<PyOperand> = if syms.is_instance_of::<Expr>() {
            vec![extract_py_operand(&self.ctx, syms)?]
        } else {
            syms.try_iter()?
                .map(|it| extract_py_operand(&self.ctx, &it?))
                .collect::<PyResult<_>>()?
        };
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let mut sids = Vec::with_capacity(sym_ops.len());
        for op in sym_ops {
            sids.push(intern_operand(&mut guard, op).map_err(map_arena_err)?);
        }
        let res = rsym_simplify::collect(&mut guard.arena, root, &sids).map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn exptrigsimp(&self) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let res = rsym_simplify::exptrigsimp(&mut guard.arena, root).map_err(map_simplify_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn count_ops(&self) -> usize {
        let guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        rsym_simplify::count_ops(&guard.arena, root)
    }

    fn __str__(&self) -> String {
        let guard = self.ctx.lock_state();
        let id = guard.get_root(self.slot);
        guard.arena.display_expr(id)
    }

    fn __repr__(&self) -> String {
        let guard = self.ctx.lock_state();
        let id = guard.get_root(self.slot);
        format!("Expr(id={}, {})", id.raw(), guard.arena.display_expr(id))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(other_expr) = other.cast::<Expr>() else {
            return Ok(false);
        };
        let other_ref = other_expr.borrow();
        if !Arc::ptr_eq(&self.ctx, &other_ref.ctx) {
            return Ok(false);
        }
        let guard = self.ctx.lock_state();
        Ok(guard.get_root(self.slot) == guard.get_root(other_ref.slot))
    }

    fn __hash__(&self) -> isize {
        let guard = self.ctx.lock_state();
        let id = guard.get_root(self.slot);
        let mut h = DefaultHasher::new();
        (Arc::as_ptr(&self.ctx) as usize).hash(&mut h);
        id.raw().hash(&mut h);
        h.finish() as isize
    }

    fn __pos__(&self) -> Expr {
        let mut guard = self.ctx.lock_state();
        let id = guard.get_root(self.slot);
        let slot = guard.alloc_root(id, &self.ctx.pending_frees);
        drop(guard);
        Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        }
    }

    fn __neg__(&self) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let id = guard.get_root(self.slot);
        let res = guard.arena.neg(id).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn __add__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, other, false, Arena::add)
    }
    fn __radd__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, other, true, Arena::add)
    }
    fn __sub__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, other, false, Arena::sub)
    }
    fn __rsub__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, other, true, Arena::sub)
    }
    fn __mul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, other, false, Arena::mul)
    }
    fn __rmul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, other, true, Arena::mul)
    }
    fn __truediv__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, other, false, Arena::div)
    }
    fn __rtruediv__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary_op(py, other, true, Arena::div)
    }
    fn __pow__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err(
                "3-argument pow() with modulo is not supported for rsym.Expr",
            ));
        }
        self.binary_op(py, other, false, Arena::pow)
    }
    fn __rpow__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err(
                "3-argument pow() with modulo is not supported for rsym.Expr",
            ));
        }
        self.binary_op(py, other, true, Arena::pow)
    }

    #[pyo3(signature = (evaluate = true))]
    fn to_sympy(&self, py: Python<'_>, evaluate: bool) -> PyResult<Py<PyAny>> {
        let (nodes, root) = {
            let guard = self.ctx.lock_state();
            let id = guard.get_root(self.slot);
            snapshot_dag_iter(&guard.arena, id)
        };
        let sp = SymPySingletons::load(py)?;
        build_sympy_from_snapshot(py, &nodes, root, &sp, evaluate)
    }
}

// --- Default module-level ergonomic API ---

#[pyfunction]
fn default_context() -> Context {
    Context {
        inner: default_ctx_arc(),
    }
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(name = "Symbol", signature = (
    name,
    commutative = None,
    real = None,
    positive = None,
    nonnegative = None,
    negative = None,
    zero = None,
    integer = None,
    rational = None,
    even = None,
    odd = None,
    finite = None,
    infinite = None,
))]
fn py_symbol(
    name: &str,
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
) -> PyResult<Expr> {
    default_context().symbol(
        name,
        commutative,
        real,
        positive,
        nonnegative,
        negative,
        zero,
        integer,
        rational,
        even,
        odd,
        finite,
        infinite,
    )
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    names,
    commutative = None,
    real = None,
    positive = None,
    nonnegative = None,
    negative = None,
    zero = None,
    integer = None,
    rational = None,
    even = None,
    odd = None,
    finite = None,
    infinite = None,
))]
fn symbols(
    py: Python<'_>,
    names: &str,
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
) -> PyResult<Py<PyAny>> {
    let ctx = default_context();
    let parts: Vec<&str> = names
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .collect();
    if parts.len() == 1 {
        let e = ctx.symbol(
            parts[0],
            commutative,
            real,
            positive,
            nonnegative,
            negative,
            zero,
            integer,
            rational,
            even,
            odd,
            finite,
            infinite,
        )?;
        return Ok(Py::new(py, e)?.into_any());
    }
    let mut out = Vec::with_capacity(parts.len());
    for name in parts {
        out.push(ctx.symbol(
            name,
            commutative,
            real,
            positive,
            nonnegative,
            negative,
            zero,
            integer,
            rational,
            even,
            odd,
            finite,
            infinite,
        )?);
    }
    Ok(PyTuple::new(py, out)?.into_any().unbind())
}

#[pyfunction]
#[pyo3(name = "Integer")]
fn py_integer(value: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().int(value)
}
#[pyfunction]
#[pyo3(name = "Rational")]
fn py_rational(num: i64, den: i64) -> PyResult<Expr> {
    default_context().rat(num, den)
}
#[pyfunction]
#[pyo3(name = "Float")]
fn py_float(value: f64) -> PyResult<Expr> {
    default_context().float64(value)
}
#[pyfunction]
#[pyo3(signature = (src, symbols = None))]
fn parse(src: &str, symbols: Option<&Bound<'_, PyDict>>) -> PyResult<Expr> {
    default_context().parse(src, symbols)
}
#[pyfunction]
fn from_sympy(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().from_sympy(py, obj)
}

#[pyfunction]
fn sqrt(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().sqrt(arg)
}
#[pyfunction]
fn sin(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().sin(arg)
}
#[pyfunction]
fn cos(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().cos(arg)
}
#[pyfunction]
fn tan(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().tan(arg)
}
#[pyfunction]
fn exp(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().exp(arg)
}
#[pyfunction]
fn log(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().log(arg)
}
#[pyfunction]
#[pyo3(name = "Abs")]
fn py_abs(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().abs(arg)
}
#[pyfunction]
fn sinh(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().sinh(arg)
}
#[pyfunction]
fn cosh(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().cosh(arg)
}
#[pyfunction]
fn tanh(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().tanh(arg)
}
#[pyfunction]
fn asin(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().asin(arg)
}
#[pyfunction]
fn acos(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().acos(arg)
}
#[pyfunction]
fn atan(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().atan(arg)
}
#[pyfunction]
fn atan2(y: &Bound<'_, PyAny>, x: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().atan2(y, x)
}
#[pyfunction]
#[pyo3(name = "Min", signature = (*args))]
fn py_min(args: &Bound<'_, PyTuple>) -> PyResult<Expr> {
    default_context().min(args)
}
#[pyfunction]
#[pyo3(name = "Max", signature = (*args))]
fn py_max(args: &Bound<'_, PyTuple>) -> PyResult<Expr> {
    default_context().max(args)
}
#[pyfunction]
#[pyo3(name = "Derivative", signature = (expr, *vars))]
fn py_derivative(expr: &Bound<'_, PyAny>, vars: &Bound<'_, PyTuple>) -> PyResult<Expr> {
    default_context().derivative(expr, vars)
}
fn map_matrix_err(err: rsym_matrices::MatrixError) -> PyErr {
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

fn alloc_matrix_from_dense(
    ctx: &Arc<SharedContext>,
    guard: &mut PyContext,
    m: rsym_matrices::DenseMatrix,
) -> Matrix {
    let mut slots = Vec::with_capacity(m.data.len());
    for id in m.data {
        slots.push(guard.alloc_root(id, &ctx.pending_frees));
    }
    Matrix {
        ctx: Arc::clone(ctx),
        rows: m.rows,
        cols: m.cols,
        slots,
    }
}

fn alloc_sparse_from_csr(
    ctx: &Arc<SharedContext>,
    guard: &mut PyContext,
    s: rsym_matrices::SparseMatrix,
) -> SparseMatrix {
    let mut value_slots = Vec::with_capacity(s.values.len());
    for id in s.values {
        value_slots.push(guard.alloc_root(id, &ctx.pending_frees));
    }
    SparseMatrix {
        ctx: Arc::clone(ctx),
        rows: s.rows,
        cols: s.cols,
        row_ptr: s.row_ptr,
        col_idx: s.col_idx,
        value_slots,
    }
}

fn extract_matrix_elem(ctx: &Arc<SharedContext>, obj: &Bound<'_, PyAny>) -> PyResult<PyOperand> {
    if let Ok(op) = extract_py_operand(ctx, obj) {
        return Ok(op);
    }
    Err(PyTypeError::new_err(format!(
        "unsupported matrix entry type: {}",
        obj.get_type().name()?
    )))
}

fn infer_ctx_from_matrix_args(args: &Bound<'_, PyTuple>) -> Arc<SharedContext> {
    if args.len() == 1
        && let Ok(first) = args.get_item(0)
        && let Ok(it) = first.try_iter()
    {
        for item in it.flatten() {
            if let Ok(e) = item.cast::<Expr>() {
                return Arc::clone(&e.borrow().ctx);
            }
            if let Ok(sub) = item.try_iter() {
                for cell in sub.flatten() {
                    if let Ok(e) = cell.cast::<Expr>() {
                        return Arc::clone(&e.borrow().ctx);
                    }
                }
            }
        }
    } else if args.len() == 3
        && let Ok(flat) = args.get_item(2)
        && let Ok(it) = flat.try_iter()
    {
        for item in it.flatten() {
            if let Ok(e) = item.cast::<Expr>() {
                return Arc::clone(&e.borrow().ctx);
            }
        }
    }
    default_ctx_arc()
}

fn build_matrix_from_args(ctx: &Arc<SharedContext>, args: &Bound<'_, PyTuple>) -> PyResult<Matrix> {
    let (rows, cols, ops): (usize, usize, Vec<PyOperand>) = match args.len() {
        0 => (0, 0, Vec::new()),
        1 => {
            let arg = args.get_item(0)?;
            if let Ok(m) = arg.cast::<Matrix>() {
                let mref = m.borrow();
                ensure_same_ctx(ctx, &mref.ctx)?;
                let mut guard = ctx.lock_state();
                let ids: Vec<ExprId> = mref.slots.iter().map(|&s| guard.get_root(s)).collect();
                let dm = rsym_matrices::DenseMatrix {
                    rows: mref.rows,
                    cols: mref.cols,
                    data: ids,
                };
                return Ok(alloc_matrix_from_dense(ctx, &mut guard, dm));
            }
            // SymPy Matrix interop via `.rows`, `.cols`, `.tolist()`
            if arg.hasattr("rows")? && arg.hasattr("cols")? && arg.hasattr("tolist")? {
                let r = arg.getattr("rows")?.extract::<usize>()?;
                let c = arg.getattr("cols")?.extract::<usize>()?;
                let list = arg.call_method0("tolist")?;
                let mut ops = Vec::with_capacity(r * c);
                for row_obj in list.try_iter()? {
                    for cell in row_obj?.try_iter()? {
                        let cell_b = cell?;
                        let ctx_wrap = Context {
                            inner: Arc::clone(ctx),
                        };
                        let e = ctx_wrap.from_sympy(arg.py(), &cell_b)?;
                        let guard = ctx.lock_state();
                        let eid = guard.get_root(e.slot);
                        drop(guard);
                        let mut guard2 = ctx.lock_state();
                        let slot = guard2.alloc_root(eid, &ctx.pending_frees);
                        drop(guard2);
                        ops.push(PyOperand::Slot(slot));
                    }
                }
                let mut guard = ctx.lock_state();
                let mut ids = Vec::with_capacity(ops.len());
                for op in ops {
                    if let PyOperand::Slot(s) = op {
                        ids.push(guard.get_root(s));
                        ctx.enqueue_free(s);
                    }
                }
                let dm = rsym_matrices::DenseMatrix::new(r, c, ids).map_err(map_matrix_err)?;
                return Ok(alloc_matrix_from_dense(ctx, &mut guard, dm));
            }
            let items: Vec<Bound<'_, PyAny>> = arg.try_iter()?.collect::<PyResult<_>>()?;
            if items.is_empty() {
                (0, 0, Vec::new())
            } else {
                let first_is_row = !items[0].is_instance_of::<Expr>()
                    && !items[0].is_instance_of::<PyInt>()
                    && !items[0].is_instance_of::<PyFloat>()
                    && !items[0].is_instance_of::<PyBool>()
                    && items[0].try_iter().is_ok();
                if first_is_row {
                    let r = items.len();
                    let first_row: Vec<Bound<'_, PyAny>> =
                        items[0].try_iter()?.collect::<PyResult<_>>()?;
                    let c = first_row.len();
                    let mut ops = Vec::with_capacity(r * c);
                    for cell in &first_row {
                        ops.push(extract_matrix_elem(ctx, cell)?);
                    }
                    for (ri, row_obj) in items.iter().enumerate().skip(1) {
                        let row: Vec<Bound<'_, PyAny>> =
                            row_obj.try_iter()?.collect::<PyResult<_>>()?;
                        if row.len() != c {
                            return Err(PyValueError::new_err(format!(
                                "matrix row {ri} has length {}, expected {c}",
                                row.len()
                            )));
                        }
                        for cell in &row {
                            ops.push(extract_matrix_elem(ctx, cell)?);
                        }
                    }
                    (r, c, ops)
                } else {
                    let r = items.len();
                    let mut ops = Vec::with_capacity(r);
                    for cell in &items {
                        ops.push(extract_matrix_elem(ctx, cell)?);
                    }
                    (r, 1, ops)
                }
            }
        }
        3 => {
            let r = args.get_item(0)?.extract::<usize>()?;
            let c = args.get_item(1)?.extract::<usize>()?;
            let flat = args.get_item(2)?;
            let items: Vec<Bound<'_, PyAny>> = flat.try_iter()?.collect::<PyResult<_>>()?;
            if items.len() != r * c {
                return Err(PyValueError::new_err(format!(
                    "expected {} elements for ({r}, {c}), got {}",
                    r * c,
                    items.len()
                )));
            }
            let mut ops = Vec::with_capacity(items.len());
            for cell in &items {
                ops.push(extract_matrix_elem(ctx, cell)?);
            }
            (r, c, ops)
        }
        _ => {
            return Err(PyTypeError::new_err(
                "Matrix() expects (), (rows_or_vec), or (rows, cols, flat_list)",
            ));
        }
    };

    let mut guard = ctx.lock_state();
    let mut ids = Vec::with_capacity(ops.len());
    for op in ops {
        ids.push(intern_operand(&mut guard, op).map_err(map_arena_err)?);
    }
    let dm = rsym_matrices::DenseMatrix::new(rows, cols, ids).map_err(map_matrix_err)?;
    let mat = alloc_matrix_from_dense(ctx, &mut guard, dm);
    guard.maybe_safepoint_gc(&ctx.pending_frees);
    Ok(mat)
}

fn normalize_index(idx: isize, len: usize) -> PyResult<usize> {
    let i = if idx < 0 { idx + len as isize } else { idx };
    if i < 0 || i >= len as isize {
        Err(PyIndexError::new_err(format!(
            "matrix index {idx} out of range for size {len}"
        )))
    } else {
        Ok(i as usize)
    }
}

fn expand_slice_indices(obj: &Bound<'_, PyAny>, len: usize) -> PyResult<Vec<usize>> {
    if let Ok(sl) = obj.cast::<PySlice>() {
        let ind = sl.indices(len as isize)?;
        let mut out = Vec::new();
        let mut cur = ind.start;
        if ind.step > 0 {
            while cur < ind.stop {
                out.push(cur as usize);
                cur += ind.step;
            }
        } else {
            while cur > ind.stop {
                out.push(cur as usize);
                cur += ind.step;
            }
        }
        Ok(out)
    } else {
        Ok(vec![normalize_index(obj.extract::<isize>()?, len)?])
    }
}

/// Domain-backed dense symbolic matrix (`IBig`/`PolyZZ` Bareiss & Berkowitz).
#[pyclass]
pub struct Matrix {
    ctx: Arc<SharedContext>,
    rows: usize,
    cols: usize,
    slots: Vec<u32>,
}

impl Drop for Matrix {
    fn drop(&mut self) {
        for &slot in &self.slots {
            self.ctx.enqueue_free(slot);
        }
    }
}

impl Matrix {
    fn dense_locked(&self, guard: &PyContext) -> rsym_matrices::DenseMatrix {
        let data = self.slots.iter().map(|&s| guard.get_root(s)).collect();
        rsym_matrices::DenseMatrix {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }

    fn apply_scalar(&self, other: &Bound<'_, PyAny>, reverse: bool) -> PyResult<Matrix> {
        let op = extract_py_operand(&self.ctx, other)?;
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let s = intern_operand(&mut guard, op).map_err(map_arena_err)?;
        let _ = reverse;
        let out = dm.scale(&mut guard.arena, s).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.ctx, &mut guard, out))
    }
}

#[pymethods]
impl Matrix {
    #[new]
    #[pyo3(signature = (*args))]
    fn new(args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let ctx = infer_ctx_from_matrix_args(args);
        build_matrix_from_args(&ctx, args)
    }

    #[getter]
    fn rows(&self) -> usize {
        self.rows
    }

    #[getter]
    fn cols(&self) -> usize {
        self.cols
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    #[getter]
    #[pyo3(name = "T")]
    fn t(&self) -> Matrix {
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let tr = dm.transpose();
        alloc_matrix_from_dense(&self.ctx, &mut guard, tr)
    }

    fn __len__(&self) -> usize {
        self.slots.len()
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(tup) = key.cast::<PyTuple>() {
            if tup.len() != 2 {
                return Err(PyIndexError::new_err("matrix indexing expects 1 or 2 indices"));
            }
            let r_key = tup.get_item(0)?;
            let c_key = tup.get_item(1)?;
            let r_is_int = r_key.is_instance_of::<PyInt>();
            let c_is_int = c_key.is_instance_of::<PyInt>();
            if r_is_int && c_is_int {
                let r = normalize_index(r_key.extract::<isize>()?, self.rows)?;
                let c = normalize_index(c_key.extract::<isize>()?, self.cols)?;
                let mut guard = self.ctx.lock_state();
                let id = guard.get_root(self.slots[r * self.cols + c]);
                let slot = guard.alloc_root(id, &self.ctx.pending_frees);
                drop(guard);
                return Ok(Py::new(
                    py,
                    Expr {
                        ctx: Arc::clone(&self.ctx),
                        slot,
                    },
                )?
                .into_any());
            }
            let r_idxs = expand_slice_indices(&r_key, self.rows)?;
            let c_idxs = expand_slice_indices(&c_key, self.cols)?;
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            let sub = dm.slice(&r_idxs, &c_idxs).map_err(map_matrix_err)?;
            let m = alloc_matrix_from_dense(&self.ctx, &mut guard, sub);
            drop(guard);
            return Ok(Py::new(py, m)?.into_any());
        }
        let idx = normalize_index(key.extract::<isize>()?, self.slots.len())?;
        let mut guard = self.ctx.lock_state();
        let id = guard.get_root(self.slots[idx]);
        let slot = guard.alloc_root(id, &self.ctx.pending_frees);
        drop(guard);
        Ok(Py::new(
            py,
            Expr {
                ctx: Arc::clone(&self.ctx),
                slot,
            },
        )?
        .into_any())
    }

    fn tolist(&self) -> Vec<Vec<Expr>> {
        let mut guard = self.ctx.lock_state();
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let mut row = Vec::with_capacity(self.cols);
            for c in 0..self.cols {
                let id = guard.get_root(self.slots[r * self.cols + c]);
                let slot = guard.alloc_root(id, &self.ctx.pending_frees);
                row.push(Expr {
                    ctx: Arc::clone(&self.ctx),
                    slot,
                });
            }
            out.push(row);
        }
        out
    }

    #[pyo3(signature = (evaluate = true))]
    fn to_sympy(&self, py: Python<'_>, evaluate: bool) -> PyResult<Py<PyAny>> {
        let mut rows_py = Vec::with_capacity(self.rows);
        for row in self.tolist() {
            let mut r_py = Vec::with_capacity(self.cols);
            for e in row {
                r_py.push(e.to_sympy(py, evaluate)?);
            }
            rows_py.push(r_py);
        }
        let sympy = py.import("sympy")?;
        let mat_cls = sympy.getattr("Matrix")?;
        Ok(mat_cls.call1((rows_py,))?.unbind())
    }

    fn to_sparse(&self) -> SparseMatrix {
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let sp = dm.to_sparse(&guard.arena);
        alloc_sparse_from_csr(&self.ctx, &mut guard, sp)
    }

    fn __str__(&self) -> String {
        let guard = self.ctx.lock_state();
        let mut rows_s = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let mut cells = Vec::with_capacity(self.cols);
            for c in 0..self.cols {
                let id = guard.get_root(self.slots[r * self.cols + c]);
                cells.push(guard.arena.display_expr(id));
            }
            rows_s.push(format!("[{}]", cells.join(", ")));
        }
        format!("Matrix([{}])", rows_s.join(", "))
    }

    fn __repr__(&self) -> String {
        self.__str__()
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(om) = other.cast::<Matrix>() else {
            return Ok(false);
        };
        let oref = om.borrow();
        if !Arc::ptr_eq(&self.ctx, &oref.ctx) || self.rows != oref.rows || self.cols != oref.cols {
            return Ok(false);
        }
        let guard = self.ctx.lock_state();
        Ok(self
            .slots
            .iter()
            .zip(oref.slots.iter())
            .all(|(&a, &b)| guard.get_root(a) == guard.get_root(b)))
    }

    fn __neg__(&self) -> PyResult<Matrix> {
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let out = dm.neg(&mut guard.arena).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.ctx, &mut guard, out))
    }

    fn __add__(&self, other: &Matrix) -> PyResult<Matrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let a = self.dense_locked(&guard);
        let b = other.dense_locked(&guard);
        let out = a.add(&mut guard.arena, &b).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.ctx, &mut guard, out))
    }

    fn __sub__(&self, other: &Matrix) -> PyResult<Matrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let a = self.dense_locked(&guard);
        let b = other.dense_locked(&guard);
        let out = a.sub(&mut guard.arena, &b).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.ctx, &mut guard, out))
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Matrix> {
        if let Ok(om) = other.cast::<Matrix>() {
            let oref = om.borrow();
            ensure_same_ctx(&self.ctx, &oref.ctx)?;
            let mut guard = self.ctx.lock_state();
            let a = self.dense_locked(&guard);
            let b = oref.dense_locked(&guard);
            let out = a.matmul(&mut guard.arena, &b).map_err(map_matrix_err)?;
            let mat = alloc_matrix_from_dense(&self.ctx, &mut guard, out);
            guard.maybe_safepoint_gc(&self.ctx.pending_frees);
            return Ok(mat);
        }
        self.apply_scalar(other, false)
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Matrix> {
        self.apply_scalar(other, true)
    }

    fn __matmul__(&self, other: &Matrix) -> PyResult<Matrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let a = self.dense_locked(&guard);
        let b = other.dense_locked(&guard);
        let out = a.matmul(&mut guard.arena, &b).map_err(map_matrix_err)?;
        let mat = alloc_matrix_from_dense(&self.ctx, &mut guard, out);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        Ok(mat)
    }

    fn trace(&self) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let tr = dm.trace(&mut guard.arena).map_err(map_matrix_err)?;
        let slot = guard.alloc_root(tr, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn hstack(&self, other: &Matrix) -> PyResult<Matrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let out = self
            .dense_locked(&guard)
            .hstack(&other.dense_locked(&guard))
            .map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.ctx, &mut guard, out))
    }

    fn vstack(&self, other: &Matrix) -> PyResult<Matrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let out = self
            .dense_locked(&guard)
            .vstack(&other.dense_locked(&guard))
            .map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.ctx, &mut guard, out))
    }

    fn det(&self) -> PyResult<Expr> {
        if self.rows != self.cols {
            return Err(map_matrix_err(rsym_matrices::MatrixError::NotSquare {
                rows: self.rows,
                cols: self.cols,
            }));
        }
        let lifted = {
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            rsym_matrices::try_lift_matrix(&mut guard.arena, dm.rows, dm.cols, &dm.data, &[])
        };
        if let Some(lm) = lifted {
            // Bareiss runs completely lock-free!
            let rq = lm.det().map_err(map_matrix_err)?;
            let gens = lm.gens().to_vec();
            let mut guard = self.ctx.lock_state();
            let id = rq.into_expr(&mut guard.arena, &gens).map_err(map_matrix_err)?;
            let slot = guard.alloc_root(id, &self.ctx.pending_frees);
            guard.maybe_safepoint_gc(&self.ctx.pending_frees);
            drop(guard);
            return Ok(Expr {
                ctx: Arc::clone(&self.ctx),
                slot,
            });
        }
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let id = rsym_matrices::det(&mut guard.arena, &dm).map_err(map_matrix_err)?;
        let slot = guard.alloc_root(id, &self.ctx.pending_frees);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn rank(&self) -> PyResult<usize> {
        let lifted = {
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            rsym_matrices::try_lift_matrix(&mut guard.arena, dm.rows, dm.cols, &dm.data, &[])
        };
        if let Some(lm) = lifted {
            return Ok(lm.rank());
        }
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        rsym_matrices::rank(&mut guard.arena, &dm).map_err(map_matrix_err)
    }

    fn rref(&self) -> PyResult<(Matrix, Vec<usize>)> {
        let lifted = {
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            rsym_matrices::try_lift_matrix(&mut guard.arena, dm.rows, dm.cols, &dm.data, &[])
        };
        if let Some(lm) = lifted {
            let (rows, cols, rqs, pivots) = lm.rref();
            let gens = lm.gens().to_vec();
            let mut guard = self.ctx.lock_state();
            let mut data = Vec::with_capacity(rqs.len());
            for rq in rqs {
                data.push(rq.into_expr(&mut guard.arena, &gens).map_err(map_matrix_err)?);
            }
            let mat = alloc_matrix_from_dense(
                &self.ctx,
                &mut guard,
                rsym_matrices::DenseMatrix { rows, cols, data },
            );
            guard.maybe_safepoint_gc(&self.ctx.pending_frees);
            return Ok((mat, pivots));
        }
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let (out, pivots) = rsym_matrices::rref(&mut guard.arena, &dm).map_err(map_matrix_err)?;
        let mat = alloc_matrix_from_dense(&self.ctx, &mut guard, out);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        Ok((mat, pivots))
    }

    fn inv(&self) -> PyResult<Matrix> {
        if self.rows != self.cols {
            return Err(map_matrix_err(rsym_matrices::MatrixError::NotSquare {
                rows: self.rows,
                cols: self.cols,
            }));
        }
        let lifted = {
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            rsym_matrices::try_lift_matrix(&mut guard.arena, dm.rows, dm.cols, &dm.data, &[])
        };
        if let Some(lm) = lifted {
            let (n, rqs) = lm.inv().map_err(map_matrix_err)?;
            let gens = lm.gens().to_vec();
            let mut guard = self.ctx.lock_state();
            let mut data = Vec::with_capacity(rqs.len());
            for rq in rqs {
                data.push(rq.into_expr(&mut guard.arena, &gens).map_err(map_matrix_err)?);
            }
            let mat = alloc_matrix_from_dense(
                &self.ctx,
                &mut guard,
                rsym_matrices::DenseMatrix {
                    rows: n,
                    cols: n,
                    data,
                },
            );
            guard.maybe_safepoint_gc(&self.ctx.pending_frees);
            return Ok(mat);
        }
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let out = rsym_matrices::inv(&mut guard.arena, &dm).map_err(map_matrix_err)?;
        let mat = alloc_matrix_from_dense(&self.ctx, &mut guard, out);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        Ok(mat)
    }

    fn nullspace(&self) -> PyResult<Vec<Matrix>> {
        let lifted = {
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            rsym_matrices::try_lift_matrix(&mut guard.arena, dm.rows, dm.cols, &dm.data, &[])
        };
        if let Some(lm) = lifted {
            let vecs = lm.nullspace();
            let gens = lm.gens().to_vec();
            let mut guard = self.ctx.lock_state();
            let mut out = Vec::with_capacity(vecs.len());
            for v in vecs {
                let mut data = Vec::with_capacity(v.len());
                for rq in v {
                    data.push(rq.into_expr(&mut guard.arena, &gens).map_err(map_matrix_err)?);
                }
                out.push(alloc_matrix_from_dense(
                    &self.ctx,
                    &mut guard,
                    rsym_matrices::DenseMatrix {
                        rows: self.cols,
                        cols: 1,
                        data,
                    },
                ));
            }
            guard.maybe_safepoint_gc(&self.ctx.pending_frees);
            return Ok(out);
        }
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let vecs = rsym_matrices::nullspace(&mut guard.arena, &dm).map_err(map_matrix_err)?;
        let out = vecs
            .into_iter()
            .map(|v| alloc_matrix_from_dense(&self.ctx, &mut guard, v))
            .collect();
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        Ok(out)
    }

    fn columnspace(&self) -> PyResult<Vec<Matrix>> {
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let vecs = rsym_matrices::columnspace(&mut guard.arena, &dm).map_err(map_matrix_err)?;
        let out = vecs
            .into_iter()
            .map(|v| alloc_matrix_from_dense(&self.ctx, &mut guard, v))
            .collect();
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        Ok(out)
    }

    fn lu_solve(&self, rhs: &Matrix) -> PyResult<Matrix> {
        ensure_same_ctx(&self.ctx, &rhs.ctx)?;
        if self.rows != rhs.rows {
            return Err(map_matrix_err(rsym_matrices::MatrixError::ShapeMismatch {
                expected: format!("{} rows", self.rows),
                got: format!("{} rows", rhs.rows),
            }));
        }
        let lifted = {
            let mut guard = self.ctx.lock_state();
            let aug = self
                .dense_locked(&guard)
                .hstack(&rhs.dense_locked(&guard))
                .map_err(map_matrix_err)?;
            rsym_matrices::try_lift_matrix(&mut guard.arena, aug.rows, aug.cols, &aug.data, &[])
        };
        if let Some(lm) = lifted {
            let (rows, cols, rqs) = lm.solve_augmented(self.cols).map_err(map_matrix_err)?;
            let gens = lm.gens().to_vec();
            let mut guard = self.ctx.lock_state();
            let mut data = Vec::with_capacity(rqs.len());
            for rq in rqs {
                data.push(rq.into_expr(&mut guard.arena, &gens).map_err(map_matrix_err)?);
            }
            let mat = alloc_matrix_from_dense(
                &self.ctx,
                &mut guard,
                rsym_matrices::DenseMatrix { rows, cols, data },
            );
            guard.maybe_safepoint_gc(&self.ctx.pending_frees);
            return Ok(mat);
        }
        let mut guard = self.ctx.lock_state();
        let a = self.dense_locked(&guard);
        let b = rhs.dense_locked(&guard);
        let out = rsym_matrices::lu_solve(&mut guard.arena, &a, &b).map_err(map_matrix_err)?;
        let mat = alloc_matrix_from_dense(&self.ctx, &mut guard, out);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        Ok(mat)
    }

    fn solve(&self, rhs: &Matrix) -> PyResult<Matrix> {
        self.lu_solve(rhs)
    }

    #[pyo3(signature = (var = None))]
    fn charpoly(&self, var: Option<&Expr>) -> PyResult<Expr> {
        if self.rows != self.cols {
            return Err(map_matrix_err(rsym_matrices::MatrixError::NotSquare {
                rows: self.rows,
                cols: self.cols,
            }));
        }
        if let Some(v) = var {
            ensure_same_ctx(&self.ctx, &v.ctx)?;
        }
        let lifted = {
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            rsym_matrices::try_lift_matrix(&mut guard.arena, dm.rows, dm.cols, &dm.data, &[])
        };
        if let Some(lm) = lifted {
            let coeffs = lm.charpoly_coeffs().map_err(map_matrix_err)?;
            let gens = lm.gens().to_vec();
            let mut guard = self.ctx.lock_state();
            let vid = match var {
                Some(v) => guard.get_root(v.slot),
                None => guard
                    .arena
                    .intern_symbol("lambda", AssumptionBits::default_symbol())
                    .map_err(map_arena_err)?,
            };
            let id = rsym_matrices::charpoly_coeffs_to_expr(&mut guard.arena, coeffs, &gens, vid)
                .map_err(map_matrix_err)?;
            let slot = guard.alloc_root(id, &self.ctx.pending_frees);
            guard.maybe_safepoint_gc(&self.ctx.pending_frees);
            drop(guard);
            return Ok(Expr {
                ctx: Arc::clone(&self.ctx),
                slot,
            });
        }
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let vid = match var {
            Some(v) => guard.get_root(v.slot),
            None => guard
                .arena
                .intern_symbol("lambda", AssumptionBits::default_symbol())
                .map_err(map_arena_err)?,
        };
        let id = rsym_matrices::charpoly(&mut guard.arena, &dm, vid).map_err(map_matrix_err)?;
        let slot = guard.alloc_root(id, &self.ctx.pending_frees);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn eigenvals(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let pairs: Vec<(Expr, u32)> = {
            let mut guard = self.ctx.lock_state();
            let dm = self.dense_locked(&guard);
            let vals = rsym_matrices::eigenvals(&mut guard.arena, &dm).map_err(map_matrix_err)?;
            let mut out = Vec::with_capacity(vals.len());
            for (id, mult) in vals {
                let slot = guard.alloc_root(id, &self.ctx.pending_frees);
                out.push((
                    Expr {
                        ctx: Arc::clone(&self.ctx),
                        slot,
                    },
                    mult,
                ));
            }
            guard.maybe_safepoint_gc(&self.ctx.pending_frees);
            out
        };
        // Insert into PyDict AFTER releasing `state` mutex (dict.set_item calls Expr::__hash__!).
        let dict = PyDict::new(py);
        for (e, mult) in pairs {
            dict.set_item(e, mult)?;
        }
        Ok(dict.unbind())
    }

    fn eigenvects(&self) -> PyResult<Vec<(Expr, u32, Vec<Matrix>)>> {
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let res = rsym_matrices::eigenvects(&mut guard.arena, &dm).map_err(map_matrix_err)?;
        let mut out = Vec::with_capacity(res.len());
        for (val_id, mult, vecs) in res {
            let slot = guard.alloc_root(val_id, &self.ctx.pending_frees);
            let val_e = Expr {
                ctx: Arc::clone(&self.ctx),
                slot,
            };
            let basis = vecs
                .into_iter()
                .map(|v| alloc_matrix_from_dense(&self.ctx, &mut guard, v))
                .collect();
            out.push((val_e, mult, basis));
        }
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        Ok(out)
    }

    fn jacobian(&self, vars: &Bound<'_, PyAny>) -> PyResult<Matrix> {
        let items: Vec<Bound<'_, PyAny>> = vars.try_iter()?.collect::<PyResult<_>>()?;
        let var_ops: Vec<PyOperand> = items
            .iter()
            .map(|it| extract_py_operand(&self.ctx, it))
            .collect::<PyResult<_>>()?;
        let mut guard = self.ctx.lock_state();
        let dm = self.dense_locked(&guard);
        let mut var_ids = Vec::with_capacity(var_ops.len());
        for op in var_ops {
            var_ids.push(intern_operand(&mut guard, op).map_err(map_arena_err)?);
        }
        let jac =
            rsym_matrices::jacobian(&mut guard.arena, &dm, &var_ids).map_err(map_matrix_err)?;
        let mat = alloc_matrix_from_dense(&self.ctx, &mut guard, jac);
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        Ok(mat)
    }

    #[pyo3(signature = (ratio = 1.7, max_steps = 256))]
    fn simplify(&self, ratio: f64, max_steps: usize) -> PyResult<Matrix> {
        let cfg = rsym_simplify::SimplifyConfig { ratio, max_steps };
        let mut guard = self.ctx.lock_state();
        let mut data = Vec::with_capacity(self.slots.len());
        for &s in &self.slots {
            let id = guard.get_root(s);
            let simp = rsym_simplify::simplify(&mut guard.arena, id, cfg)
                .map_err(map_simplify_err)?;
            data.push(simp);
        }
        let mat = alloc_matrix_from_dense(
            &self.ctx,
            &mut guard,
            rsym_matrices::DenseMatrix {
                rows: self.rows,
                cols: self.cols,
                data,
            },
        );
        guard.maybe_safepoint_gc(&self.ctx.pending_frees);
        Ok(mat)
    }
}

/// CSR (sorted-row) sparse symbolic matrix with root-tracked entries.
#[pyclass]
pub struct SparseMatrix {
    ctx: Arc<SharedContext>,
    rows: usize,
    cols: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    value_slots: Vec<u32>,
}

impl Drop for SparseMatrix {
    fn drop(&mut self) {
        for &slot in &self.value_slots {
            self.ctx.enqueue_free(slot);
        }
    }
}

impl SparseMatrix {
    fn csr_locked(&self, guard: &PyContext) -> rsym_matrices::SparseMatrix {
        rsym_matrices::SparseMatrix {
            rows: self.rows,
            cols: self.cols,
            row_ptr: self.row_ptr.clone(),
            col_idx: self.col_idx.clone(),
            values: self.value_slots.iter().map(|&s| guard.get_root(s)).collect(),
        }
    }

    fn to_py_dense(&self) -> PyResult<Matrix> {
        let mut guard = self.ctx.lock_state();
        let csr = self.csr_locked(&guard);
        let dm = csr.to_dense(&mut guard.arena).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.ctx, &mut guard, dm))
    }
}

#[pymethods]
impl SparseMatrix {
    #[new]
    #[pyo3(signature = (rows, cols, triplets = None))]
    fn new(
        rows: usize,
        cols: usize,
        triplets: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut ctx = default_ctx_arc();
        let mut raw_ops: Vec<(usize, usize, PyOperand)> = Vec::new();
        if let Some(ts) = triplets {
            let items: Vec<Bound<'_, PyAny>> = ts.try_iter()?.collect::<PyResult<_>>()?;
            if let Some(first) = items.first()
                && let Ok(tup) = first.cast::<PyTuple>()
                && tup.len() == 3
                && let Ok(e) = tup.get_item(2)?.cast::<Expr>()
            {
                ctx = Arc::clone(&e.borrow().ctx);
            }
            for item in items {
                let tup = item.cast::<PyTuple>()?;
                if tup.len() != 3 {
                    return Err(PyValueError::new_err("each triplet must be (row, col, value)"));
                }
                let r = tup.get_item(0)?.extract::<usize>()?;
                let c = tup.get_item(1)?.extract::<usize>()?;
                let v = extract_py_operand(&ctx, &tup.get_item(2)?)?;
                raw_ops.push((r, c, v));
            }
        }
        let mut guard = ctx.lock_state();
        let mut ids = Vec::with_capacity(raw_ops.len());
        for (r, c, op) in raw_ops {
            let id = intern_operand(&mut guard, op).map_err(map_arena_err)?;
            ids.push((r, c, id));
        }
        let csr = rsym_matrices::SparseMatrix::from_triplets(&mut guard.arena, rows, cols, &ids)
            .map_err(map_matrix_err)?;
        Ok(alloc_sparse_from_csr(&ctx, &mut guard, csr))
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    #[getter]
    fn rows(&self) -> usize {
        self.rows
    }

    #[getter]
    fn cols(&self) -> usize {
        self.cols
    }

    #[getter]
    fn nnz(&self) -> usize {
        self.value_slots.len()
    }

    #[getter]
    #[pyo3(name = "T")]
    fn t(&self) -> SparseMatrix {
        let mut guard = self.ctx.lock_state();
        let tr = self.csr_locked(&guard).transpose();
        alloc_sparse_from_csr(&self.ctx, &mut guard, tr)
    }

    fn __getitem__(&self, key: (isize, isize)) -> PyResult<Expr> {
        let r = normalize_index(key.0, self.rows)?;
        let c = normalize_index(key.1, self.cols)?;
        let mut guard = self.ctx.lock_state();
        let id = self
            .csr_locked(&guard)
            .get(&mut guard.arena, r, c)
            .map_err(map_matrix_err)?;
        let slot = guard.alloc_root(id, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn to_dense(&self) -> PyResult<Matrix> {
        self.to_py_dense()
    }

    fn __add__(&self, other: &SparseMatrix) -> PyResult<SparseMatrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let a = self.csr_locked(&guard);
        let b = other.csr_locked(&guard);
        let out = a.add(&mut guard.arena, &b).map_err(map_matrix_err)?;
        Ok(alloc_sparse_from_csr(&self.ctx, &mut guard, out))
    }

    fn __sub__(&self, other: &SparseMatrix) -> PyResult<SparseMatrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let a = self.csr_locked(&guard);
        let b = other.csr_locked(&guard);
        let out = a.sub(&mut guard.arena, &b).map_err(map_matrix_err)?;
        Ok(alloc_sparse_from_csr(&self.ctx, &mut guard, out))
    }

    fn __neg__(&self) -> PyResult<SparseMatrix> {
        let mut guard = self.ctx.lock_state();
        let out = self
            .csr_locked(&guard)
            .neg(&mut guard.arena)
            .map_err(map_matrix_err)?;
        Ok(alloc_sparse_from_csr(&self.ctx, &mut guard, out))
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<SparseMatrix> {
        if let Ok(os) = other.cast::<SparseMatrix>() {
            let oref = os.borrow();
            ensure_same_ctx(&self.ctx, &oref.ctx)?;
            let mut guard = self.ctx.lock_state();
            let a = self.csr_locked(&guard);
            let b = oref.csr_locked(&guard);
            let out = a.matmul(&mut guard.arena, &b).map_err(map_matrix_err)?;
            return Ok(alloc_sparse_from_csr(&self.ctx, &mut guard, out));
        }
        let op = extract_py_operand(&self.ctx, other)?;
        let mut guard = self.ctx.lock_state();
        let s = intern_operand(&mut guard, op).map_err(map_arena_err)?;
        let out = self
            .csr_locked(&guard)
            .scale(&mut guard.arena, s)
            .map_err(map_matrix_err)?;
        Ok(alloc_sparse_from_csr(&self.ctx, &mut guard, out))
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<SparseMatrix> {
        let op = extract_py_operand(&self.ctx, other)?;
        let mut guard = self.ctx.lock_state();
        let s = intern_operand(&mut guard, op).map_err(map_arena_err)?;
        let out = self
            .csr_locked(&guard)
            .scale(&mut guard.arena, s)
            .map_err(map_matrix_err)?;
        Ok(alloc_sparse_from_csr(&self.ctx, &mut guard, out))
    }

    fn __matmul__(&self, other: &SparseMatrix) -> PyResult<SparseMatrix> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let mut guard = self.ctx.lock_state();
        let a = self.csr_locked(&guard);
        let b = other.csr_locked(&guard);
        let out = a.matmul(&mut guard.arena, &b).map_err(map_matrix_err)?;
        Ok(alloc_sparse_from_csr(&self.ctx, &mut guard, out))
    }

    fn det(&self) -> PyResult<Expr> {
        self.to_py_dense()?.det()
    }

    fn rank(&self) -> PyResult<usize> {
        self.to_py_dense()?.rank()
    }

    fn rref(&self) -> PyResult<(Matrix, Vec<usize>)> {
        self.to_py_dense()?.rref()
    }

    fn inv(&self) -> PyResult<Matrix> {
        self.to_py_dense()?.inv()
    }

    fn nullspace(&self) -> PyResult<Vec<Matrix>> {
        self.to_py_dense()?.nullspace()
    }

    fn columnspace(&self) -> PyResult<Vec<Matrix>> {
        self.to_py_dense()?.columnspace()
    }

    fn lu_solve(&self, rhs: &Matrix) -> PyResult<Matrix> {
        self.to_py_dense()?.lu_solve(rhs)
    }

    #[pyo3(signature = (var = None))]
    fn charpoly(&self, var: Option<&Expr>) -> PyResult<Expr> {
        self.to_py_dense()?.charpoly(var)
    }
}

fn map_poly_err(err: rsym_polys::PolyError) -> PyErr {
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

fn extract_gens_arg(ctx: &Arc<SharedContext>, gens: &Bound<'_, PyTuple>) -> PyResult<Vec<u32>> {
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

fn collect_expr_gens_py(arena: &Arena, exprs: &[ExprId]) -> Result<Vec<ExprId>, rsym_polys::PolyError> {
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

#[derive(Clone)]
enum PolyInner {
    ZZ(rsym_polys::PolyZZ),
    QQ(rsym_polys::PolyQQ),
}

/// Sparse multivariate polynomial over `ZZ` or `QQ` with bit-packed monomials.
#[pyclass]
pub struct Poly {
    ctx: Arc<SharedContext>,
    gen_slots: Vec<u32>,
    inner: PolyInner,
}

impl Drop for Poly {
    fn drop(&mut self) {
        for &slot in &self.gen_slots {
            self.ctx.enqueue_free(slot);
        }
    }
}

impl Poly {
    fn clone_gen_slots(&self) -> Vec<u32> {
        let mut guard = self.ctx.lock_state();
        let ids: Vec<ExprId> = self.gen_slots.iter().map(|&s| guard.get_root(s)).collect();
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            out.push(guard.alloc_root(id, &self.ctx.pending_frees));
        }
        out
    }

    fn check_compat(&self, other: &Poly) -> PyResult<()> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let guard = self.ctx.lock_state();
        let g1: Vec<ExprId> = self.gen_slots.iter().map(|&s| guard.get_root(s)).collect();
        let g2: Vec<ExprId> = other.gen_slots.iter().map(|&s| guard.get_root(s)).collect();
        drop(guard);
        if g1 != g2 {
            return Err(PyValueError::new_err(
                "polynomials must share identical generator lists",
            ));
        }
        match (&self.inner, &other.inner) {
            (PolyInner::ZZ(a), PolyInner::ZZ(b)) if a.order == b.order => Ok(()),
            (PolyInner::QQ(a), PolyInner::QQ(b)) if a.order() == b.order() => Ok(()),
            _ => Err(PyValueError::new_err(
                "polynomials must share the same domain and monomial order",
            )),
        }
    }
}

#[pymethods]
impl Poly {
    fn num_terms(&self) -> usize {
        match &self.inner {
            PolyInner::ZZ(p) => p.len(),
            PolyInner::QQ(p) => p.len(),
        }
    }

    fn storage_kind(&self) -> &'static str {
        match &self.inner {
            PolyInner::ZZ(p) => p.storage_kind(),
            PolyInner::QQ(p) => p.storage_kind(),
        }
    }

    fn coeff_kind(&self) -> &'static str {
        match &self.inner {
            PolyInner::ZZ(p) => p.coeff_kind(),
            PolyInner::QQ(p) => p.coeff_kind(),
        }
    }

    fn domain(&self) -> &'static str {
        match &self.inner {
            PolyInner::ZZ(_) => "ZZ",
            PolyInner::QQ(_) => "QQ",
        }
    }

    fn order(&self) -> &'static str {
        match &self.inner {
            PolyInner::ZZ(p) => p.order.as_str(),
            PolyInner::QQ(p) => p.order().as_str(),
        }
    }

    fn as_expr(&self) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let gen_ids: Vec<ExprId> = self.gen_slots.iter().map(|&s| guard.get_root(s)).collect();
        let id = match &self.inner {
            PolyInner::ZZ(p) => {
                rsym_polys::poly_zz_to_expr(&mut guard.arena, p, &gen_ids).map_err(map_arena_err)?
            }
            PolyInner::QQ(p) => {
                rsym_polys::poly_qq_to_expr(&mut guard.arena, p, &gen_ids).map_err(map_arena_err)?
            }
        };
        let slot = guard.alloc_root(id, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(op) = other.cast::<Poly>() else {
            return Ok(false);
        };
        let oref = op.borrow();
        if !Arc::ptr_eq(&self.ctx, &oref.ctx) {
            return Ok(false);
        }
        Ok(match (&self.inner, &oref.inner) {
            (PolyInner::ZZ(a), PolyInner::ZZ(b)) => a == b,
            (PolyInner::QQ(a), PolyInner::QQ(b)) => a == b,
            _ => false,
        })
    }

    fn __add__(&self, other: &Poly) -> PyResult<Poly> {
        self.check_compat(other)?;
        let inner = match (&self.inner, &other.inner) {
            (PolyInner::ZZ(a), PolyInner::ZZ(b)) => PolyInner::ZZ(a.add(b)),
            (PolyInner::QQ(a), PolyInner::QQ(b)) => PolyInner::QQ(a.add(b)),
            _ => unreachable!(),
        };
        Ok(Poly {
            ctx: Arc::clone(&self.ctx),
            gen_slots: self.clone_gen_slots(),
            inner,
        })
    }

    fn __sub__(&self, other: &Poly) -> PyResult<Poly> {
        self.check_compat(other)?;
        let inner = match (&self.inner, &other.inner) {
            (PolyInner::ZZ(a), PolyInner::ZZ(b)) => PolyInner::ZZ(a.sub(b)),
            (PolyInner::QQ(a), PolyInner::QQ(b)) => PolyInner::QQ(a.sub(b)),
            _ => unreachable!(),
        };
        Ok(Poly {
            ctx: Arc::clone(&self.ctx),
            gen_slots: self.clone_gen_slots(),
            inner,
        })
    }

    fn __mul__(&self, other: &Poly) -> PyResult<Poly> {
        self.check_compat(other)?;
        let inner = match (&self.inner, &other.inner) {
            (PolyInner::ZZ(a), PolyInner::ZZ(b)) => PolyInner::ZZ(a.mul(b)),
            (PolyInner::QQ(a), PolyInner::QQ(b)) => PolyInner::QQ(a.mul(b)),
            _ => unreachable!(),
        };
        Ok(Poly {
            ctx: Arc::clone(&self.ctx),
            gen_slots: self.clone_gen_slots(),
            inner,
        })
    }

    fn __pow__(&self, exp: u32, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<Poly> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err("3-arg pow() not supported for Poly"));
        }
        let inner = match &self.inner {
            PolyInner::ZZ(a) => PolyInner::ZZ(a.pow(exp)),
            PolyInner::QQ(a) => PolyInner::QQ(a.pow(exp)),
        };
        Ok(Poly {
            ctx: Arc::clone(&self.ctx),
            gen_slots: self.clone_gen_slots(),
            inner,
        })
    }

    fn div_rem(&self, divisor: &Poly) -> PyResult<(Poly, Poly)> {
        self.check_compat(divisor)?;
        let (q, r) = match (&self.inner, &divisor.inner) {
            (PolyInner::ZZ(a), PolyInner::ZZ(b)) => {
                let (q, r) = a.div_rem(b).map_err(map_poly_err)?;
                (PolyInner::ZZ(q), PolyInner::ZZ(r))
            }
            (PolyInner::QQ(a), PolyInner::QQ(b)) => {
                let (q, r) = a.div_rem(b).map_err(map_poly_err)?;
                (PolyInner::QQ(q), PolyInner::QQ(r))
            }
            _ => unreachable!(),
        };
        Ok((
            Poly {
                ctx: Arc::clone(&self.ctx),
                gen_slots: self.clone_gen_slots(),
                inner: q,
            },
            Poly {
                ctx: Arc::clone(&self.ctx),
                gen_slots: self.clone_gen_slots(),
                inner: r,
            },
        ))
    }

    fn try_div_exact(&self, divisor: &Poly) -> PyResult<Option<Poly>> {
        self.check_compat(divisor)?;
        let res = match (&self.inner, &divisor.inner) {
            (PolyInner::ZZ(a), PolyInner::ZZ(b)) => a
                .try_div_exact(b)
                .map_err(map_poly_err)?
                .map(PolyInner::ZZ),
            (PolyInner::QQ(a), PolyInner::QQ(b)) => a
                .try_div_exact(b)
                .map_err(map_poly_err)?
                .map(PolyInner::QQ),
            _ => unreachable!(),
        };
        Ok(res.map(|inner| Poly {
            ctx: Arc::clone(&self.ctx),
            gen_slots: self.clone_gen_slots(),
            inner,
        }))
    }

    fn reduced(&self, divisors: &Bound<'_, PyAny>) -> PyResult<(Vec<Poly>, Poly)> {
        let items: Vec<Bound<'_, PyAny>> = divisors.try_iter()?.collect::<PyResult<_>>()?;
        let self_qq = match &self.inner {
            PolyInner::ZZ(p) => rsym_polys::PolyQQ::from_zz(p.clone()),
            PolyInner::QQ(p) => p.clone(),
        };
        let mut div_qq = Vec::with_capacity(items.len());
        for it in &items {
            let d = it.cast::<Poly>()?;
            self.check_compat_gens_order(&d.borrow())?;
            div_qq.push(match &d.borrow().inner {
                PolyInner::ZZ(p) => rsym_polys::PolyQQ::from_zz(p.clone()),
                PolyInner::QQ(p) => p.clone(),
            });
        }
        let (qs, r) = rsym_polys::poly_reduced(&self_qq, &div_qq).map_err(map_poly_err)?;
        let q_polys = qs
            .into_iter()
            .map(|q| Poly {
                ctx: Arc::clone(&self.ctx),
                gen_slots: self.clone_gen_slots(),
                inner: PolyInner::QQ(q),
            })
            .collect();
        Ok((
            q_polys,
            Poly {
                ctx: Arc::clone(&self.ctx),
                gen_slots: self.clone_gen_slots(),
                inner: PolyInner::QQ(r),
            },
        ))
    }
}

impl Poly {
    fn check_compat_gens_order(&self, other: &Poly) -> PyResult<()> {
        ensure_same_ctx(&self.ctx, &other.ctx)?;
        let guard = self.ctx.lock_state();
        let g1: Vec<ExprId> = self.gen_slots.iter().map(|&s| guard.get_root(s)).collect();
        let g2: Vec<ExprId> = other.gen_slots.iter().map(|&s| guard.get_root(s)).collect();
        drop(guard);
        if g1 != g2 {
            return Err(PyValueError::new_err(
                "polynomials must share identical generator lists",
            ));
        }
        let o1 = match &self.inner {
            PolyInner::ZZ(p) => p.order,
            PolyInner::QQ(p) => p.order(),
        };
        let o2 = match &other.inner {
            PolyInner::ZZ(p) => p.order,
            PolyInner::QQ(p) => p.order(),
        };
        if o1 != o2 {
            return Err(PyValueError::new_err(
                "polynomials must share the same monomial order",
            ));
        }
        Ok(())
    }
}

/// Compiled L1-tiled chunked bytecode VM supporting zero-copy NumPy `f64` batch evaluation.
#[pyclass]
pub struct CompiledExpr {
    inner: rsym_core::CompiledExpr,
}

#[pymethods]
impl CompiledExpr {
    fn num_vars(&self) -> usize {
        self.inner.num_vars()
    }

    fn num_regs(&self) -> usize {
        self.inner.num_regs()
    }

    fn num_insts(&self) -> usize {
        self.inner.num_insts()
    }

    #[pyo3(signature = (*args))]
    fn eval(&self, args: &Bound<'_, PyTuple>) -> PyResult<f64> {
        let mut vals = Vec::with_capacity(args.len());
        for a in args.iter() {
            vals.push(a.extract::<f64>()?);
        }
        self.inner.eval_scalar(&vals).map_err(map_arena_err)
    }

    #[pyo3(signature = (arrays, parallel = true))]
    fn eval_batch(
        &self,
        py: Python<'_>,
        arrays: &Bound<'_, PyAny>,
        parallel: bool,
    ) -> PyResult<Py<PyAny>> {
        let items: Vec<Bound<'_, PyAny>> = arrays.try_iter()?.collect::<PyResult<_>>()?;
        if items.len() != self.inner.num_vars() {
            return Err(PyValueError::new_err(format!(
                "expected {} input arrays, got {}",
                self.inner.num_vars(),
                items.len()
            )));
        }

        // Keep Python buffer pins and fallback owned Vecs alive across `py.detach`.
        enum InputHold {
            Pinned {
                _buf: PyBuffer<f64>,
                ptr: usize,
                len: usize,
            },
            Owned(Vec<f64>),
        }

        let mut holds: Vec<InputHold> = Vec::with_capacity(items.len());
        let mut np_mod: Option<Bound<'_, PyModule>> = None;
        let mut expected_len: Option<usize> = None;

        for item in items {
            let hold = if let Ok(buf) = PyBuffer::<f64>::get(&item) {
                if buf.dimensions() != 1 {
                    return Err(PyValueError::new_err(
                        "eval_batch input arrays must be 1-dimensional",
                    ));
                }
                let len = buf.item_count();
                if buf.is_c_contiguous()
                    && let Some(ptr) = buf.as_slice_ptr()
                {
                    InputHold::Pinned {
                        _buf: buf,
                        ptr: ptr.as_ptr() as *const f64 as usize,
                        len,
                    }
                } else {
                    let mut vec = vec![0.0f64; len];
                    buf.copy_to_slice(py, &mut vec)?;
                    InputHold::Owned(vec)
                }
            } else {
                let np = match np_mod.as_ref() {
                    Some(m) => m,
                    None => {
                        let m = py.import("numpy")?;
                        np_mod = Some(m);
                        np_mod.as_ref().unwrap()
                    }
                };
                let dtype_f64 = np.getattr("float64")?;
                let kwargs = PyDict::new(py);
                kwargs.set_item("dtype", dtype_f64)?;
                let cont = np.call_method("ascontiguousarray", (&item,), Some(&kwargs))?;
                let buf = PyBuffer::<f64>::get(&cont)?;
                if buf.dimensions() != 1 {
                    return Err(PyValueError::new_err(
                        "eval_batch input arrays must be 1-dimensional",
                    ));
                }
                let len = buf.item_count();
                if let Some(ptr) = buf.as_slice_ptr() {
                    InputHold::Pinned {
                        _buf: buf,
                        ptr: ptr.as_ptr() as *const f64 as usize,
                        len,
                    }
                } else {
                    let mut vec = vec![0.0f64; len];
                    buf.copy_to_slice(py, &mut vec)?;
                    InputHold::Owned(vec)
                }
            };

            let cur_len = match &hold {
                InputHold::Pinned { len, .. } => *len,
                InputHold::Owned(v) => v.len(),
            };
            if let Some(el) = expected_len {
                if cur_len != el {
                    return Err(PyValueError::new_err(format!(
                        "all eval_batch input arrays must have equal length ({el} vs {cur_len})"
                    )));
                }
            } else {
                expected_len = Some(cur_len);
            }
            holds.push(hold);
        }

        let n = expected_len.unwrap_or(0);
        let np = match np_mod {
            Some(m) => m,
            None => py.import("numpy")?,
        };
        let dtype_f64 = np.getattr("float64")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", dtype_f64)?;
        let out_arr = np.call_method("empty", (n,), Some(&kwargs))?;
        if n == 0 {
            return Ok(out_arr.unbind());
        }

        let out_buf = PyBuffer::<f64>::get(&out_arr)?;
        let out_ptr = out_buf
            .as_slice_ptr()
            .ok_or_else(|| PyValueError::new_err("output NumPy buffer is not contiguous"))?
            .as_ptr() as *mut f64 as usize;

        let input_ptrs: Vec<(usize, usize)> = holds
            .iter()
            .map(|h| match h {
                InputHold::Pinned { ptr, len, .. } => (*ptr, *len),
                InputHold::Owned(v) => (v.as_ptr() as usize, v.len()),
            })
            .collect();

        let vm = &self.inner;
        let eval_res = py.detach(move || {
            // Safety: all `PyBuffer`s and owned `Vec<f64>`s remain pinned/alive on the caller's
            // stack frame for the entire duration of `py.detach`; `out_arr` is freshly allocated
            // and disjoint from all input arrays.
            let inputs: Vec<&[f64]> = input_ptrs
                .iter()
                .map(|&(p, l)| unsafe { std::slice::from_raw_parts(p as *const f64, l) })
                .collect();
            let out_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f64, n) };
            vm.eval_batch(&inputs, out_slice, parallel)
        });

        drop(out_buf);
        drop(holds);
        eval_res.map_err(map_arena_err)?;
        Ok(out_arr.unbind())
    }
}

#[pyfunction]
fn compile(expr: &Expr, vars: &Bound<'_, PyAny>) -> PyResult<CompiledExpr> {
    expr.compile(vars)
}
#[pyfunction]
fn gcd(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(ae) = a.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&ae.borrow().ctx),
        }
        .gcd(a, b);
    }
    if let Ok(be) = b.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&be.borrow().ctx),
        }
        .gcd(a, b);
    }
    default_context().gcd(a, b)
}
#[pyfunction]
fn sqf_list(expr: &Expr) -> PyResult<(Expr, Vec<(Expr, u32)>)> {
    expr.sqf_list()
}
#[pyfunction]
fn factor_list(expr: &Expr) -> PyResult<(Expr, Vec<(Expr, u32)>)> {
    expr.factor_list()
}
#[pyfunction]
fn factor(expr: &Expr) -> PyResult<Expr> {
    expr.factor()
}
#[pyfunction]
fn lcm(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(ae) = a.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&ae.borrow().ctx),
        }
        .lcm(a, b);
    }
    if let Ok(be) = b.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&be.borrow().ctx),
        }
        .lcm(a, b);
    }
    default_context().lcm(a, b)
}
#[pyfunction]
fn cancel(expr: &Expr) -> PyResult<Expr> {
    expr.cancel()
}
#[pyfunction]
fn together(expr: &Expr) -> PyResult<Expr> {
    expr.together()
}
#[pyfunction]
#[pyo3(signature = (expr, var = None))]
fn apart(expr: &Expr, var: Option<&Expr>) -> PyResult<Expr> {
    expr.apart(var)
}
#[pyfunction]
#[pyo3(signature = (polys, *gens, order = "grevlex", max_steps = rsym_polys::DEFAULT_GROEBNER_MAX_STEPS, max_basis = rsym_polys::DEFAULT_GROEBNER_MAX_BASIS))]
fn groebner(
    polys: &Bound<'_, PyAny>,
    gens: &Bound<'_, PyTuple>,
    order: &str,
    max_steps: usize,
    max_basis: usize,
) -> PyResult<Vec<Py<PyAny>>> {
    let ctx = infer_ctx_from_seq_or_gens(polys, gens).unwrap_or_else(default_context);
    ctx.groebner(polys, gens, order, max_steps, max_basis)
}
#[pyfunction]
#[pyo3(signature = (f, divisors, *gens, order = "grevlex"))]
fn reduced(
    f: &Bound<'_, PyAny>,
    divisors: &Bound<'_, PyAny>,
    gens: &Bound<'_, PyTuple>,
    order: &str,
) -> PyResult<(Vec<Expr>, Expr)> {
    let ctx = if let Ok(fe) = f.cast::<Expr>() {
        Context {
            inner: Arc::clone(&fe.borrow().ctx),
        }
    } else {
        infer_ctx_from_seq_or_gens(divisors, gens).unwrap_or_else(default_context)
    };
    ctx.reduced(f, divisors, gens, order)
}

fn infer_ctx_from_seq_or_gens(seq: &Bound<'_, PyAny>, gens: &Bound<'_, PyTuple>) -> Option<Context> {
    if let Ok(mut it) = seq.try_iter() {
        while let Some(Ok(item)) = it.next() {
            if let Ok(e) = item.cast::<Expr>() {
                return Some(Context {
                    inner: Arc::clone(&e.borrow().ctx),
                });
            }
            if let Ok(p) = item.cast::<Poly>() {
                return Some(Context {
                    inner: Arc::clone(&p.borrow().ctx),
                });
            }
        }
    }
    if let Ok(first) = gens.get_item(0) {
        if let Ok(e) = first.cast::<Expr>() {
            return Some(Context {
                inner: Arc::clone(&e.borrow().ctx),
            });
        }
        if let Ok(mut it) = first.try_iter() {
            while let Some(Ok(item)) = it.next() {
                if let Ok(e) = item.cast::<Expr>() {
                    return Some(Context {
                        inner: Arc::clone(&e.borrow().ctx),
                    });
                }
            }
        }
    }
    None
}

#[pyfunction]
#[pyo3(signature = (expr, var, n = 1))]
fn diff(expr: &Expr, var: &Bound<'_, PyAny>, n: usize) -> PyResult<Expr> {
    expr.diff(var, n)
}
#[pyfunction]
fn expand(expr: &Expr) -> PyResult<Expr> {
    expr.expand()
}
#[pyfunction]
#[pyo3(name = "Poly", signature = (expr, gens, domain = "ZZ", order = "grevlex"))]
fn py_poly(
    expr: &Expr,
    gens: &Bound<'_, PyAny>,
    domain: &str,
    order: &str,
) -> PyResult<Poly> {
    Context {
        inner: Arc::clone(&expr.ctx),
    }
    .poly(expr, gens, domain, order)
}

#[pyfunction]
#[pyo3(signature = (rows, cols = None))]
fn zeros(rows: usize, cols: Option<usize>) -> PyResult<Matrix> {
    default_context().zeros(rows, cols)
}
#[pyfunction]
#[pyo3(signature = (rows, cols = None))]
fn ones(rows: usize, cols: Option<usize>) -> PyResult<Matrix> {
    default_context().ones(rows, cols)
}
#[pyfunction]
fn eye(n: usize) -> PyResult<Matrix> {
    default_context().eye(n)
}
#[pyfunction]
#[pyo3(signature = (*args))]
fn diag(args: &Bound<'_, PyTuple>) -> PyResult<Matrix> {
    let ctx = if let Ok(first) = args.get_item(0) {
        if let Ok(e) = first.cast::<Expr>() {
            Context {
                inner: Arc::clone(&e.borrow().ctx),
            }
        } else if let Ok(mut it) = first.try_iter() {
            it.find_map(|x| x.ok().and_then(|o| o.cast::<Expr>().ok().map(|e| Context { inner: Arc::clone(&e.borrow().ctx) })))
                .unwrap_or_else(default_context)
        } else {
            default_context()
        }
    } else {
        default_context()
    };
    ctx.diag(args)
}
#[pyfunction]
fn hessian(expr: &Expr, vars: &Bound<'_, PyAny>) -> PyResult<Matrix> {
    Context {
        inner: Arc::clone(&expr.ctx),
    }
    .hessian(expr, vars)
}
#[pyfunction]
fn sign(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(e) = arg.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .sign(arg);
    }
    default_context().sign(arg)
}
#[pyfunction]
fn cot(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(e) = arg.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .cot(arg);
    }
    default_context().cot(arg)
}
#[pyfunction]
#[pyo3(name = "Order", signature = (expr, *args))]
fn py_order(expr: &Bound<'_, PyAny>, args: &Bound<'_, PyTuple>) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .order(expr, args);
    }
    default_context().order(expr, args)
}
#[pyfunction]
#[pyo3(name = "AccumBounds")]
fn py_accum_bounds(lo: &Bound<'_, PyAny>, hi: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(e) = lo.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .accum_bounds(lo, hi);
    }
    if let Ok(e) = hi.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .accum_bounds(lo, hi);
    }
    default_context().accum_bounds(lo, hi)
}
#[pyfunction]
#[pyo3(signature = (expr, x = None, x0 = None, n = 6, dir = "+"))]
fn series(
    expr: &Bound<'_, PyAny>,
    x: Option<&Expr>,
    x0: Option<&Bound<'_, PyAny>>,
    n: usize,
    dir: &str,
) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .series(expr, x, x0, n, dir);
    }
    if let Some(xs) = x {
        return Context {
            inner: Arc::clone(&xs.ctx),
        }
        .series(expr, x, x0, n, dir);
    }
    default_context().series(expr, x, x0, n, dir)
}
#[pyfunction]
fn leadterm(expr: &Bound<'_, PyAny>, x: &Expr) -> PyResult<(Expr, Expr)> {
    Context {
        inner: Arc::clone(&x.ctx),
    }
    .leadterm(expr, x)
}
#[pyfunction]
#[pyo3(signature = (expr, x, z0, dir = "+"))]
fn limit(
    expr: &Bound<'_, PyAny>,
    x: &Expr,
    z0: &Bound<'_, PyAny>,
    dir: &str,
) -> PyResult<Expr> {
    Context {
        inner: Arc::clone(&x.ctx),
    }
    .limit(expr, x, z0, dir)
}

#[pyfunction]
#[pyo3(signature = (expr, ratio = 1.7, max_steps = 256))]
fn simplify(expr: &Bound<'_, PyAny>, ratio: f64, max_steps: usize) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .simplify(expr, ratio, max_steps);
    }
    default_context().simplify(expr, ratio, max_steps)
}
#[pyfunction]
fn trigsimp(expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .trigsimp(expr);
    }
    default_context().trigsimp(expr)
}
#[pyfunction]
fn ratsimp(expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .ratsimp(expr);
    }
    default_context().ratsimp(expr)
}
#[pyfunction]
#[pyo3(signature = (expr, combine = "all", force = false))]
fn powsimp(expr: &Bound<'_, PyAny>, combine: &str, force: bool) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .powsimp(expr, combine, force);
    }
    default_context().powsimp(expr, combine, force)
}
#[pyfunction]
#[pyo3(signature = (expr, force = false))]
fn powdenest(expr: &Bound<'_, PyAny>, force: bool) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .powdenest(expr, force);
    }
    default_context().powdenest(expr, force)
}
#[pyfunction]
#[pyo3(signature = (expr, force = false))]
fn logcombine(expr: &Bound<'_, PyAny>, force: bool) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .logcombine(expr, force);
    }
    default_context().logcombine(expr, force)
}
#[pyfunction]
fn radsimp(expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .radsimp(expr);
    }
    default_context().radsimp(expr)
}
#[pyfunction]
fn collect(expr: &Bound<'_, PyAny>, syms: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .collect(expr, syms);
    }
    default_context().collect(expr, syms)
}
#[pyfunction]
fn exptrigsimp(expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .exptrigsimp(expr);
    }
    default_context().exptrigsimp(expr)
}
#[pyfunction]
fn count_ops(expr: &Expr) -> usize {
    expr.count_ops()
}

#[pyfunction]
fn expr_node_size() -> usize {
    std::mem::size_of::<ExprNode>()
}
#[pyfunction]
fn expr_meta_size() -> usize {
    std::mem::size_of::<ExprMeta>()
}
#[pyfunction]
fn build_target() -> &'static str {
    if cfg!(target_env = "msvc") {
        "msvc"
    } else if cfg!(all(target_env = "gnu", target_abi = "llvm")) {
        "gnullvm"
    } else if cfg!(target_env = "gnu") {
        "gnu"
    } else {
        "other"
    }
}

#[pymodule]
fn rsym(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Context>()?;
    m.add_class::<Expr>()?;
    m.add_class::<Poly>()?;
    m.add_class::<CompiledExpr>()?;
    m.add_class::<Matrix>()?;
    m.add_class::<SparseMatrix>()?;
    m.add_function(wrap_pyfunction!(default_context, m)?)?;
    m.add_function(wrap_pyfunction!(py_symbol, m)?)?;
    m.add_function(wrap_pyfunction!(symbols, m)?)?;
    m.add_function(wrap_pyfunction!(py_integer, m)?)?;
    m.add_function(wrap_pyfunction!(py_rational, m)?)?;
    m.add_function(wrap_pyfunction!(py_float, m)?)?;
    m.add_function(wrap_pyfunction!(parse, m)?)?;
    m.add_function(wrap_pyfunction!(from_sympy, m)?)?;
    m.add_function(wrap_pyfunction!(sqrt, m)?)?;
    m.add_function(wrap_pyfunction!(sin, m)?)?;
    m.add_function(wrap_pyfunction!(cos, m)?)?;
    m.add_function(wrap_pyfunction!(tan, m)?)?;
    m.add_function(wrap_pyfunction!(exp, m)?)?;
    m.add_function(wrap_pyfunction!(log, m)?)?;
    m.add_function(wrap_pyfunction!(py_abs, m)?)?;
    m.add_function(wrap_pyfunction!(sinh, m)?)?;
    m.add_function(wrap_pyfunction!(cosh, m)?)?;
    m.add_function(wrap_pyfunction!(tanh, m)?)?;
    m.add_function(wrap_pyfunction!(asin, m)?)?;
    m.add_function(wrap_pyfunction!(acos, m)?)?;
    m.add_function(wrap_pyfunction!(atan, m)?)?;
    m.add_function(wrap_pyfunction!(atan2, m)?)?;
    m.add_function(wrap_pyfunction!(py_min, m)?)?;
    m.add_function(wrap_pyfunction!(py_max, m)?)?;
    m.add_function(wrap_pyfunction!(py_derivative, m)?)?;
    m.add_function(wrap_pyfunction!(diff, m)?)?;
    m.add_function(wrap_pyfunction!(expand, m)?)?;
    m.add_function(wrap_pyfunction!(compile, m)?)?;
    m.add_function(wrap_pyfunction!(gcd, m)?)?;
    m.add_function(wrap_pyfunction!(lcm, m)?)?;
    m.add_function(wrap_pyfunction!(sqf_list, m)?)?;
    m.add_function(wrap_pyfunction!(factor_list, m)?)?;
    m.add_function(wrap_pyfunction!(factor, m)?)?;
    m.add_function(wrap_pyfunction!(cancel, m)?)?;
    m.add_function(wrap_pyfunction!(together, m)?)?;
    m.add_function(wrap_pyfunction!(apart, m)?)?;
    m.add_function(wrap_pyfunction!(groebner, m)?)?;
    m.add_function(wrap_pyfunction!(reduced, m)?)?;
    m.add_function(wrap_pyfunction!(zeros, m)?)?;
    m.add_function(wrap_pyfunction!(ones, m)?)?;
    m.add_function(wrap_pyfunction!(eye, m)?)?;
    m.add_function(wrap_pyfunction!(diag, m)?)?;
    m.add_function(wrap_pyfunction!(hessian, m)?)?;
    m.add_function(wrap_pyfunction!(sign, m)?)?;
    m.add_function(wrap_pyfunction!(cot, m)?)?;
    m.add_function(wrap_pyfunction!(py_order, m)?)?;
    m.add_function(wrap_pyfunction!(py_accum_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(series, m)?)?;
    m.add_function(wrap_pyfunction!(leadterm, m)?)?;
    m.add_function(wrap_pyfunction!(limit, m)?)?;
    m.add_function(wrap_pyfunction!(simplify, m)?)?;
    m.add_function(wrap_pyfunction!(trigsimp, m)?)?;
    m.add_function(wrap_pyfunction!(ratsimp, m)?)?;
    m.add_function(wrap_pyfunction!(powsimp, m)?)?;
    m.add_function(wrap_pyfunction!(powdenest, m)?)?;
    m.add_function(wrap_pyfunction!(logcombine, m)?)?;
    m.add_function(wrap_pyfunction!(radsimp, m)?)?;
    m.add_function(wrap_pyfunction!(collect, m)?)?;
    m.add_function(wrap_pyfunction!(exptrigsimp, m)?)?;
    m.add_function(wrap_pyfunction!(count_ops, m)?)?;
    m.add("O", m.getattr("Order")?)?;
    m.add_function(wrap_pyfunction!(py_poly, m)?)?;
    m.add_function(wrap_pyfunction!(expr_node_size, m)?)?;
    m.add_function(wrap_pyfunction!(expr_meta_size, m)?)?;
    m.add_function(wrap_pyfunction!(build_target, m)?)?;

    let ctx = default_context();
    m.add("I", ctx.const_i()?)?;
    m.add("pi", ctx.const_pi()?)?;
    m.add("E", ctx.const_e()?)?;
    m.add("oo", ctx.const_inf()?)?;
    m.add("zoo", ctx.const_zoo()?)?;
    m.add("nan", ctx.const_nan()?)?;
    Ok(())
}
