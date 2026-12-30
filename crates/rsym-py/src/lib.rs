//! PyO3 bindings for `rsym`.
//!
//! Deadlock-free memory & concurrency model (ADR-001 Rev 2 + Week 1 hardening):
//! - Each [`Context`] owns a [`SharedContext`] with TWO strictly ordered locks:
//!   1. `state: Mutex<PyContext>` (Arena + live root table)
//!   2. `pending_frees: Mutex<Vec<u32>>` (deferred slot recycle queue)
//! - `Expr::drop` ONLY locks `pending_frees` — it NEVER locks `state`.
//! - Lock order is strictly `state -> pending_frees` (never reversed => no self-deadlock).
//! - ZERO Python C-API calls execute while holding `state`:
//!   - `to_sympy` snapshots the DAG into an owned `Vec<SnapNode>`, drops `state`, then builds SymPy objects.
//!   - `from_sympy` walks the SymPy tree into an owned `Vec<PyAstNode>`, then locks `state` once to lower.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::str::FromStr;
use std::sync::{Arc, Mutex, OnceLock};

use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;
use pyo3::exceptions::{
    PyAssertionError, PyMemoryError, PyTypeError, PyValueError, PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyDict, PyFloat, PyInt, PyTuple};
use rsym_core::{
    Arena, ArenaError, AssumptionBits, ExprId, ExprMeta, ExprNode, MathConst, TriBool, num, parser,
};
use rustc_hash::FxHashMap;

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
    fn new(max_nodes: Option<usize>, max_pool_entries: Option<usize>) -> Self {
        Self {
            state: Mutex::new(PyContext::new(max_nodes, max_pool_entries)),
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
}

impl PyContext {
    fn new(max_nodes: Option<usize>, max_pool_entries: Option<usize>) -> Self {
        Self {
            arena: Arena::with_limits(max_nodes, max_pool_entries),
            roots: Vec::new(),
            free_slots: Vec::new(),
            live_roots: 0,
        }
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
    Arc::clone(DEFAULT_CTX.get_or_init(|| Arc::new(SharedContext::new(None, None))))
}

/// Owned operand extracted from Python BEFORE acquiring `SharedContext::state`.
enum PyOperand {
    Slot(u32),
    SmallInt(i64),
    BigInt(IBig),
    Float64(f64),
}

fn extract_py_operand(
    ctx_arc: &Arc<SharedContext>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<PyOperand> {
    if let Ok(other_expr) = obj.cast::<Expr>() {
        let oref = other_expr.borrow();
        ensure_same_ctx(ctx_arc, &oref.ctx)?;
        return Ok(PyOperand::Slot(oref.slot));
    }
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "bool is not a valid rsym numeric operand",
        ));
    }
    if obj.is_instance_of::<PyInt>() {
        if let Ok(small) = obj.extract::<i64>() {
            return Ok(PyOperand::SmallInt(small));
        }
        let s: String = obj.str()?.to_str()?.to_owned();
        let big =
            IBig::from_str(&s).map_err(|e| PyValueError::new_err(format!("invalid int: {e}")))?;
        return Ok(PyOperand::BigInt(big));
    }
    if obj.is_instance_of::<PyFloat>() {
        return Ok(PyOperand::Float64(obj.extract::<f64>()?));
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

/// Owned snapshot node extracted under `state` lock so SymPy construction runs lock-free.
enum SnapNode {
    Int(i64),
    Rat(i64, u64),
    BigInt(String),
    BigRat(String, String),
    Float64(f64),
    Const(MathConst),
    Symbol { name: String, commutative: bool },
    Pow(u32, u32),
    Mul(Vec<u32>),
    Add(Vec<u32>),
}

fn snapshot_dag(
    arena: &Arena,
    root: ExprId,
    memo: &mut FxHashMap<ExprId, u32>,
    out: &mut Vec<SnapNode>,
) -> PyResult<u32> {
    if let Some(&idx) = memo.get(&root) {
        return Ok(idx);
    }

    let snap = match *arena.node(root) {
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
                commutative: data.assumptions.is_commutative(),
            }
        }
        ExprNode::Pow { base, exp } => {
            let b = snapshot_dag(arena, base, memo, out)?;
            let e = snapshot_dag(arena, exp, memo, out)?;
            SnapNode::Pow(b, e)
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } => {
            let mut args = Vec::with_capacity(1 + comm.len as usize + noncomm.len as usize);
            if !num::is_exact_one(arena, coeff) {
                args.push(snapshot_dag(arena, coeff, memo, out)?);
            }
            for p in arena.pow_terms(comm) {
                if num::is_exact_one(arena, p.exp) {
                    args.push(snapshot_dag(arena, p.base, memo, out)?);
                } else {
                    let b = snapshot_dag(arena, p.base, memo, out)?;
                    let e = snapshot_dag(arena, p.exp, memo, out)?;
                    let pow_idx = out.len() as u32;
                    out.push(SnapNode::Pow(b, e));
                    args.push(pow_idx);
                }
            }
            for &nc in arena.expr_args(noncomm) {
                args.push(snapshot_dag(arena, nc, memo, out)?);
            }
            SnapNode::Mul(args)
        }
        ExprNode::Add { coeff, terms } => {
            let mut args = Vec::with_capacity(1 + terms.len as usize);
            if !num::is_exact_zero(arena, coeff) {
                args.push(snapshot_dag(arena, coeff, memo, out)?);
            }
            for t in arena.add_terms(terms) {
                if num::is_exact_one(arena, t.coeff) {
                    args.push(snapshot_dag(arena, t.term, memo, out)?);
                } else if let ExprNode::Mul {
                    coeff: mc,
                    comm,
                    noncomm,
                } = *arena.node(t.term)
                    && num::is_exact_one(arena, mc)
                {
                    let mut margs = Vec::with_capacity(1 + comm.len as usize + noncomm.len as usize);
                    margs.push(snapshot_dag(arena, t.coeff, memo, out)?);
                    for p in arena.pow_terms(comm) {
                        if num::is_exact_one(arena, p.exp) {
                            margs.push(snapshot_dag(arena, p.base, memo, out)?);
                        } else {
                            let b = snapshot_dag(arena, p.base, memo, out)?;
                            let e = snapshot_dag(arena, p.exp, memo, out)?;
                            let pow_idx = out.len() as u32;
                            out.push(SnapNode::Pow(b, e));
                            margs.push(pow_idx);
                        }
                    }
                    for &nc in arena.expr_args(noncomm) {
                        margs.push(snapshot_dag(arena, nc, memo, out)?);
                    }
                    let mul_idx = out.len() as u32;
                    out.push(SnapNode::Mul(margs));
                    args.push(mul_idx);
                } else {
                    let c = snapshot_dag(arena, t.coeff, memo, out)?;
                    let u = snapshot_dag(arena, t.term, memo, out)?;
                    let mul_idx = out.len() as u32;
                    out.push(SnapNode::Mul(vec![c, u]));
                    args.push(mul_idx);
                }
            }
            SnapNode::Add(args)
        }
        ExprNode::UnaryFn { .. } | ExprNode::NaryFn { .. } => {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "function node to_sympy conversion lands in Week 2",
            ));
        }
    };

    let idx = out.len() as u32;
    out.push(snap);
    memo.insert(root, idx);
    Ok(idx)
}

struct SymPySingletons<'py> {
    add_cls: Bound<'py, PyAny>,
    mul_cls: Bound<'py, PyAny>,
    pow_cls: Bound<'py, PyAny>,
    integer_cls: Bound<'py, PyAny>,
    rational_cls: Bound<'py, PyAny>,
    float_cls: Bound<'py, PyAny>,
    symbol_cls: Bound<'py, PyAny>,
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
            s_i: s.getattr("ImaginaryUnit")?,
            s_pi: s.getattr("Pi")?,
            s_e: s.getattr("Exp1")?,
            s_oo: s.getattr("Infinity")?,
            s_neg_oo: s.getattr("NegativeInfinity")?,
            s_zoo: s.getattr("ComplexInfinity")?,
            s_nan: s.getattr("NaN")?,
        })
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
            SnapNode::Symbol { name, commutative } => {
                let kwargs = PyDict::new(py);
                kwargs.set_item("commutative", *commutative)?;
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
        };
        built[idx] = Some(obj);
    }
    Ok(built[root as usize].take().unwrap())
}

/// Owned IR parsed from SymPy objects BEFORE acquiring `state` lock.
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
        let comm: bool = obj.getattr("is_commutative")?.extract()?;
        let assumptions = AssumptionBits::default_symbol().with_commutative(TriBool::from_bool(comm));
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
    } else {
        return Err(PyTypeError::new_err(format!(
            "unsupported SymPy expression type: {}",
            obj.get_type().name()?
        )));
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
}

#[pymethods]
impl Context {
    #[new]
    #[pyo3(signature = (max_nodes = None, max_pool_entries = None))]
    fn new(max_nodes: Option<usize>, max_pool_entries: Option<usize>) -> Self {
        let pool = max_pool_entries.or_else(|| max_nodes.map(|n| n.saturating_mul(8)));
        Self {
            inner: Arc::new(SharedContext::new(max_nodes, pool)),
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

    #[pyo3(signature = (name, commutative = None))]
    fn symbol(&self, name: &str, commutative: Option<bool>) -> PyResult<Expr> {
        let mut assumptions = AssumptionBits::default_symbol();
        if let Some(comm) = commutative {
            assumptions = assumptions.with_commutative(TriBool::from_bool(comm));
        }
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

    #[pyo3(signature = (src, symbols = None))]
    fn parse(&self, src: &str, symbols: Option<&Bound<'_, PyDict>>) -> PyResult<Expr> {
        // Extract Python dict entries BEFORE acquiring `state` lock.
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

    /// Convert a SymPy expression into this context WITHOUT holding `state` during Python traversal.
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
}

/// Root-handle wrapper around a hash-consed [`ExprId`] in a [`Context`].
#[pyclass]
pub struct Expr {
    ctx: Arc<SharedContext>,
    slot: u32,
}

impl Drop for Expr {
    fn drop(&mut self) {
        // NEVER locks `state` — eliminates Python GC re-entrant self-deadlock.
        self.ctx.enqueue_free(self.slot);
    }
}

impl Expr {
    fn binary_op<F>(&self, other: &Bound<'_, PyAny>, reverse: bool, op: F) -> PyResult<Expr>
    where
        F: FnOnce(&mut Arena, ExprId, ExprId) -> Result<ExprId, ArenaError>,
    {
        let rhs_op = extract_py_operand(&self.ctx, other)?;
        let mut guard = self.ctx.lock_state();
        let a = guard.get_root(self.slot);
        let b = intern_operand(&mut guard, rhs_op).map_err(map_arena_err)?;
        let (lhs, rhs) = if reverse { (b, a) } else { (a, b) };
        let res = op(&mut guard.arena, lhs, rhs).map_err(map_arena_err)?;
        let slot = guard.alloc_root(res, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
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

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.binary_op(other, false, Arena::add)
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.binary_op(other, true, Arena::add)
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.binary_op(other, false, Arena::sub)
    }

    fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.binary_op(other, true, Arena::sub)
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.binary_op(other, false, Arena::mul)
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.binary_op(other, true, Arena::mul)
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.binary_op(other, false, Arena::div)
    }

    fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.binary_op(other, true, Arena::div)
    }

    fn __pow__(&self, other: &Bound<'_, PyAny>, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<Expr> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err(
                "3-argument pow() with modulo is not supported for rsym.Expr",
            ));
        }
        self.binary_op(other, false, Arena::pow)
    }

    fn __rpow__(&self, other: &Bound<'_, PyAny>, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<Expr> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err(
                "3-argument pow() with modulo is not supported for rsym.Expr",
            ));
        }
        self.binary_op(other, true, Arena::pow)
    }

    /// Snapshot the DAG under `state`, release the lock, then construct SymPy objects.
    #[pyo3(signature = (evaluate = true))]
    fn to_sympy(&self, py: Python<'_>, evaluate: bool) -> PyResult<Py<PyAny>> {
        let (nodes, root) = {
            let guard = self.ctx.lock_state();
            let id = guard.get_root(self.slot);
            let mut memo = FxHashMap::default();
            let mut out = Vec::new();
            let root = snapshot_dag(&guard.arena, id, &mut memo, &mut out)?;
            (out, root)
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

#[pyfunction]
#[pyo3(name = "Symbol", signature = (name, commutative = None))]
fn py_symbol(name: &str, commutative: Option<bool>) -> PyResult<Expr> {
    default_context().symbol(name, commutative)
}

#[pyfunction]
#[pyo3(signature = (names, commutative = None))]
fn symbols(py: Python<'_>, names: &str, commutative: Option<bool>) -> PyResult<Py<PyAny>> {
    let ctx = default_context();
    let parts: Vec<&str> = names
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .collect();
    if parts.len() == 1 {
        return Ok(Py::new(py, ctx.symbol(parts[0], commutative)?)?.into_any());
    }
    let mut out = Vec::with_capacity(parts.len());
    for name in parts {
        out.push(ctx.symbol(name, commutative)?);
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
    m.add_function(wrap_pyfunction!(default_context, m)?)?;
    m.add_function(wrap_pyfunction!(py_symbol, m)?)?;
    m.add_function(wrap_pyfunction!(symbols, m)?)?;
    m.add_function(wrap_pyfunction!(py_integer, m)?)?;
    m.add_function(wrap_pyfunction!(py_rational, m)?)?;
    m.add_function(wrap_pyfunction!(py_float, m)?)?;
    m.add_function(wrap_pyfunction!(parse, m)?)?;
    m.add_function(wrap_pyfunction!(from_sympy, m)?)?;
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
