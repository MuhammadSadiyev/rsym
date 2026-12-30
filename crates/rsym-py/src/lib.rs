//! PyO3 bindings for `rsym`.
//!
//! Memory & concurrency model (ADR-001 Rev 2):
//! - Each [`Context`] owns a [`PyContext`] behind a `Mutex`.
//! - Python [`Expr`] objects store a `slot: u32` root handle rather than a raw `ExprId`.
//! - Dropping a Python [`Expr`] releases its slot back to `free_slots` in `O(1)`.
//! - `Arena::gc` (Week 4) will run ONLY at top-level safepoints holding the `Mutex`.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::str::FromStr;
use std::sync::{Arc, Mutex};

use dashu_int::IBig;
use pyo3::exceptions::{PyMemoryError, PyZeroDivisionError};
use pyo3::prelude::*;
use pyo3::types::PyAny;
use rsym_core::{
    Arena, ArenaError, AssumptionBits, ExprId, ExprMeta, ExprNode, MathConst, TriBool,
};

fn map_arena_err(err: ArenaError) -> PyErr {
    match err {
        ArenaError::NodeBudgetExceeded { limit } => {
            PyMemoryError::new_err(format!("rsym arena node budget exceeded (limit: {limit})"))
        }
        ArenaError::DivisionByZero => PyZeroDivisionError::new_err("rational denominator cannot be zero"),
    }
}

struct PyContext {
    arena: Arena,
    roots: Vec<Option<ExprId>>,
    free_slots: Vec<u32>,
    live_roots: usize,
}

impl PyContext {
    fn new(max_nodes: Option<usize>) -> Self {
        Self {
            arena: Arena::with_max_nodes(max_nodes),
            roots: Vec::new(),
            free_slots: Vec::new(),
            live_roots: 0,
        }
    }

    fn alloc_root(&mut self, id: ExprId) -> u32 {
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

    fn free_root(&mut self, slot: u32) {
        if self.roots[slot as usize].take().is_some() {
            self.live_roots -= 1;
            self.free_slots.push(slot);
        }
    }

    #[inline]
    fn get_root(&self, slot: u32) -> ExprId {
        self.roots[slot as usize].expect("live Expr root slot must contain an ExprId")
    }
}

/// Arena-backed symbolic context holding hash-consed expressions and root handles.
#[pyclass]
pub struct Context {
    inner: Arc<Mutex<PyContext>>,
}

impl Context {
    fn wrap(&self, id: ExprId) -> Expr {
        let mut guard = self.inner.lock().expect("Context mutex poisoned");
        let slot = guard.alloc_root(id);
        drop(guard);
        Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        }
    }

    fn intern_const_expr(&self, c: MathConst) -> PyResult<Expr> {
        let id = self
            .inner
            .lock()
            .expect("Context mutex poisoned")
            .arena
            .intern_const(c)
            .map_err(map_arena_err)?;
        Ok(self.wrap(id))
    }
}

#[pymethods]
impl Context {
    #[new]
    #[pyo3(signature = (max_nodes = None))]
    fn new(max_nodes: Option<usize>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(PyContext::new(max_nodes))),
        }
    }

    /// Intern an arbitrary-precision Python `int`.
    fn int(&self, value: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let id = if let Ok(small) = value.extract::<i64>() {
            self.inner
                .lock()
                .expect("Context mutex poisoned")
                .arena
                .intern_int(small)
                .map_err(map_arena_err)?
        } else {
            let s: String = value.str()?.to_str()?.to_owned();
            let big = IBig::from_str(&s)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("invalid int: {e}")))?;
            self.inner
                .lock()
                .expect("Context mutex poisoned")
                .arena
                .intern_big_int(big)
                .map_err(map_arena_err)?
        };
        Ok(self.wrap(id))
    }

    /// Intern an exact rational number `num / den`.
    fn rat(&self, num: i64, den: i64) -> PyResult<Expr> {
        let id = self
            .inner
            .lock()
            .expect("Context mutex poisoned")
            .arena
            .intern_rat(num, den)
            .map_err(map_arena_err)?;
        Ok(self.wrap(id))
    }

    /// Intern an IEEE-754 `f64` with canonical `-0.0`, `NaN`, and `±inf` handling.
    fn float64(&self, value: f64) -> PyResult<Expr> {
        let id = self
            .inner
            .lock()
            .expect("Context mutex poisoned")
            .arena
            .intern_float64(value)
            .map_err(map_arena_err)?;
        Ok(self.wrap(id))
    }

    /// Intern a symbol with optional commutativity flag (defaults to `True`).
    #[pyo3(signature = (name, commutative = None))]
    fn symbol(&self, name: &str, commutative: Option<bool>) -> PyResult<Expr> {
        let mut assumptions = AssumptionBits::default_symbol();
        if let Some(comm) = commutative {
            assumptions = assumptions.with_commutative(TriBool::from_bool(comm));
        }
        let id = self
            .inner
            .lock()
            .expect("Context mutex poisoned")
            .arena
            .intern_symbol(name, assumptions)
            .map_err(map_arena_err)?;
        Ok(self.wrap(id))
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
        self.inner.lock().expect("Context mutex poisoned").arena.len()
    }

    fn live_roots(&self) -> usize {
        self.inner.lock().expect("Context mutex poisoned").live_roots
    }

    fn max_nodes(&self) -> Option<usize> {
        self.inner
            .lock()
            .expect("Context mutex poisoned")
            .arena
            .max_nodes()
    }
}

/// Root-handle wrapper around a hash-consed [`ExprId`] in a [`Context`].
#[pyclass]
pub struct Expr {
    ctx: Arc<Mutex<PyContext>>,
    slot: u32,
}

impl Drop for Expr {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.ctx.lock() {
            guard.free_root(self.slot);
        }
    }
}

#[pymethods]
impl Expr {
    fn expr_id(&self) -> u32 {
        let guard = self.ctx.lock().expect("Context mutex poisoned");
        guard.get_root(self.slot).raw()
    }

    fn is_commutative(&self) -> bool {
        let guard = self.ctx.lock().expect("Context mutex poisoned");
        let id = guard.get_root(self.slot);
        guard.arena.is_commutative(id)
    }

    fn __str__(&self) -> String {
        let guard = self.ctx.lock().expect("Context mutex poisoned");
        let id = guard.get_root(self.slot);
        guard.arena.display_expr(id)
    }

    fn __repr__(&self) -> String {
        let guard = self.ctx.lock().expect("Context mutex poisoned");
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
        let guard = self.ctx.lock().expect("Context mutex poisoned");
        Ok(guard.get_root(self.slot) == guard.get_root(other_ref.slot))
    }

    fn __hash__(&self) -> isize {
        let guard = self.ctx.lock().expect("Context mutex poisoned");
        let id = guard.get_root(self.slot);
        let mut h = DefaultHasher::new();
        (Arc::as_ptr(&self.ctx) as usize).hash(&mut h);
        id.raw().hash(&mut h);
        h.finish() as isize
    }

    /// Convert this expression to an exact SymPy object for oracle testing.
    fn to_sympy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let sympy = py.import("sympy")?;
        let guard = self.ctx.lock().expect("Context mutex poisoned");
        let id = guard.get_root(self.slot);
        let node = *guard.arena.node(id);

        let obj: Py<PyAny> = match node {
            ExprNode::Int(v) => sympy.getattr("Integer")?.call1((v,))?.unbind(),
            ExprNode::Rat { num, den } => sympy
                .getattr("Rational")?
                .call1((num, den.get()))?
                .unbind(),
            ExprNode::BigInt(bid) => {
                let s = guard.arena.big_int(bid).to_string();
                sympy.getattr("Integer")?.call1((s,))?.unbind()
            }
            ExprNode::BigRat(rid) => {
                let r = guard.arena.big_rat(rid);
                let n = r.numerator().to_string();
                let d = r.denominator().to_string();
                sympy.getattr("Rational")?.call1((n, d))?.unbind()
            }
            ExprNode::Float64(bits) => {
                let v = f64::from_bits(bits);
                sympy.getattr("Float")?.call1((v,))?.unbind()
            }
            ExprNode::Const(c) => match c {
                MathConst::Pi => sympy.getattr("pi")?.unbind(),
                MathConst::E => sympy.getattr("E")?.unbind(),
                MathConst::I => sympy.getattr("I")?.unbind(),
                MathConst::Inf => sympy.getattr("oo")?.unbind(),
                MathConst::NegInf => sympy.getattr("oo")?.neg()?.unbind(),
                MathConst::Zoo => sympy.getattr("zoo")?.unbind(),
                MathConst::NaN => sympy.getattr("nan")?.unbind(),
            },
            ExprNode::Symbol(sid) => {
                let data = guard.arena.symbol_data(sid);
                let kwargs = pyo3::types::PyDict::new(py);
                kwargs.set_item("commutative", data.assumptions.is_commutative())?;
                sympy
                    .getattr("Symbol")?
                    .call((data.name.as_ref(),), Some(&kwargs))?
                    .unbind()
            }
            ExprNode::Add { .. }
            | ExprNode::Mul { .. }
            | ExprNode::Pow { .. }
            | ExprNode::UnaryFn { .. }
            | ExprNode::NaryFn { .. } => {
                return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                    "compound to_sympy conversion lands in Week 1 Days 3-7",
                ));
            }
        };
        Ok(obj)
    }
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
    m.add_function(wrap_pyfunction!(expr_node_size, m)?)?;
    m.add_function(wrap_pyfunction!(expr_meta_size, m)?)?;
    m.add_function(wrap_pyfunction!(build_target, m)?)?;
    Ok(())
}
