use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use pyo3::exceptions::{PyAssertionError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyTuple};
use rsym_core::{Arena, ArenaError, ExprId, ExprNode, FuncId, NaryOp, num};
use rustc_hash::FxHashMap;

use crate::Context;
use crate::ctx_state::*;
use crate::functions::default_context;
use crate::interop::*;
/// Root-handle wrapper around a hash-consed [`ExprId`] in a [`Context`].
#[pyclass]
pub struct Expr {
    pub(crate) ctx: Arc<SharedContext>,
    pub(crate) slot: u32,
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

    #[pyo3(signature = (mapping, value = None, *, simultaneous = false))]
    fn subs(
        &self,
        mapping: &Bound<'_, PyAny>,
        value: Option<&Bound<'_, PyAny>>,
        simultaneous: bool,
    ) -> PyResult<Expr> {
        let pairs = if let Some(val) = value {
            vec![(
                extract_py_operand(&self.ctx, mapping)?,
                extract_py_operand(&self.ctx, val)?,
            )]
        } else {
            extract_pairs(&self.ctx, mapping)?
        };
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
    pub(crate) fn diff(&self, var: &Bound<'_, PyAny>, n: usize) -> PyResult<Expr> {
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
    pub(crate) fn expand(&self) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let res = rsym_polys::expand(&mut guard.arena, root).map_err(map_arena_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    /// Compiles this expression DAG into an L1-tiled chunked bytecode VM over `vars`.
    pub(crate) fn compile(&self, vars: &Bound<'_, PyAny>) -> PyResult<CompiledExpr> {
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .compile(self, vars)
    }

    pub(crate) fn sqf_list(&self) -> PyResult<(Expr, Vec<(Expr, u32)>)> {
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .sqf_list(self)
    }

    pub(crate) fn factor_list(&self) -> PyResult<(Expr, Vec<(Expr, u32)>)> {
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .factor_list(self)
    }

    pub(crate) fn factor(&self) -> PyResult<Expr> {
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .factor(self)
    }

    pub(crate) fn cancel(&self) -> PyResult<Expr> {
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .cancel(self)
    }

    pub(crate) fn together(&self) -> PyResult<Expr> {
        Context {
            inner: Arc::clone(&self.ctx),
        }
        .together(self)
    }

    #[pyo3(signature = (var = None))]
    pub(crate) fn apart(&self, var: Option<&Expr>) -> PyResult<Expr> {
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

    #[pyo3(signature = (*limits, max_steps = None))]
    fn integrate(
        &self,
        py: Python<'_>,
        limits: &Bound<'_, PyTuple>,
        max_steps: Option<usize>,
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
        .integrate(self_obj.bind(py), limits, max_steps)
    }

    pub(crate) fn doit(&self) -> PyResult<Expr> {
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let res = rsym_ode::doit(&mut guard.arena, root).map_err(map_ode_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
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
        let slot = guard.alloc_root_and_gc(res, &self.ctx.pending_frees);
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
        let slot = guard.alloc_root_and_gc(res, &self.ctx.pending_frees);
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
        let slot = guard.alloc_root_and_gc(res, &self.ctx.pending_frees);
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
        let slot = guard.alloc_root_and_gc(res, &self.ctx.pending_frees);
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
        let slot = guard.alloc_root_and_gc(res, &self.ctx.pending_frees);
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
        let slot = guard.alloc_root_and_gc(res, &self.ctx.pending_frees);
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
        let slot = guard.alloc_root_and_gc(res, &self.ctx.pending_frees);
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
        let slot = guard.alloc_root_and_gc(res, &self.ctx.pending_frees);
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
        let slot = guard.alloc_root_and_gc(res, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    pub(crate) fn count_ops(&self) -> usize {
        let guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        rsym_simplify::count_ops(&guard.arena, root)
    }

    /// Evaluates a constant expression or `CRootOf` numerically (`Decimal` for real, `complex` otherwise).
    #[pyo3(signature = (prec = 15))]
    fn evalf(&self, py: Python<'_>, prec: usize) -> PyResult<Py<PyAny>> {
        enum EvalOut {
            DecimalStr(String),
            Complex(f64, f64),
        }
        let out = {
            let guard = self.ctx.lock_state();
            let root = guard.get_root(self.slot);
            if let ExprNode::NaryFn {
                op: NaryOp::RootOf,
                args,
            } = *guard.arena.node(root)
            {
                let sl = guard.arena.expr_args(args);
                let idx = num::as_i64(&guard.arena, sl[2]).ok_or_else(|| {
                    PyValueError::new_err("invalid CRootOf index")
                })? as usize;
                let (p_qq, _) =
                    rsym_polys::dup::bridge::expr_to_dup_qq(&guard.arena, sl[0], Some(sl[1]))
                        .map_err(map_poly_err)?;
                let dec = rsym_solvers::eval_rootof_decimal(&p_qq.num, idx, prec)
                    .map_err(map_solver_err)?;
                EvalOut::DecimalStr(dec)
            } else {
                let z = rsym_solvers::eval_complex_f64(&guard.arena, root, &FxHashMap::default())
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "cannot numerically evaluate '{}' (contains unbound symbols or non-finite value)",
                            guard.arena.display_expr(root)
                        ))
                    })?;
                if z.1.abs() <= 1e-12 * z.0.abs().max(1.0) {
                    let s = format!("{:.*}", prec.clamp(1, 50), z.0);
                    EvalOut::DecimalStr(s)
                } else {
                    EvalOut::Complex(z.0, z.1)
                }
            }
        };
        match out {
            EvalOut::DecimalStr(s) => {
                let dec_cls = py.import("decimal")?.getattr("Decimal")?;
                Ok(dec_cls.call1((s,))?.unbind())
            }
            EvalOut::Complex(re, im) => Ok(pyo3::types::PyComplex::from_doubles(py, re, im)
                .into_any()
                .unbind()),
        }
    }

    /// Returns the certified exact rational isolating interval `(lo, hi)` for a `CRootOf`.
    fn root_interval(&self) -> PyResult<(Expr, Expr)> {
        let mut guard = self.ctx.lock_state();
        let root = guard.get_root(self.slot);
        let ExprNode::NaryFn {
            op: NaryOp::RootOf,
            args,
        } = *guard.arena.node(root)
        else {
            return Err(PyValueError::new_err(
                "root_interval() is only defined for CRootOf expressions",
            ));
        };
        let sl = guard.arena.expr_args(args);
        let idx = num::as_i64(&guard.arena, sl[2])
            .ok_or_else(|| PyValueError::new_err("invalid CRootOf index"))? as usize;
        let (p_qq, _) =
            rsym_polys::dup::bridge::expr_to_dup_qq(&guard.arena, sl[0], Some(sl[1]))
                .map_err(map_poly_err)?;
        let (lo_id, hi_id) =
            rsym_solvers::rootof_interval_expr(&mut guard.arena, &p_qq.num, idx)
                .map_err(map_solver_err)?;
        let (lo_s, hi_s) = guard.root_batch_and_gc(&self.ctx.pending_frees, |b| {
            (b.push(lo_id), b.push(hi_id))
        });
        drop(guard);
        Ok((
            Expr {
                ctx: Arc::clone(&self.ctx),
                slot: lo_s,
            },
            Expr {
                ctx: Arc::clone(&self.ctx),
                slot: hi_s,
            },
        ))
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
    pub(crate) fn to_sympy(&self, py: Python<'_>, evaluate: bool) -> PyResult<Py<PyAny>> {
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


#[pyclass(name = "Function")]
#[derive(Clone)]
pub struct PyFunction {
    pub(crate) ctx: Arc<SharedContext>,
    pub(crate) fid: FuncId,
    pub(crate) name: String,
}

#[pymethods]
impl PyFunction {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        default_context().function(name)
    }

    #[pyo3(signature = (*args))]
    fn __call__(&self, args: &Bound<'_, PyTuple>) -> PyResult<Expr> {
        let mut ops = Vec::with_capacity(args.len());
        for item in args.iter() {
            ops.push(extract_py_operand(&self.ctx, &item)?);
        }
        let mut guard = self.ctx.lock_state();
        let mut ids = Vec::with_capacity(ops.len());
        for o in ops {
            ids.push(intern_operand(&mut guard, o).map_err(map_arena_err)?);
        }
        let res = guard
            .arena
            .apply_user_fn(self.fid, &ids)
            .map_err(map_arena_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.ctx.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.ctx),
            slot,
        })
    }

    fn __str__(&self) -> &str {
        &self.name
    }

    fn __repr__(&self) -> String {
        format!("Function('{}')", self.name)
    }
}


/// Compiled L1-tiled chunked bytecode VM supporting zero-copy NumPy `f64` batch evaluation.
#[pyclass]
pub struct CompiledExpr {
    pub(crate) inner: rsym_core::CompiledExpr,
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

        // Keep Python array owners alive across `py.detach` (uses `__array_interface__`
        // so the binding stays compatible with Python `abi3-py39`, since `Py_buffer`
        // only joined the CPython Limited API in 3.11).
        struct InputHold {
            _owner: Py<PyAny>,
            ptr: usize,
            len: usize,
        }

        enum ArrayIface {
            ZeroCopy(usize, usize, bool),
            Masked,
            Fallback,
        }

        fn try_array_interface_f64(obj: &Bound<'_, PyAny>) -> PyResult<ArrayIface> {
            let Ok(iface_any) = obj.getattr("__array_interface__") else {
                return Ok(ArrayIface::Fallback);
            };
            let Ok(iface) = iface_any.cast::<PyDict>() else {
                return Ok(ArrayIface::Fallback);
            };
            // Reject masked arrays unconditionally before inspecting data pointers.
            if let Some(mask_obj) = iface.get_item("mask")?
                && !mask_obj.is_none()
            {
                return Ok(ArrayIface::Masked);
            }
            let Some(shape_obj) = iface.get_item("shape")? else {
                return Ok(ArrayIface::Fallback);
            };
            let Ok(shape) = shape_obj.extract::<Vec<usize>>() else {
                return Ok(ArrayIface::Fallback);
            };
            if shape.len() != 1 {
                return Err(PyValueError::new_err(
                    "eval_batch input arrays must be 1-dimensional",
                ));
            }
            let len = shape[0];
            if len > (isize::MAX as usize) / std::mem::size_of::<f64>() {
                return Ok(ArrayIface::Fallback);
            }

            let Some(typestr_obj) = iface.get_item("typestr")? else {
                return Ok(ArrayIface::Fallback);
            };
            let Ok(typestr) = typestr_obj.extract::<String>() else {
                return Ok(ArrayIface::Fallback);
            };
            let is_native_f64 = if cfg!(target_endian = "little") {
                matches!(typestr.as_str(), "<f8" | "=f8")
            } else {
                matches!(typestr.as_str(), ">f8" | "=f8")
            };
            if !is_native_f64 {
                return Ok(ArrayIface::Fallback);
            }

            if let Some(strides_obj) = iface.get_item("strides")?
                && !strides_obj.is_none()
            {
                let Ok(strides) = strides_obj.extract::<Vec<isize>>() else {
                    return Ok(ArrayIface::Fallback);
                };
                if strides != [std::mem::size_of::<f64>() as isize] {
                    return Ok(ArrayIface::Fallback);
                }
            }

            let Some(data_obj) = iface.get_item("data")? else {
                return Ok(ArrayIface::Fallback);
            };
            let Ok((ptr, readonly)) = data_obj.extract::<(usize, bool)>() else {
                return Ok(ArrayIface::Fallback);
            };
            if len == 0 {
                return Ok(ArrayIface::ZeroCopy(
                    std::ptr::NonNull::<f64>::dangling().as_ptr() as usize,
                    0,
                    readonly,
                ));
            }
            if ptr == 0 || !ptr.is_multiple_of(std::mem::align_of::<f64>()) {
                return Ok(ArrayIface::Fallback);
            }
            Ok(ArrayIface::ZeroCopy(ptr, len, readonly))
        }

        let mut holds: Vec<InputHold> = Vec::with_capacity(items.len());
        let mut np_mod: Option<Bound<'_, PyModule>> = None;
        let mut expected_len: Option<usize> = None;

        for item in items {
            let hold = match try_array_interface_f64(&item)? {
                ArrayIface::ZeroCopy(ptr, len, _) => InputHold {
                    _owner: item.unbind(),
                    ptr,
                    len,
                },
                iface => {
                    // For masked objects exposing `__array__`, materialize via `__array__` first
                    // so NumPy itself does not dereference a masked `__array_interface__["data"]`.
                    let src = if matches!(iface, ArrayIface::Masked) && item.hasattr("__array__")? {
                        item.call_method0("__array__")?
                    } else {
                        item
                    };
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
                    let cont = np.call_method("ascontiguousarray", (&src,), Some(&kwargs))?;
                    let (cont, ptr, len) = match try_array_interface_f64(&cont)? {
                        ArrayIface::ZeroCopy(ptr, len, _) => (cont, ptr, len),
                        _ => {
                            // `np.ascontiguousarray` keeps unaligned or masked C-contiguous arrays
                            // in place; force a fresh aligned, unmasked, native-endian copy.
                            let copy_kwargs = PyDict::new(py);
                            copy_kwargs.set_item("dtype", np.getattr("float64")?)?;
                            copy_kwargs.set_item("copy", true)?;
                            copy_kwargs.set_item("order", "C")?;
                            let copied = np.call_method("array", (&src,), Some(&copy_kwargs))?;
                            match try_array_interface_f64(&copied)? {
                                ArrayIface::ZeroCopy(ptr, len, _) => (copied, ptr, len),
                                _ => {
                                    return Err(PyValueError::new_err(
                                        "failed to convert eval_batch input to contiguous 1D float64 array",
                                    ));
                                }
                            }
                        }
                    };
                    InputHold {
                        _owner: cont.unbind(),
                        ptr,
                        len,
                    }
                }
            };

            let cur_len = hold.len;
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

        let ArrayIface::ZeroCopy(out_ptr, out_len, readonly) = try_array_interface_f64(&out_arr)?
        else {
            return Err(PyValueError::new_err(
                "output NumPy buffer is not contiguous f64",
            ));
        };
        if readonly || out_len != n {
            return Err(PyValueError::new_err(
                "output NumPy buffer is read-only or has unexpected length",
            ));
        }

        let input_ptrs: Vec<(usize, usize)> = holds.iter().map(|h| (h.ptr, h.len)).collect();

        let vm = &self.inner;
        let eval_res = py.detach(move || {
            // Safety: all input owner objects and `out_arr` remain alive on the caller's stack
            // frame for the entire duration of `py.detach`; `out_arr` is freshly allocated and
            // disjoint from all input arrays.
            let inputs: Vec<&[f64]> = input_ptrs
                .iter()
                .map(|&(p, l)| {
                    if l == 0 {
                        &[]
                    } else {
                        unsafe { std::slice::from_raw_parts(p as *const f64, l) }
                    }
                })
                .collect();
            debug_assert!(
                n > 0 && out_ptr != 0 && out_ptr.is_multiple_of(std::mem::align_of::<f64>())
            );
            let out_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f64, n) };
            vm.eval_batch(&inputs, out_slice, parallel)
        });

        drop(holds);
        eval_res.map_err(map_arena_err)?;
        Ok(out_arr.unbind())
    }
}

