//! PyO3 bindings for `rsym`, split into clean acyclic modules.
//! Deadlock-free memory & concurrency model: `ctx_state::inner` keeps
//! `maybe_safepoint_gc` strictly private so GC cannot run before rooting.

mod ctx_state;
mod expr;
mod functions;
mod interop;
mod matrix;
mod poly;
mod sets;

use std::sync::Arc;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyDict, PyFloat, PyInt, PyTuple};
use rsym_core::{AssumptionBits, ExprId, ExprNode, MathConst, TriBool, UnaryOp, parser};
use rustc_hash::FxHashMap;
use ctx_state::*;
use expr::{CompiledExpr, Expr, PyFunction};
use functions::*;
use interop::*;
use matrix::{Matrix, SparseMatrix, alloc_matrix_from_dense, alloc_matrix_from_dense_and_gc, build_matrix_from_args};
use poly::{Poly, PolyInner};
use sets::{Eq, PySetRepr, Set, alloc_set_and_gc};

/// Arena-backed symbolic context holding hash-consed expressions and root handles.
#[pyclass]
#[derive(Clone)]
pub struct Context {
    pub(crate) inner: Arc<SharedContext>,
}

impl Context {
    pub(crate) fn intern_const_expr(&self, c: MathConst) -> PyResult<Expr> {
        let mut guard = self.inner.lock_state();
        let id = guard.arena.intern_const(c).map_err(map_arena_err)?;
        let slot = guard.alloc_root(id, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    pub(crate) fn apply_unary(&self, arg: &Bound<'_, PyAny>, op: UnaryOp) -> PyResult<Expr> {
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
    pub(crate) fn new(
        max_nodes: Option<usize>,
        max_pool_entries: Option<usize>,
        gc_threshold: Option<usize>,
    ) -> Self {
        let pool = max_pool_entries.or_else(|| max_nodes.map(|n| n.saturating_mul(8)));
        Self {
            inner: Arc::new(SharedContext::new(max_nodes, pool, gc_threshold)),
        }
    }

    pub(crate) fn int(&self, value: &Bound<'_, PyAny>) -> PyResult<Expr> {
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

    pub(crate) fn rat(&self, num: i64, den: i64) -> PyResult<Expr> {
        let mut guard = self.inner.lock_state();
        let id = guard.arena.intern_rat(num, den).map_err(map_arena_err)?;
        let slot = guard.alloc_root(id, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    pub(crate) fn float64(&self, value: f64) -> PyResult<Expr> {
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
    pub(crate) fn symbol(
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

    pub(crate) fn sqrt(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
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

    pub(crate) fn sin(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Sin)
    }
    pub(crate) fn cos(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Cos)
    }
    pub(crate) fn tan(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Tan)
    }
    pub(crate) fn exp(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Exp)
    }
    pub(crate) fn log(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Log)
    }
    #[pyo3(name = "Abs")]
    pub(crate) fn abs(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Abs)
    }
    pub(crate) fn sinh(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Sinh)
    }
    pub(crate) fn cosh(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Cosh)
    }
    pub(crate) fn tanh(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Tanh)
    }
    pub(crate) fn asin(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Asin)
    }
    pub(crate) fn acos(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Acos)
    }
    pub(crate) fn atan(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Atan)
    }
    pub(crate) fn sign(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
        self.apply_unary(arg, UnaryOp::Sign)
    }
    pub(crate) fn cot(&self, arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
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

    pub(crate) fn atan2(&self, y: &Bound<'_, PyAny>, x: &Bound<'_, PyAny>) -> PyResult<Expr> {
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
    pub(crate) fn min(&self, args: &Bound<'_, PyTuple>) -> PyResult<Expr> {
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
    pub(crate) fn max(&self, args: &Bound<'_, PyTuple>) -> PyResult<Expr> {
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
    pub(crate) fn poly(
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
    pub(crate) fn derivative(&self, expr: &Bound<'_, PyAny>, vars: &Bound<'_, PyTuple>) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut v_ops: Vec<PyOperand> = Vec::new();
        let mut i = 0usize;
        let len = vars.len();
        while i < len {
            let item = vars.get_item(i)?;
            if let Ok(t) = item.cast::<PyTuple>() {
                if t.len() != 2 {
                    return Err(PyValueError::new_err("Derivative tuple must be (var, order)"));
                }
                let v = extract_py_operand(&self.inner, &t.get_item(0)?)?;
                let ord: usize = t.get_item(1)?.extract()?;
                if ord == 0 {
                    return Err(PyValueError::new_err("Derivative order must be >= 1"));
                }
                for _ in 0..ord {
                    v_ops.push(v.clone());
                }
                i += 1;
            } else {
                let v = extract_py_operand(&self.inner, &item)?;
                if i + 1 < len {
                    let next = vars.get_item(i + 1)?;
                    if let Ok(ord) = next.extract::<usize>()
                        && !next.is_instance_of::<PyBool>()
                    {
                        if ord == 0 {
                            return Err(PyValueError::new_err("Derivative order must be >= 1"));
                        }
                        for _ in 0..ord {
                            v_ops.push(v.clone());
                        }
                        i += 2;
                        continue;
                    }
                }
                v_ops.push(v);
                i += 1;
            }
        }
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let vids: Vec<ExprId> = v_ops
            .into_iter()
            .map(|o| intern_operand(&mut guard, o))
            .collect::<Result<_, _>>()
            .map_err(map_arena_err)?;
        let res = guard.arena.derivative(eid, &vids).map_err(map_arena_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(name = "Function")]
    pub(crate) fn function(&self, name: &str) -> PyResult<PyFunction> {
        let mut guard = self.inner.lock_state();
        let fid = guard.arena.intern_func_name(name).map_err(map_arena_err)?;
        drop(guard);
        Ok(PyFunction {
            ctx: Arc::clone(&self.inner),
            fid,
            name: name.to_string(),
        })
    }

    #[pyo3(name = "Subs")]
    pub(crate) fn subs_node(&self, expr: &Bound<'_, PyAny>, var: &Expr, point: &Bound<'_, PyAny>) -> PyResult<Expr> {
        ensure_same_ctx(&self.inner, &var.ctx)?;
        let e_op = extract_py_operand(&self.inner, expr)?;
        let p_op = extract_py_operand(&self.inner, point)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let vid = guard.get_root(var.slot);
        let pid = intern_operand(&mut guard, p_op).map_err(map_arena_err)?;
        let res = guard.arena.subs_node(eid, vid, pid).map_err(map_arena_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    pub(crate) fn doit(&self, expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_ode::doit(&mut guard.arena, eid).map_err(map_ode_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(signature = (ode, func = None, ics = None))]
    pub(crate) fn dsolve(
        &self,
        ode: &Bound<'_, PyAny>,
        func: Option<&Expr>,
        ics: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Eq> {
        if let Some(f) = func {
            ensure_same_ctx(&self.inner, &f.ctx)?;
        }
        let ode_pair = extract_eq_or_expr(&self.inner, ode)?;
        let mut ic_ops: Vec<(PyOperand, PyOperand)> = Vec::new();
        if let Some(d) = ics {
            for (k, v) in d.iter() {
                ic_ops.push((
                    extract_py_operand(&self.inner, &k)?,
                    extract_py_operand(&self.inner, &v)?,
                ));
            }
        }
        let mut guard = self.inner.lock_state();
        let ode_expr = match ode_pair {
            (lhs_op, Some(rhs_op)) => {
                let l = intern_operand(&mut guard, lhs_op).map_err(map_arena_err)?;
                let r = intern_operand(&mut guard, rhs_op).map_err(map_arena_err)?;
                guard.arena.sub(l, r).map_err(map_arena_err)?
            }
            (lhs_op, None) => intern_operand(&mut guard, lhs_op).map_err(map_arena_err)?,
        };
        let func_id = func.map(|f| guard.get_root(f.slot));
        let mut ic_ids: Vec<(ExprId, ExprId)> = Vec::with_capacity(ic_ops.len());
        for (k_op, v_op) in ic_ops {
            let k = intern_operand(&mut guard, k_op).map_err(map_arena_err)?;
            let v = intern_operand(&mut guard, v_op).map_err(map_arena_err)?;
            ic_ids.push((k, v));
        }
        let ics_slice = if ic_ids.is_empty() {
            None
        } else {
            Some(ic_ids.as_slice())
        };
        let (sl, sr) = rsym_ode::dsolve(&mut guard.arena, ode_expr, func_id, ics_slice)
            .map_err(map_ode_err)?;
        let slots = guard.alloc_roots_and_gc(&[sl, sr], &self.inner.pending_frees);
        drop(guard);
        Ok(Eq {
            ctx: Arc::clone(&self.inner),
            lhs_slot: slots[0],
            rhs_slot: slots[1],
        })
    }

    #[pyo3(signature = (ode, sol, func = None))]
    pub(crate) fn checkodesol(
        &self,
        ode: &Bound<'_, PyAny>,
        sol: &Bound<'_, PyAny>,
        func: Option<&Expr>,
    ) -> PyResult<bool> {
        if let Some(f) = func {
            ensure_same_ctx(&self.inner, &f.ctx)?;
        }
        let ode_pair = extract_eq_or_expr(&self.inner, ode)?;
        let sol_eq = sol.cast::<Eq>().map_err(|_| {
            PyTypeError::new_err("checkodesol expects sol to be an rsym.Eq")
        })?;
        ensure_same_ctx(&self.inner, &sol_eq.borrow().ctx)?;
        let (sol_lhs_slot, sol_rhs_slot) = (sol_eq.borrow().lhs_slot, sol_eq.borrow().rhs_slot);

        let mut guard = self.inner.lock_state();
        let ode_expr = match ode_pair {
            (lhs_op, Some(rhs_op)) => {
                let l = intern_operand(&mut guard, lhs_op).map_err(map_arena_err)?;
                let r = intern_operand(&mut guard, rhs_op).map_err(map_arena_err)?;
                guard.arena.sub(l, r).map_err(map_arena_err)?
            }
            (lhs_op, None) => intern_operand(&mut guard, lhs_op).map_err(map_arena_err)?,
        };
        let sol_l = guard.get_root(sol_lhs_slot);
        let sol_r = guard.get_root(sol_rhs_slot);
        let (f_id, _, v_id) = match func {
            Some(f) => rsym_ode::classify::unpack_func(&guard.arena, guard.get_root(f.slot))
                .map_err(map_ode_err)?,
            None => rsym_ode::classify::detect_func(&guard.arena, ode_expr)
                .map_err(map_ode_err)?,
        };
        rsym_ode::checkodesol(&mut guard.arena, ode_expr, sol_l, sol_r, f_id, v_id)
            .map_err(map_ode_err)
    }

    #[pyo3(signature = (src, symbols = None))]
    pub(crate) fn parse(&self, src: &str, symbols: Option<&Bound<'_, PyDict>>) -> PyResult<Expr> {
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

    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn from_sympy(&self, py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Expr> {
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

    pub(crate) fn const_i(&self) -> PyResult<Expr> {
        self.intern_const_expr(MathConst::I)
    }
    pub(crate) fn const_pi(&self) -> PyResult<Expr> {
        self.intern_const_expr(MathConst::Pi)
    }
    pub(crate) fn const_e(&self) -> PyResult<Expr> {
        self.intern_const_expr(MathConst::E)
    }
    pub(crate) fn const_inf(&self) -> PyResult<Expr> {
        self.intern_const_expr(MathConst::Inf)
    }
    pub(crate) fn const_neg_inf(&self) -> PyResult<Expr> {
        self.intern_const_expr(MathConst::NegInf)
    }
    pub(crate) fn const_zoo(&self) -> PyResult<Expr> {
        self.intern_const_expr(MathConst::Zoo)
    }
    pub(crate) fn const_nan(&self) -> PyResult<Expr> {
        self.intern_const_expr(MathConst::NaN)
    }

    pub(crate) fn node_count(&self) -> usize {
        self.inner.lock_state().arena.len()
    }
    pub(crate) fn pool_lens(&self) -> (usize, usize, usize) {
        self.inner.lock_state().arena.pool_lens()
    }
    pub(crate) fn big_pool_lens(&self) -> (usize, usize) {
        self.inner.lock_state().arena.big_pool_lens()
    }
    pub(crate) fn scratch_lens(&self) -> (usize, usize, usize) {
        self.inner.lock_state().arena.scratch_lens()
    }
    pub(crate) fn live_roots(&self) -> usize {
        self.inner.lock_and_drain().live_roots()
    }
    pub(crate) fn max_nodes(&self) -> Option<usize> {
        self.inner.lock_state().arena.max_nodes()
    }
    pub(crate) fn max_pool_entries(&self) -> Option<usize> {
        self.inner.lock_state().arena.max_pool_entries()
    }

    /// Explicit safepoint compacting garbage collection across all pools.
    pub(crate) fn gc(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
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
    pub(crate) fn compile(&self, expr: &Expr, vars: &Bound<'_, PyAny>) -> PyResult<CompiledExpr> {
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
    pub(crate) fn gcd(&self, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let a_op = extract_py_operand(&self.inner, a)?;
        let b_op = extract_py_operand(&self.inner, b)?;
        let mut guard = self.inner.lock_state();
        let aid = intern_operand(&mut guard, a_op).map_err(map_arena_err)?;
        let bid = intern_operand(&mut guard, b_op).map_err(map_arena_err)?;
        let res = rsym_polys::expr_gcd(&mut guard.arena, aid, bid).map_err(map_poly_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Univariate square-free decomposition matching `sympy.sqf_list`.
    pub(crate) fn sqf_list(&self, expr: &Expr) -> PyResult<(Expr, Vec<(Expr, u32)>)> {
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let mut guard = self.inner.lock_state();
        let root = guard.get_root(expr.slot);
        let (c_id, list) = rsym_polys::expr_sqf_list(&mut guard.arena, root).map_err(map_poly_err)?;
        let (c_slot, out) = guard.root_batch_and_gc(&self.inner.pending_frees, |b| {
            let cs = b.push(c_id);
            let items = list
                .into_iter()
                .map(|(fid, mult)| {
                    (
                        Expr {
                            ctx: Arc::clone(&self.inner),
                            slot: b.push(fid),
                        },
                        mult,
                    )
                })
                .collect();
            (cs, items)
        });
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
    pub(crate) fn factor_list(&self, expr: &Expr) -> PyResult<(Expr, Vec<(Expr, u32)>)> {
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let mut guard = self.inner.lock_state();
        let root = guard.get_root(expr.slot);
        let (c_id, list) =
            rsym_polys::expr_factor_list(&mut guard.arena, root).map_err(map_poly_err)?;
        let (c_slot, out) = guard.root_batch_and_gc(&self.inner.pending_frees, |b| {
            let cs = b.push(c_id);
            let items = list
                .into_iter()
                .map(|(fid, mult)| {
                    (
                        Expr {
                            ctx: Arc::clone(&self.inner),
                            slot: b.push(fid),
                        },
                        mult,
                    )
                })
                .collect();
            (cs, items)
        });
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
    pub(crate) fn factor(&self, expr: &Expr) -> PyResult<Expr> {
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let mut guard = self.inner.lock_state();
        let root = guard.get_root(expr.slot);
        let res = rsym_polys::expr_factor(&mut guard.arena, root).map_err(map_poly_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Univariate/multivariate polynomial LCM matching `sympy.lcm`.
    pub(crate) fn lcm(&self, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let a_op = extract_py_operand(&self.inner, a)?;
        let b_op = extract_py_operand(&self.inner, b)?;
        let mut guard = self.inner.lock_state();
        let aid = intern_operand(&mut guard, a_op).map_err(map_arena_err)?;
        let bid = intern_operand(&mut guard, b_op).map_err(map_arena_err)?;
        let res = rsym_polys::expr_lcm(&mut guard.arena, aid, bid).map_err(map_poly_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Cancels common polynomial factors between numerator and denominator (`sympy.cancel`).
    pub(crate) fn cancel(&self, expr: &Expr) -> PyResult<Expr> {
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let mut guard = self.inner.lock_state();
        let root = guard.get_root(expr.slot);
        let res = rsym_polys::expr_cancel(&mut guard.arena, root).map_err(map_poly_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Combines rational terms over a common denominator (`sympy.together`).
    pub(crate) fn together(&self, expr: &Expr) -> PyResult<Expr> {
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let mut guard = self.inner.lock_state();
        let root = guard.get_root(expr.slot);
        let res = rsym_polys::expr_together(&mut guard.arena, root).map_err(map_poly_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Univariate partial fraction decomposition over `QQ` (`sympy.apart`).
    #[pyo3(signature = (expr, var = None))]
    pub(crate) fn apart(&self, expr: &Expr, var: Option<&Expr>) -> PyResult<Expr> {
        if let Some(v) = var {
            ensure_same_ctx(&self.inner, &v.ctx)?;
        }
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let mut guard = self.inner.lock_state();
        let root = guard.get_root(expr.slot);
        let vid = var.map(|v| guard.get_root(v.slot));
        let res = rsym_polys::expr_apart(&mut guard.arena, root, vid).map_err(map_poly_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Computes the unique reduced monic Gröbner basis over `QQ` (matching `sympy.groebner`).
    #[pyo3(signature = (polys, *gens, order = "grevlex", max_steps = rsym_polys::DEFAULT_GROEBNER_MAX_STEPS, max_basis = rsym_polys::DEFAULT_GROEBNER_MAX_BASIS, max_coeff_bits = None))]
    pub(crate) fn groebner(
        &self,
        polys: &Bound<'_, PyAny>,
        gens: &Bound<'_, PyTuple>,
        order: &str,
        max_steps: usize,
        max_basis: usize,
        max_coeff_bits: Option<usize>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let py = polys.py();
        let ord = rsym_polys::MonomialOrder::parse(order).ok_or_else(|| {
            PyValueError::new_err(format!("unknown monomial order: {order:?}"))
        })?;
        let config = rsym_polys::GroebnerConfig {
            max_steps,
            max_basis,
            max_coeff_bits: max_coeff_bits.unwrap_or(rsym_polys::DEFAULT_GROEBNER_MAX_COEFF_BITS),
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
                    let pq = rsym_polys::expr_to_poly_qq(&guard.arena, id, &[], ord)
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
                    rsym_polys::expr_to_poly_qq(&guard.arena, id, &gen_ids, ord)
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

        let slots = {
            let mut guard = self.inner.lock_state();
            let mut eids = Vec::with_capacity(basis.len());
            for b in &basis {
                let eid = rsym_polys::poly_qq_to_expr(&mut guard.arena, b, &gen_ids)
                    .map_err(map_arena_err)?;
                eids.push(eid);
            }
            guard.alloc_roots_and_gc(&eids, &self.inner.pending_frees)
        };
        let mut out = Vec::with_capacity(slots.len());
        for slot in slots {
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
        Ok(out)
    }

    /// Computes multivariate division `(quotients, remainder)` matching `sympy.reduced`.
    #[pyo3(signature = (f, divisors, *gens, order = "grevlex"))]
    pub(crate) fn reduced(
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
            let pf = rsym_polys::expr_to_poly_qq(&guard.arena, fid, &gen_ids, ord)
                .map_err(map_poly_err)?;
            let mut pd = Vec::with_capacity(dids.len());
            for &did in &dids {
                pd.push(
                    rsym_polys::expr_to_poly_qq(&guard.arena, did, &gen_ids, ord)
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
        let mut q_ids = Vec::with_capacity(qs.len());
        for q in &qs {
            q_ids.push(
                rsym_polys::poly_qq_to_expr(&mut guard.arena, q, &gen_ids)
                    .map_err(map_arena_err)?,
            );
        }
        let r_id =
            rsym_polys::poly_qq_to_expr(&mut guard.arena, &r, &gen_ids).map_err(map_arena_err)?;
        let (q_exprs, r_slot) = guard.root_batch_and_gc(&self.inner.pending_frees, |b| {
            let qes = b
                .push_slice(&q_ids)
                .into_iter()
                .map(|slot| Expr {
                    ctx: Arc::clone(&self.inner),
                    slot,
                })
                .collect();
            (qes, b.push(r_id))
        });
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
    pub(crate) fn matrix(&self, args: &Bound<'_, PyTuple>) -> PyResult<Matrix> {
        build_matrix_from_args(&self.inner, args)
    }

    #[pyo3(signature = (rows, cols = None))]
    pub(crate) fn zeros(&self, rows: usize, cols: Option<usize>) -> PyResult<Matrix> {
        let c = cols.unwrap_or(rows);
        let mut guard = self.inner.lock_state();
        let m = rsym_matrices::DenseMatrix::zeros(&mut guard.arena, rows, c)
            .map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.inner, &mut guard, m))
    }

    #[pyo3(signature = (rows, cols = None))]
    pub(crate) fn ones(&self, rows: usize, cols: Option<usize>) -> PyResult<Matrix> {
        let c = cols.unwrap_or(rows);
        let mut guard = self.inner.lock_state();
        let m = rsym_matrices::DenseMatrix::ones(&mut guard.arena, rows, c)
            .map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.inner, &mut guard, m))
    }

    pub(crate) fn eye(&self, n: usize) -> PyResult<Matrix> {
        let mut guard = self.inner.lock_state();
        let m = rsym_matrices::DenseMatrix::eye(&mut guard.arena, n).map_err(map_matrix_err)?;
        Ok(alloc_matrix_from_dense(&self.inner, &mut guard, m))
    }

    #[pyo3(signature = (*args))]
    pub(crate) fn diag(&self, args: &Bound<'_, PyTuple>) -> PyResult<Matrix> {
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

    pub(crate) fn hessian(&self, expr: &Expr, vars: &Bound<'_, PyAny>) -> PyResult<Matrix> {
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
        Ok(alloc_matrix_from_dense_and_gc(&self.inner, &mut guard, h))
    }

    #[pyo3(name = "Order", signature = (expr, *args))]
    pub(crate) fn order(&self, expr: &Bound<'_, PyAny>, args: &Bound<'_, PyTuple>) -> PyResult<Expr> {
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
    pub(crate) fn accum_bounds(&self, lo: &Bound<'_, PyAny>, hi: &Bound<'_, PyAny>) -> PyResult<Expr> {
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
    pub(crate) fn series(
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
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    pub(crate) fn leadterm(&self, expr: &Bound<'_, PyAny>, x: &Expr) -> PyResult<(Expr, Expr)> {
        ensure_same_ctx(&self.inner, &x.ctx)?;
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let vid = guard.get_root(x.slot);
        let (c_id, e_id) =
            rsym_calculus::leadterm(&mut guard.arena, eid, vid).map_err(map_calculus_err)?;
        let (c_slot, e_slot) = guard.root_batch_and_gc(&self.inner.pending_frees, |b| {
            (b.push(c_id), b.push(e_id))
        });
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
    pub(crate) fn limit(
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
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(name = "Integral", signature = (expr, *limits))]
    pub(crate) fn integral(&self, expr: &Bound<'_, PyAny>, limits: &Bound<'_, PyTuple>) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let lim_specs = extract_integral_limits(&self.inner, limits)?;
        let mut guard = self.inner.lock_state();
        let mut cur = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        if lim_specs.is_empty() {
            let fs = find_free_symbols(&guard.arena, cur);
            if fs.len() != 1 {
                return Err(PyValueError::new_err(
                    "Integral requires an explicit integration variable when expression does not have a unique free symbol",
                ));
            }
            cur = guard
                .arena
                .integral(cur, fs[0], None)
                .map_err(map_arena_err)?;
        } else {
            for (v_op, bounds) in lim_specs {
                let vid = intern_operand(&mut guard, v_op).map_err(map_arena_err)?;
                let lim = match bounds {
                    Some((lo_op, hi_op)) => {
                        let lo = intern_operand(&mut guard, lo_op).map_err(map_arena_err)?;
                        let hi = intern_operand(&mut guard, hi_op).map_err(map_arena_err)?;
                        Some((lo, hi))
                    }
                    None => None,
                };
                cur = guard
                    .arena
                    .integral(cur, vid, lim)
                    .map_err(map_arena_err)?;
            }
        }
        let slot = guard.alloc_root_and_gc(cur, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(signature = (expr, *limits, max_steps = None))]
    pub(crate) fn integrate(
        &self,
        expr: &Bound<'_, PyAny>,
        limits: &Bound<'_, PyTuple>,
        max_steps: Option<usize>,
    ) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let lim_specs = extract_integral_limits(&self.inner, limits)?;
        let mut budget = rsym_integrate::IntegrateBudget::default();
        if let Some(ms) = max_steps {
            budget = budget.with_max_steps(ms);
        }
        let mut guard = self.inner.lock_state();
        let mut cur = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        if lim_specs.is_empty() {
            let fs = find_free_symbols(&guard.arena, cur);
            if fs.len() != 1 {
                return Err(PyValueError::new_err(
                    "integrate requires an explicit integration variable when expression does not have a unique free symbol",
                ));
            }
            cur = rsym_integrate::integrate(&mut guard.arena, cur, fs[0], budget)
                .map_err(map_integrate_err)?;
        } else {
            for (v_op, bounds) in lim_specs {
                let vid = intern_operand(&mut guard, v_op).map_err(map_arena_err)?;
                cur = match bounds {
                    Some((lo_op, hi_op)) => {
                        let lo = intern_operand(&mut guard, lo_op).map_err(map_arena_err)?;
                        let hi = intern_operand(&mut guard, hi_op).map_err(map_arena_err)?;
                        rsym_integrate::integrate_definite(
                            &mut guard.arena,
                            cur,
                            vid,
                            lo,
                            hi,
                            budget,
                        )
                        .map_err(map_integrate_err)?
                    }
                    None => rsym_integrate::integrate(&mut guard.arena, cur, vid, budget)
                        .map_err(map_integrate_err)?,
                };
            }
        }
        let slot = guard.alloc_root_and_gc(cur, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(signature = (expr, ratio = 1.7, max_steps = 256))]
    pub(crate) fn simplify(&self, expr: &Bound<'_, PyAny>, ratio: f64, max_steps: usize) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_simplify::simplify(
            &mut guard.arena,
            eid,
            rsym_simplify::SimplifyConfig { ratio, max_steps },
        )
        .map_err(map_simplify_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    pub(crate) fn trigsimp(&self, expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_simplify::trigsimp(&mut guard.arena, eid).map_err(map_simplify_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    pub(crate) fn ratsimp(&self, expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_simplify::ratsimp(&mut guard.arena, eid).map_err(map_simplify_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(signature = (expr, combine = "all", force = false))]
    pub(crate) fn powsimp(&self, expr: &Bound<'_, PyAny>, combine: &str, force: bool) -> PyResult<Expr> {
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
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(signature = (expr, force = false))]
    pub(crate) fn powdenest(&self, expr: &Bound<'_, PyAny>, force: bool) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_simplify::powdenest(&mut guard.arena, eid, force)
            .map_err(map_simplify_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    #[pyo3(signature = (expr, force = false))]
    pub(crate) fn logcombine(&self, expr: &Bound<'_, PyAny>, force: bool) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_simplify::logcombine(&mut guard.arena, eid, force)
            .map_err(map_simplify_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    pub(crate) fn radsimp(&self, expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_simplify::radsimp(&mut guard.arena, eid).map_err(map_simplify_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    pub(crate) fn collect(&self, expr: &Bound<'_, PyAny>, syms: &Bound<'_, PyAny>) -> PyResult<Expr> {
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
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    pub(crate) fn exptrigsimp(&self, expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
        let e_op = extract_py_operand(&self.inner, expr)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
        let res = rsym_simplify::exptrigsimp(&mut guard.arena, eid).map_err(map_simplify_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Computes a symbolic equation `Eq(lhs, rhs)` rooted in this context.
    #[pyo3(name = "Eq", signature = (lhs, rhs = None))]
    pub(crate) fn eq_expr(&self, lhs: &Bound<'_, PyAny>, rhs: Option<&Bound<'_, PyAny>>) -> PyResult<Eq> {
        let lhs_op = extract_py_operand(&self.inner, lhs)?;
        let rhs_op = match rhs {
            Some(r) => extract_py_operand(&self.inner, r)?,
            None => PyOperand::SmallInt(0),
        };
        let mut guard = self.inner.lock_state();
        let lid = intern_operand(&mut guard, lhs_op).map_err(map_arena_err)?;
        let rid = intern_operand(&mut guard, rhs_op).map_err(map_arena_err)?;
        let (ls, rs) = guard.root_batch_and_gc(&self.inner.pending_frees, |b| {
            (b.push(lid), b.push(rid))
        });
        drop(guard);
        Ok(Eq {
            ctx: Arc::clone(&self.inner),
            lhs_slot: ls,
            rhs_slot: rs,
        })
    }

    /// Constructs canonical indexed polynomial root `CRootOf(poly, index, var=None)`.
    #[pyo3(name = "CRootOf", signature = (poly, index, var = None))]
    pub(crate) fn crootof(
        &self,
        poly: &Bound<'_, PyAny>,
        index: u32,
        var: Option<&Expr>,
    ) -> PyResult<Expr> {
        if let Some(v) = var {
            ensure_same_ctx(&self.inner, &v.ctx)?;
        }
        let p_op = extract_py_operand(&self.inner, poly)?;
        let mut guard = self.inner.lock_state();
        let pid = intern_operand(&mut guard, p_op).map_err(map_arena_err)?;
        let vid = match var {
            Some(v) => guard.get_root(v.slot),
            None => {
                let syms = find_free_symbols(&guard.arena, pid);
                if syms.len() != 1 {
                    return Err(PyValueError::new_err(
                        "CRootOf requires a univariate polynomial (pass var=... explicitly if ambiguous)",
                    ));
                }
                syms[0]
            }
        };
        let (p_qq, _) =
            rsym_polys::dup::bridge::expr_to_dup_qq(&guard.arena, pid, Some(vid))
                .map_err(map_poly_err)?;
        let (_, prim) = p_qq.num.primitive_part();
        let prim_expr =
            rsym_polys::dup::bridge::dup_zz_to_expr(&mut guard.arena, &prim, Some(vid))
                .map_err(map_poly_err)?;
        let ivs = rsym_solvers::isolate_real_roots_sqf(&prim);
        if (index as usize) >= ivs.len() {
            return Err(PyValueError::new_err(format!(
                "CRootOf index {index} out of range (polynomial has {} real roots)",
                ivs.len()
            )));
        }
        let res = guard
            .arena
            .root_of(prim_expr, vid, index)
            .map_err(map_arena_err)?;
        let slot = guard.alloc_root_and_gc(res, &self.inner.pending_frees);
        drop(guard);
        Ok(Expr {
            ctx: Arc::clone(&self.inner),
            slot,
        })
    }

    /// Solves a linear system given equations (`Expr`/`Eq`) or `(A, b)` matrix pair.
    #[pyo3(signature = (system, *vars))]
    pub(crate) fn linsolve(&self, system: &Bound<'_, PyAny>, vars: &Bound<'_, PyTuple>) -> PyResult<Set> {
        let var_ops = extract_var_tuple(&self.inner, vars)?;
        if let Ok(tup) = system.cast::<PyTuple>()
            && tup.len() == 2
            && let (Ok(a_m), Ok(b_m)) = (tup.get_item(0)?.cast::<Matrix>(), tup.get_item(1)?.cast::<Matrix>())
        {
            let a_ref = a_m.borrow();
            let b_ref = b_m.borrow();
            ensure_same_ctx(&self.inner, &a_ref.ctx)?;
            ensure_same_ctx(&self.inner, &b_ref.ctx)?;
            let mut guard = self.inner.lock_state();
            let a = a_ref.dense_locked(&guard);
            let b = b_ref.dense_locked(&guard);
            let mut vids = Vec::with_capacity(var_ops.len());
            for op in var_ops {
                vids.push(intern_operand(&mut guard, op).map_err(map_arena_err)?);
            }
            if vids.is_empty() {
                for i in 0..a.cols {
                    vids.push(
                        guard
                            .arena
                            .intern_symbol(&format!("tau{i}"), AssumptionBits::default_symbol())
                            .map_err(map_arena_err)?,
                    );
                }
            }
            let set = rsym_solvers::linsolve_matrix(&mut guard.arena, &a, &b, &vids)
                .map_err(map_solver_err)?;
            return Ok(alloc_set_and_gc(&self.inner, &mut guard, set));
        }

        let eq_ops = extract_eq_or_expr_list(&self.inner, system)?;
        let mut guard = self.inner.lock_state();
        let mut eids = Vec::with_capacity(eq_ops.len());
        for op in eq_ops {
            eids.push(intern_eq_operand(&mut guard, op).map_err(map_arena_err)?);
        }
        let mut vids = Vec::with_capacity(var_ops.len());
        for op in var_ops {
            vids.push(intern_operand(&mut guard, op).map_err(map_arena_err)?);
        }
        let set = rsym_solvers::linsolve(&mut guard.arena, &eids, &vids).map_err(map_solver_err)?;
        Ok(alloc_set_and_gc(&self.inner, &mut guard, set))
    }

    /// Exact polynomial roots dictionary `{root: multiplicity}` (degrees 1..=4 per factor).
    #[pyo3(signature = (poly, var = None))]
    pub(crate) fn roots(
        &self,
        py: Python<'_>,
        poly: &Bound<'_, PyAny>,
        var: Option<&Expr>,
    ) -> PyResult<Py<PyDict>> {
        if let Some(v) = var {
            ensure_same_ctx(&self.inner, &v.ctx)?;
        }
        let p_op = extract_eq_or_expr_item(&self.inner, poly)?;
        let pairs: Vec<(Expr, u32)> = {
            let mut guard = self.inner.lock_state();
            let pid = intern_eq_operand(&mut guard, p_op).map_err(map_arena_err)?;
            let vid = match var {
                Some(v) => guard.get_root(v.slot),
                None => {
                    let syms = find_free_symbols(&guard.arena, pid);
                    if syms.len() != 1 {
                        return Err(PyValueError::new_err(
                            "roots() requires a variable when polynomial has != 1 symbol",
                        ));
                    }
                    syms[0]
                }
            };
            let rs = rsym_solvers::poly_roots(&mut guard.arena, pid, vid).map_err(map_solver_err)?;
            guard.root_batch_and_gc(&self.inner.pending_frees, |b| {
                rs.into_iter()
                    .map(|(id, mult)| {
                        (
                            Expr {
                                ctx: Arc::clone(&self.inner),
                                slot: b.push(id),
                            },
                            mult,
                        )
                    })
                    .collect()
            })
        };
        let dict = PyDict::new(py);
        for (e, m) in pairs {
            dict.set_item(e, m)?;
        }
        Ok(dict.unbind())
    }

    /// All real roots of a univariate `ZZ`/`QQ` polynomial (ascending, with multiplicity).
    #[pyo3(signature = (poly, var = None))]
    pub(crate) fn real_roots(
        &self,
        poly: &Bound<'_, PyAny>,
        var: Option<&Expr>,
    ) -> PyResult<Vec<Expr>> {
        if let Some(v) = var {
            ensure_same_ctx(&self.inner, &v.ctx)?;
        }
        let p_op = extract_eq_or_expr_item(&self.inner, poly)?;
        let mut guard = self.inner.lock_state();
        let pid = intern_eq_operand(&mut guard, p_op).map_err(map_arena_err)?;
        let vid = match var {
            Some(v) => guard.get_root(v.slot),
            None => {
                let syms = find_free_symbols(&guard.arena, pid);
                if syms.len() != 1 {
                    return Err(PyValueError::new_err(
                        "real_roots() requires a variable when polynomial has != 1 symbol",
                    ));
                }
                syms[0]
            }
        };
        let rs = rsym_solvers::real_roots(&mut guard.arena, pid, vid).map_err(map_solver_err)?;
        let slots = guard.alloc_roots_and_gc(&rs, &self.inner.pending_frees);
        drop(guard);
        Ok(slots
            .into_iter()
            .map(|slot| Expr {
                ctx: Arc::clone(&self.inner),
                slot,
            })
            .collect())
    }

    /// Univariate solver returning a sorted list of verified exact roots (`solve(eq, x)`).
    #[pyo3(signature = (expr_or_eq, var = None))]
    pub(crate) fn solve(
        &self,
        expr_or_eq: &Bound<'_, PyAny>,
        var: Option<&Expr>,
    ) -> PyResult<Vec<Expr>> {
        if let Some(v) = var {
            ensure_same_ctx(&self.inner, &v.ctx)?;
        }
        let item = extract_eq_or_expr_item(&self.inner, expr_or_eq)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_eq_operand(&mut guard, item).map_err(map_arena_err)?;
        let vid = match var {
            Some(v) => guard.get_root(v.slot),
            None => {
                let syms = find_free_symbols(&guard.arena, eid);
                if syms.len() != 1 {
                    return Err(PyValueError::new_err(
                        "solve() requires var=... when expression does not have exactly 1 free symbol",
                    ));
                }
                syms[0]
            }
        };
        let rs = rsym_solvers::solve(&mut guard.arena, eid, vid).map_err(map_solver_err)?;
        let slots = guard.alloc_roots_and_gc(&rs, &self.inner.pending_frees);
        drop(guard);
        Ok(slots
            .into_iter()
            .map(|slot| Expr {
                ctx: Arc::clone(&self.inner),
                slot,
            })
            .collect())
    }

    /// Set-valued univariate solver `solveset(eq, x, domain=Complexes|Reals)`.
    #[pyo3(signature = (expr_or_eq, var = None, domain = None))]
    pub(crate) fn solveset(
        &self,
        expr_or_eq: &Bound<'_, PyAny>,
        var: Option<&Expr>,
        domain: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Set> {
        if let Some(v) = var {
            ensure_same_ctx(&self.inner, &v.ctx)?;
        }
        let dom = parse_domain_arg(domain)?;
        let item = extract_eq_or_expr_item(&self.inner, expr_or_eq)?;
        let mut guard = self.inner.lock_state();
        let eid = intern_eq_operand(&mut guard, item).map_err(map_arena_err)?;
        let vid = match var {
            Some(v) => guard.get_root(v.slot),
            None => {
                let syms = find_free_symbols(&guard.arena, eid);
                if syms.len() != 1 {
                    return Err(PyValueError::new_err(
                        "solveset() requires var=... when expression does not have exactly 1 free symbol",
                    ));
                }
                syms[0]
            }
        };
        let set =
            rsym_solvers::solveset(&mut guard.arena, eid, vid, dom).map_err(map_solver_err)?;
        Ok(alloc_set_and_gc(&self.inner, &mut guard, set))
    }

    /// Nonlinear polynomial system solver via Lex Reduced Gröbner basis.
    #[pyo3(signature = (system, *vars, max_steps = rsym_polys::DEFAULT_GROEBNER_MAX_STEPS, max_basis = rsym_polys::DEFAULT_GROEBNER_MAX_BASIS, max_coeff_bits = None))]
    pub(crate) fn nonlinsolve(
        &self,
        system: &Bound<'_, PyAny>,
        vars: &Bound<'_, PyTuple>,
        max_steps: usize,
        max_basis: usize,
        max_coeff_bits: Option<usize>,
    ) -> PyResult<Set> {
        let eq_ops = extract_eq_or_expr_list(&self.inner, system)?;
        let var_ops = extract_var_tuple(&self.inner, vars)?;
        let mut guard = self.inner.lock_state();
        let mut eids = Vec::with_capacity(eq_ops.len());
        for op in eq_ops {
            eids.push(intern_eq_operand(&mut guard, op).map_err(map_arena_err)?);
        }
        let mut vids = Vec::with_capacity(var_ops.len());
        for op in var_ops {
            vids.push(intern_operand(&mut guard, op).map_err(map_arena_err)?);
        }
        let cfg = rsym_polys::GroebnerConfig {
            max_steps,
            max_basis,
            max_coeff_bits: max_coeff_bits.unwrap_or(rsym_polys::DEFAULT_GROEBNER_MAX_COEFF_BITS),
        };
        let set =
            rsym_solvers::nonlinsolve(&mut guard.arena, &eids, &vids, cfg).map_err(map_solver_err)?;
        Ok(alloc_set_and_gc(&self.inner, &mut guard, set))
    }

    pub(crate) fn count_ops(&self, expr: &Expr) -> PyResult<usize> {
        ensure_same_ctx(&self.inner, &expr.ctx)?;
        let guard = self.inner.lock_state();
        let id = guard.get_root(expr.slot);
        Ok(rsym_simplify::count_ops(&guard.arena, id))
    }
}


#[pymodule]
fn _rsym(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Context>()?;
    m.add_class::<Expr>()?;
    m.add_class::<Poly>()?;
    m.add_class::<CompiledExpr>()?;
    m.add_class::<Matrix>()?;
    m.add_class::<SparseMatrix>()?;
    m.add_class::<Eq>()?;
    m.add_class::<Set>()?;
    m.add_class::<PyFunction>()?;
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
    m.add_function(wrap_pyfunction!(py_finite_set, m)?)?;
    m.add_function(wrap_pyfunction!(py_interval, m)?)?;
    m.add_function(wrap_pyfunction!(py_union, m)?)?;
    m.add_function(wrap_pyfunction!(py_intersection, m)?)?;
    m.add_function(wrap_pyfunction!(py_complement, m)?)?;
    m.add_function(wrap_pyfunction!(py_crootof, m)?)?;
    m.add_function(wrap_pyfunction!(linsolve, m)?)?;
    m.add_function(wrap_pyfunction!(roots, m)?)?;
    m.add_function(wrap_pyfunction!(real_roots, m)?)?;
    m.add_function(wrap_pyfunction!(solve, m)?)?;
    m.add_function(wrap_pyfunction!(solveset, m)?)?;
    m.add_function(wrap_pyfunction!(nonlinsolve, m)?)?;
    m.add_function(wrap_pyfunction!(py_integral, m)?)?;
    m.add_function(wrap_pyfunction!(integrate, m)?)?;
    m.add_function(wrap_pyfunction!(py_subs_node, m)?)?;
    m.add_function(wrap_pyfunction!(doit, m)?)?;
    m.add_function(wrap_pyfunction!(dsolve, m)?)?;
    m.add_function(wrap_pyfunction!(checkodesol, m)?)?;
    m.add("O", m.getattr("Order")?)?;
    m.add("EmptySet", Set { ctx: default_ctx_arc(), repr: PySetRepr::EmptySet })?;
    m.add("Reals", Set { ctx: default_ctx_arc(), repr: PySetRepr::Reals })?;
    m.add("Complexes", Set { ctx: default_ctx_arc(), repr: PySetRepr::Complexes })?;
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
