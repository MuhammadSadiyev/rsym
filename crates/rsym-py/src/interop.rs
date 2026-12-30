use std::str::FromStr;

use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyDict, PyFloat, PyInt, PyTuple};
use rsym_core::{Arena, ArenaError, AssumptionBits, ExprId, ExprNode, MathConst, NaryOp, UnaryOp, num};
use rustc_hash::FxHashMap;

use crate::ctx_state::*;
/// Owned snapshot node extracted under `state` lock so SymPy construction runs lock-free.
pub(crate) enum SnapNode {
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
    UserFn(String, Vec<u32>),
}

/// Iterative post-order DAG snapshot (stack-overflow-safe on arbitrarily deep DAGs).
pub(crate) fn snapshot_dag_iter(arena: &Arena, root: ExprId) -> (Vec<SnapNode>, u32) {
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
                if let NaryOp::User(fid) = op {
                    SnapNode::UserFn(arena.func_name(fid).to_string(), mapped)
                } else {
                    SnapNode::NaryFn(op, mapped)
                }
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

pub(crate) struct SymPySingletons<'py> {
    pub(crate) add_cls: Bound<'py, PyAny>,
    pub(crate) mul_cls: Bound<'py, PyAny>,
    pub(crate) pow_cls: Bound<'py, PyAny>,
    pub(crate) integer_cls: Bound<'py, PyAny>,
    pub(crate) rational_cls: Bound<'py, PyAny>,
    pub(crate) float_cls: Bound<'py, PyAny>,
    pub(crate) symbol_cls: Bound<'py, PyAny>,
    pub(crate) sin_cls: Bound<'py, PyAny>,
    pub(crate) cos_cls: Bound<'py, PyAny>,
    pub(crate) tan_cls: Bound<'py, PyAny>,
    pub(crate) exp_cls: Bound<'py, PyAny>,
    pub(crate) log_cls: Bound<'py, PyAny>,
    pub(crate) abs_cls: Bound<'py, PyAny>,
    pub(crate) sinh_cls: Bound<'py, PyAny>,
    pub(crate) cosh_cls: Bound<'py, PyAny>,
    pub(crate) tanh_cls: Bound<'py, PyAny>,
    pub(crate) asin_cls: Bound<'py, PyAny>,
    pub(crate) acos_cls: Bound<'py, PyAny>,
    pub(crate) atan_cls: Bound<'py, PyAny>,
    pub(crate) sign_cls: Bound<'py, PyAny>,
    pub(crate) cot_cls: Bound<'py, PyAny>,
    pub(crate) order_cls: Bound<'py, PyAny>,
    pub(crate) accum_bounds_cls: Bound<'py, PyAny>,
    pub(crate) crootof_cls: Bound<'py, PyAny>,
    pub(crate) integral_cls: Bound<'py, PyAny>,
    pub(crate) subs_cls: Bound<'py, PyAny>,
    pub(crate) function_cls: Bound<'py, PyAny>,
    pub(crate) applied_undef_cls: Bound<'py, PyAny>,
    pub(crate) eq_cls: Bound<'py, PyAny>,
    atan2_cls: Bound<'py, PyAny>,
    pub(crate) min_cls: Bound<'py, PyAny>,
    pub(crate) max_cls: Bound<'py, PyAny>,
    pub(crate) deriv_cls: Bound<'py, PyAny>,
    pub(crate) s_i: Bound<'py, PyAny>,
    pub(crate) s_pi: Bound<'py, PyAny>,
    pub(crate) s_e: Bound<'py, PyAny>,
    pub(crate) s_oo: Bound<'py, PyAny>,
    pub(crate) s_neg_oo: Bound<'py, PyAny>,
    pub(crate) s_zoo: Bound<'py, PyAny>,
    pub(crate) s_nan: Bound<'py, PyAny>,
}

impl<'py> SymPySingletons<'py> {
    pub(crate) fn load(py: Python<'py>) -> PyResult<Self> {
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
            crootof_cls: sympy.getattr("CRootOf")?,
            integral_cls: sympy.getattr("Integral")?,
            subs_cls: sympy.getattr("Subs")?,
            function_cls: sympy.getattr("Function")?,
            applied_undef_cls: sympy
                .getattr("core")?
                .getattr("function")?
                .getattr("AppliedUndef")?,
            eq_cls: sympy.getattr("Eq")?,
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

pub(crate) fn build_sympy_from_snapshot<'py>(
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
                    NaryOp::RootOf => {
                        if py_args.len() != 3 {
                            return Err(PyValueError::new_err("CRootOf expects 3 internal args"));
                        }
                        sp.crootof_cls
                            .call1((py_args[0].clone_ref(py), py_args[2].clone_ref(py)))?
                            .unbind()
                    }
                    NaryOp::Integral => {
                        if py_args.len() == 2 {
                            sp.integral_cls
                                .call1((py_args[0].clone_ref(py), py_args[1].clone_ref(py)))?
                                .unbind()
                        } else if py_args.len() == 4 {
                            let lim = PyTuple::new(
                                py,
                                [
                                    py_args[1].clone_ref(py),
                                    py_args[2].clone_ref(py),
                                    py_args[3].clone_ref(py),
                                ],
                            )?;
                            sp.integral_cls
                                .call1((py_args[0].clone_ref(py), lim))?
                                .unbind()
                        } else {
                            return Err(PyValueError::new_err(
                                "Integral expects 2 or 4 internal args",
                            ));
                        }
                    }
                    NaryOp::Subs => {
                        if py_args.len() != 3 {
                            return Err(PyValueError::new_err("Subs expects 3 internal args"));
                        }
                        let v_t = PyTuple::new(py, [py_args[1].clone_ref(py)])?;
                        let p_t = PyTuple::new(py, [py_args[2].clone_ref(py)])?;
                        sp.subs_cls
                            .call1((py_args[0].clone_ref(py), v_t, p_t))?
                            .unbind()
                    }
                    _ => {
                        let tuple = PyTuple::new(py, py_args)?;
                        let kwargs = PyDict::new(py);
                        kwargs.set_item("evaluate", evaluate)?;
                        match op {
                            NaryOp::Atan2 => sp.atan2_cls.call(tuple, Some(&kwargs))?.unbind(),
                            NaryOp::Min => sp.min_cls.call(tuple, Some(&kwargs))?.unbind(),
                            NaryOp::Max => sp.max_cls.call(tuple, Some(&kwargs))?.unbind(),
                            NaryOp::Derivative => sp.deriv_cls.call(tuple, Some(&kwargs))?.unbind(),
                            NaryOp::Order
                            | NaryOp::AccumBounds
                            | NaryOp::RootOf
                            | NaryOp::Integral
                            | NaryOp::Subs
                            | NaryOp::User(_) => unreachable!(),
                        }
                    }
                }
            }
            SnapNode::UserFn(name, args) => {
                let func_obj = sp.function_cls.call1((name,))?;
                let py_args: Vec<Py<PyAny>> = args
                    .iter()
                    .map(|&a| built[a as usize].as_ref().unwrap().clone_ref(py))
                    .collect();
                let tuple = PyTuple::new(py, py_args)?;
                func_obj.call1(tuple)?.unbind()
            }
        };
        built[idx] = Some(obj);
    }
    Ok(built[root as usize].take().unwrap())
}

pub(crate) enum PyAstNode {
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
    UserFn(String, Vec<u32>),
}

pub(crate) fn read_opt_bool(obj: &Bound<'_, PyAny>, attr: &str) -> PyResult<Option<bool>> {
    let val = obj.getattr(attr)?;
    if val.is_none() {
        Ok(None)
    } else {
        Ok(Some(val.extract::<bool>()?))
    }
}

pub(crate) fn capture_sympy_ir<'py>(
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
    } else if obj.is_instance(&sp.crootof_cls)? {
        let poly_obj = obj.getattr("poly")?;
        let poly_expr_obj = poly_obj.call_method0("as_expr")?;
        let gen_obj = poly_obj.getattr("gen")?;
        let idx_val: i64 = obj.getattr("index")?.extract()?;
        let p_id = capture_sympy_ir(&poly_expr_obj, sp, memo, out)?;
        let v_id = capture_sympy_ir(&gen_obj, sp, memo, out)?;
        let i_id = out.len() as u32;
        out.push(PyAstNode::SmallInt(idx_val));
        PyAstNode::NaryFn(NaryOp::RootOf, vec![p_id, v_id, i_id])
    } else if obj.is_instance(&sp.integral_cls)? {
        let mut cur_id = capture_sympy_ir(&obj.getattr("function")?, sp, memo, out)?;
        let limits_obj = obj.getattr("limits")?;
        let lim_items: Vec<Bound<'_, PyAny>> = limits_obj
            .try_iter()?
            .collect::<PyResult<Vec<_>>>()?;
        if lim_items.is_empty() {
            return Err(PyValueError::new_err("Integral has no limits"));
        }
        let mut last_node = None;
        for (i, lim) in lim_items.iter().enumerate() {
            let l_len = lim.len()?;
            let node = if l_len == 1 {
                let v_id = capture_sympy_ir(&lim.get_item(0)?, sp, memo, out)?;
                PyAstNode::NaryFn(NaryOp::Integral, vec![cur_id, v_id])
            } else if l_len == 3 {
                let v_id = capture_sympy_ir(&lim.get_item(0)?, sp, memo, out)?;
                let lo_id = capture_sympy_ir(&lim.get_item(1)?, sp, memo, out)?;
                let hi_id = capture_sympy_ir(&lim.get_item(2)?, sp, memo, out)?;
                PyAstNode::NaryFn(NaryOp::Integral, vec![cur_id, v_id, lo_id, hi_id])
            } else {
                return Err(PyValueError::new_err(
                    "Integral limit tuple must have length 1 or 3",
                ));
            };
            if i + 1 == lim_items.len() {
                last_node = Some(node);
            } else {
                let next_id = out.len() as u32;
                out.push(node);
                cur_id = next_id;
            }
        }
        last_node.unwrap()
    } else if obj.is_instance(&sp.subs_cls)? {
        let e_id = capture_sympy_ir(&obj.getattr("expr")?, sp, memo, out)?;
        let vars = obj.getattr("variables")?;
        let pts = obj.getattr("point")?;
        if vars.len()? != 1 || pts.len()? != 1 {
            return Err(PyValueError::new_err("Subs currently supports 1 variable"));
        }
        let v_id = capture_sympy_ir(&vars.get_item(0)?, sp, memo, out)?;
        let p_id = capture_sympy_ir(&pts.get_item(0)?, sp, memo, out)?;
        PyAstNode::NaryFn(NaryOp::Subs, vec![e_id, v_id, p_id])
    } else if obj.is_instance(&sp.applied_undef_cls)? {
        let fname: String = obj.getattr("func")?.getattr("__name__")?.extract()?;
        let mut args = Vec::new();
        for item in obj.getattr("args")?.try_iter()? {
            args.push(capture_sympy_ir(&item?, sp, memo, out)?);
        }
        PyAstNode::UserFn(fname, args)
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

pub(crate) fn lower_ir_into_arena(arena: &mut Arena, nodes: &[PyAstNode], root: u32) -> Result<ExprId, ArenaError> {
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
                    NaryOp::RootOf => {
                        let idx = num::as_i64(arena, mapped[2]).ok_or_else(|| {
                            ArenaError::InvalidArgument("CRootOf index must be an integer".into())
                        })?;
                        if idx < 0 {
                            return Err(ArenaError::InvalidArgument(
                                "CRootOf index must be non-negative".into(),
                            ));
                        }
                        arena.root_of(mapped[0], mapped[1], idx as u32)?
                    }
                    NaryOp::Integral => {
                        let lim = if mapped.len() == 4 {
                            Some((mapped[2], mapped[3]))
                        } else {
                            None
                        };
                        arena.integral(mapped[0], mapped[1], lim)?
                    }
                    NaryOp::Subs => arena.subs_node(mapped[0], mapped[1], mapped[2])?,
                    NaryOp::User(_) => return Err(ArenaError::InvalidArgument("unsupported user func".into())),
                }
            }
            PyAstNode::UserFn(name, args) => {
                let fid = arena.intern_func_name(name)?;
                let mapped: Vec<ExprId> = args.iter().map(|&i| ids[i as usize].unwrap()).collect();
                arena.apply_user_fn(fid, &mapped)?
            }
        };
        ids[idx] = Some(id);
    }
    Ok(ids[root as usize].unwrap())
}

