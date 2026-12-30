use std::sync::Arc;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyTuple};
use rsym_core::{ExprMeta, ExprNode};

use crate::Context;
use crate::ctx_state::*;
use crate::expr::{CompiledExpr, Expr};
use crate::matrix::Matrix;
use crate::poly::Poly;
use crate::sets::{Eq, PySetRepr, Set, alloc_set_and_gc};
#[pyfunction]
pub(crate) fn default_context() -> Context {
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
pub(crate) fn py_symbol(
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
pub(crate) fn symbols(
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
pub(crate) fn py_integer(value: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().int(value)
}
#[pyfunction]
#[pyo3(name = "Rational")]
pub(crate) fn py_rational(num: i64, den: i64) -> PyResult<Expr> {
    default_context().rat(num, den)
}
#[pyfunction]
#[pyo3(name = "Float")]
pub(crate) fn py_float(value: f64) -> PyResult<Expr> {
    default_context().float64(value)
}
#[pyfunction]
#[pyo3(signature = (src, symbols = None))]
pub(crate) fn parse(src: &str, symbols: Option<&Bound<'_, PyDict>>) -> PyResult<Expr> {
    default_context().parse(src, symbols)
}
#[pyfunction]
pub(crate) fn from_sympy(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().from_sympy(py, obj)
}

#[pyfunction]
pub(crate) fn sqrt(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().sqrt(arg)
}
#[pyfunction]
pub(crate) fn sin(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().sin(arg)
}
#[pyfunction]
pub(crate) fn cos(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().cos(arg)
}
#[pyfunction]
pub(crate) fn tan(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().tan(arg)
}
#[pyfunction]
pub(crate) fn exp(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().exp(arg)
}
#[pyfunction]
pub(crate) fn log(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().log(arg)
}
#[pyfunction]
#[pyo3(name = "Abs")]
pub(crate) fn py_abs(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().abs(arg)
}
#[pyfunction]
pub(crate) fn sinh(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().sinh(arg)
}
#[pyfunction]
pub(crate) fn cosh(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().cosh(arg)
}
#[pyfunction]
pub(crate) fn tanh(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().tanh(arg)
}
#[pyfunction]
pub(crate) fn asin(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().asin(arg)
}
#[pyfunction]
pub(crate) fn acos(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().acos(arg)
}
#[pyfunction]
pub(crate) fn atan(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().atan(arg)
}
#[pyfunction]
pub(crate) fn atan2(y: &Bound<'_, PyAny>, x: &Bound<'_, PyAny>) -> PyResult<Expr> {
    default_context().atan2(y, x)
}
#[pyfunction]
#[pyo3(name = "Min", signature = (*args))]
pub(crate) fn py_min(args: &Bound<'_, PyTuple>) -> PyResult<Expr> {
    default_context().min(args)
}
#[pyfunction]
#[pyo3(name = "Max", signature = (*args))]
pub(crate) fn py_max(args: &Bound<'_, PyTuple>) -> PyResult<Expr> {
    default_context().max(args)
}
#[pyfunction]
#[pyo3(name = "Derivative", signature = (expr, *vars))]
pub(crate) fn py_derivative(expr: &Bound<'_, PyAny>, vars: &Bound<'_, PyTuple>) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .derivative(expr, vars);
    }
    default_context().derivative(expr, vars)
}


#[pyfunction]
#[pyo3(name = "Subs")]
pub(crate) fn py_subs_node(expr: &Bound<'_, PyAny>, var: &Expr, point: &Bound<'_, PyAny>) -> PyResult<Expr> {
    Context {
        inner: Arc::clone(&var.ctx),
    }
    .subs_node(expr, var, point)
}

#[pyfunction]
pub(crate) fn doit(expr: &Expr) -> PyResult<Expr> {
    expr.doit()
}

#[pyfunction]
#[pyo3(signature = (ode, func = None, ics = None))]
pub(crate) fn dsolve(
    ode: &Bound<'_, PyAny>,
    func: Option<&Expr>,
    ics: Option<&Bound<'_, PyDict>>,
) -> PyResult<Eq> {
    if let Some(f) = func {
        return Context {
            inner: Arc::clone(&f.ctx),
        }
        .dsolve(ode, func, ics);
    }
    if let Ok(eq) = ode.cast::<Eq>() {
        return Context {
            inner: Arc::clone(&eq.borrow().ctx),
        }
        .dsolve(ode, func, ics);
    }
    if let Ok(e) = ode.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .dsolve(ode, func, ics);
    }
    default_context().dsolve(ode, func, ics)
}

#[pyfunction]
#[pyo3(signature = (ode, sol, func = None))]
pub(crate) fn checkodesol(
    ode: &Bound<'_, PyAny>,
    sol: &Bound<'_, PyAny>,
    func: Option<&Expr>,
) -> PyResult<bool> {
    if let Some(f) = func {
        return Context {
            inner: Arc::clone(&f.ctx),
        }
        .checkodesol(ode, sol, func);
    }
    if let Ok(eq) = ode.cast::<Eq>() {
        return Context {
            inner: Arc::clone(&eq.borrow().ctx),
        }
        .checkodesol(ode, sol, func);
    }
    if let Ok(e) = ode.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .checkodesol(ode, sol, func);
    }
    default_context().checkodesol(ode, sol, func)
}

#[pyfunction]
pub(crate) fn compile(expr: &Expr, vars: &Bound<'_, PyAny>) -> PyResult<CompiledExpr> {
    expr.compile(vars)
}
#[pyfunction]
pub(crate) fn gcd(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Expr> {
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
pub(crate) fn sqf_list(expr: &Expr) -> PyResult<(Expr, Vec<(Expr, u32)>)> {
    expr.sqf_list()
}
#[pyfunction]
pub(crate) fn factor_list(expr: &Expr) -> PyResult<(Expr, Vec<(Expr, u32)>)> {
    expr.factor_list()
}
#[pyfunction]
pub(crate) fn factor(expr: &Expr) -> PyResult<Expr> {
    expr.factor()
}
#[pyfunction]
pub(crate) fn lcm(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Expr> {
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
pub(crate) fn cancel(expr: &Expr) -> PyResult<Expr> {
    expr.cancel()
}
#[pyfunction]
pub(crate) fn together(expr: &Expr) -> PyResult<Expr> {
    expr.together()
}
#[pyfunction]
#[pyo3(signature = (expr, var = None))]
pub(crate) fn apart(expr: &Expr, var: Option<&Expr>) -> PyResult<Expr> {
    expr.apart(var)
}
#[pyfunction]
#[pyo3(signature = (polys, *gens, order = "grevlex", max_steps = rsym_polys::DEFAULT_GROEBNER_MAX_STEPS, max_basis = rsym_polys::DEFAULT_GROEBNER_MAX_BASIS, max_coeff_bits = None))]
pub(crate) fn groebner(
    polys: &Bound<'_, PyAny>,
    gens: &Bound<'_, PyTuple>,
    order: &str,
    max_steps: usize,
    max_basis: usize,
    max_coeff_bits: Option<usize>,
) -> PyResult<Vec<Py<PyAny>>> {
    let ctx = infer_ctx_from_seq_or_gens(polys, gens).unwrap_or_else(default_context);
    ctx.groebner(polys, gens, order, max_steps, max_basis, max_coeff_bits)
}
#[pyfunction]
#[pyo3(signature = (f, divisors, *gens, order = "grevlex"))]
pub(crate) fn reduced(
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

pub(crate) fn infer_ctx_from_seq_or_gens(seq: &Bound<'_, PyAny>, gens: &Bound<'_, PyTuple>) -> Option<Context> {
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
pub(crate) fn diff(expr: &Expr, var: &Bound<'_, PyAny>, n: usize) -> PyResult<Expr> {
    expr.diff(var, n)
}
#[pyfunction]
pub(crate) fn expand(expr: &Expr) -> PyResult<Expr> {
    expr.expand()
}
#[pyfunction]
#[pyo3(name = "Poly", signature = (expr, gens, domain = "ZZ", order = "grevlex"))]
pub(crate) fn py_poly(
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
pub(crate) fn zeros(rows: usize, cols: Option<usize>) -> PyResult<Matrix> {
    default_context().zeros(rows, cols)
}
#[pyfunction]
#[pyo3(signature = (rows, cols = None))]
pub(crate) fn ones(rows: usize, cols: Option<usize>) -> PyResult<Matrix> {
    default_context().ones(rows, cols)
}
#[pyfunction]
pub(crate) fn eye(n: usize) -> PyResult<Matrix> {
    default_context().eye(n)
}
#[pyfunction]
#[pyo3(signature = (*args))]
pub(crate) fn diag(args: &Bound<'_, PyTuple>) -> PyResult<Matrix> {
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
pub(crate) fn hessian(expr: &Expr, vars: &Bound<'_, PyAny>) -> PyResult<Matrix> {
    Context {
        inner: Arc::clone(&expr.ctx),
    }
    .hessian(expr, vars)
}
#[pyfunction]
pub(crate) fn sign(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(e) = arg.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .sign(arg);
    }
    default_context().sign(arg)
}
#[pyfunction]
pub(crate) fn cot(arg: &Bound<'_, PyAny>) -> PyResult<Expr> {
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
pub(crate) fn py_order(expr: &Bound<'_, PyAny>, args: &Bound<'_, PyTuple>) -> PyResult<Expr> {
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
pub(crate) fn py_accum_bounds(lo: &Bound<'_, PyAny>, hi: &Bound<'_, PyAny>) -> PyResult<Expr> {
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
pub(crate) fn series(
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
pub(crate) fn leadterm(expr: &Bound<'_, PyAny>, x: &Expr) -> PyResult<(Expr, Expr)> {
    Context {
        inner: Arc::clone(&x.ctx),
    }
    .leadterm(expr, x)
}
#[pyfunction]
#[pyo3(signature = (expr, x, z0, dir = "+"))]
pub(crate) fn limit(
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
#[pyo3(name = "Integral", signature = (expr, *limits))]
pub(crate) fn py_integral(expr: &Bound<'_, PyAny>, limits: &Bound<'_, PyTuple>) -> PyResult<Expr> {
    find_ctx_for_integral(expr, limits).integral(expr, limits)
}

#[pyfunction]
#[pyo3(signature = (expr, *limits, max_steps = None))]
pub(crate) fn integrate(
    expr: &Bound<'_, PyAny>,
    limits: &Bound<'_, PyTuple>,
    max_steps: Option<usize>,
) -> PyResult<Expr> {
    find_ctx_for_integral(expr, limits).integrate(expr, limits, max_steps)
}

#[pyfunction]
#[pyo3(signature = (expr, ratio = 1.7, max_steps = 256))]
pub(crate) fn simplify(expr: &Bound<'_, PyAny>, ratio: f64, max_steps: usize) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .simplify(expr, ratio, max_steps);
    }
    default_context().simplify(expr, ratio, max_steps)
}
#[pyfunction]
pub(crate) fn trigsimp(expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .trigsimp(expr);
    }
    default_context().trigsimp(expr)
}
#[pyfunction]
pub(crate) fn ratsimp(expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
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
pub(crate) fn powsimp(expr: &Bound<'_, PyAny>, combine: &str, force: bool) -> PyResult<Expr> {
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
pub(crate) fn powdenest(expr: &Bound<'_, PyAny>, force: bool) -> PyResult<Expr> {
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
pub(crate) fn logcombine(expr: &Bound<'_, PyAny>, force: bool) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .logcombine(expr, force);
    }
    default_context().logcombine(expr, force)
}
#[pyfunction]
pub(crate) fn radsimp(expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .radsimp(expr);
    }
    default_context().radsimp(expr)
}
#[pyfunction]
pub(crate) fn collect(expr: &Bound<'_, PyAny>, syms: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .collect(expr, syms);
    }
    default_context().collect(expr, syms)
}
#[pyfunction]
pub(crate) fn exptrigsimp(expr: &Bound<'_, PyAny>) -> PyResult<Expr> {
    if let Ok(e) = expr.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .exptrigsimp(expr);
    }
    default_context().exptrigsimp(expr)
}
#[pyfunction]
pub(crate) fn count_ops(expr: &Expr) -> usize {
    expr.count_ops()
}


#[pyfunction]
#[pyo3(name = "FiniteSet", signature = (*args))]
pub(crate) fn py_finite_set(args: &Bound<'_, PyTuple>) -> PyResult<Set> {
    if args.is_empty() {
        return Ok(Set {
            ctx: default_ctx_arc(),
            repr: PySetRepr::EmptySet,
        });
    }
    let ctx_arc = {
        let mut found = None;
        for a in args.iter() {
            if let Ok(e) = a.cast::<Expr>() {
                found = Some(Arc::clone(&e.borrow().ctx));
                break;
            }
        }
        found.unwrap_or_else(default_ctx_arc)
    };
    let ops: Vec<PyOperand> = args
        .iter()
        .map(|a| extract_py_operand(&ctx_arc, &a))
        .collect::<PyResult<_>>()?;
    let mut guard = ctx_arc.lock_state();
    let mut ids = Vec::with_capacity(ops.len());
    for op in ops {
        ids.push(intern_operand(&mut guard, op).map_err(map_arena_err)?);
    }
    let s = rsym_solvers::SymSet::finite(&guard.arena, ids);
    Ok(alloc_set_and_gc(&ctx_arc, &mut guard, s))
}

#[pyfunction]
#[pyo3(name = "Interval", signature = (start, end, left_open = false, right_open = false))]
pub(crate) fn py_interval(
    start: &Bound<'_, PyAny>,
    end: &Bound<'_, PyAny>,
    left_open: bool,
    right_open: bool,
) -> PyResult<Set> {
    let ctx_arc = if let Ok(e) = start.cast::<Expr>() {
        Arc::clone(&e.borrow().ctx)
    } else if let Ok(e) = end.cast::<Expr>() {
        Arc::clone(&e.borrow().ctx)
    } else {
        default_ctx_arc()
    };
    let s_op = extract_py_operand(&ctx_arc, start)?;
    let e_op = extract_py_operand(&ctx_arc, end)?;
    let mut guard = ctx_arc.lock_state();
    let sid = intern_operand(&mut guard, s_op).map_err(map_arena_err)?;
    let eid = intern_operand(&mut guard, e_op).map_err(map_arena_err)?;
    let s = rsym_solvers::SymSet::interval(&guard.arena, sid, eid, left_open, right_open);
    Ok(alloc_set_and_gc(&ctx_arc, &mut guard, s))
}

#[pyfunction]
#[pyo3(name = "Union", signature = (*sets))]
pub(crate) fn py_union(sets: &Bound<'_, PyTuple>) -> PyResult<Set> {
    let mut acc = Set {
        ctx: default_ctx_arc(),
        repr: PySetRepr::EmptySet,
    };
    for item in sets.iter() {
        let sr = item.cast::<Set>()?;
        acc = acc.union(&sr.borrow())?;
    }
    Ok(acc)
}

#[pyfunction]
#[pyo3(name = "Intersection", signature = (*sets))]
pub(crate) fn py_intersection(sets: &Bound<'_, PyTuple>) -> PyResult<Set> {
    if sets.is_empty() {
        return Ok(Set {
            ctx: default_ctx_arc(),
            repr: PySetRepr::Complexes,
        });
    }
    let first = sets.get_item(0)?;
    let fref = first.cast::<Set>()?.borrow();
    let mut acc = Set {
        ctx: Arc::clone(&fref.ctx),
        repr: PySetRepr::Complexes,
    };
    acc = acc.intersect(&fref)?;
    for item in sets.iter().skip(1) {
        let sr = item.cast::<Set>()?;
        acc = acc.intersect(&sr.borrow())?;
    }
    Ok(acc)
}

#[pyfunction]
#[pyo3(name = "Complement")]
pub(crate) fn py_complement(a: &Set, b: &Set) -> PyResult<Set> {
    a.complement(b)
}

#[pyfunction]
#[pyo3(name = "CRootOf", signature = (poly, index, var = None))]
pub(crate) fn py_crootof(poly: &Bound<'_, PyAny>, index: u32, var: Option<&Expr>) -> PyResult<Expr> {
    if let Some(v) = var {
        return Context {
            inner: Arc::clone(&v.ctx),
        }
        .crootof(poly, index, var);
    }
    if let Ok(e) = poly.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .crootof(poly, index, var);
    }
    default_context().crootof(poly, index, var)
}

#[pyfunction]
#[pyo3(signature = (system, *vars))]
pub(crate) fn linsolve(system: &Bound<'_, PyAny>, vars: &Bound<'_, PyTuple>) -> PyResult<Set> {
    if let Ok(first) = vars.get_item(0)
        && let Ok(e) = first.cast::<Expr>()
    {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .linsolve(system, vars);
    }
    default_context().linsolve(system, vars)
}

#[pyfunction]
#[pyo3(signature = (poly, var = None))]
pub(crate) fn roots(py: Python<'_>, poly: &Bound<'_, PyAny>, var: Option<&Expr>) -> PyResult<Py<PyDict>> {
    if let Some(v) = var {
        return Context {
            inner: Arc::clone(&v.ctx),
        }
        .roots(py, poly, var);
    }
    if let Ok(e) = poly.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .roots(py, poly, var);
    }
    if let Ok(eq) = poly.cast::<Eq>() {
        return Context {
            inner: Arc::clone(&eq.borrow().ctx),
        }
        .roots(py, poly, var);
    }
    default_context().roots(py, poly, var)
}

#[pyfunction]
#[pyo3(signature = (poly, var = None))]
pub(crate) fn real_roots(poly: &Bound<'_, PyAny>, var: Option<&Expr>) -> PyResult<Vec<Expr>> {
    if let Some(v) = var {
        return Context {
            inner: Arc::clone(&v.ctx),
        }
        .real_roots(poly, var);
    }
    if let Ok(e) = poly.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .real_roots(poly, var);
    }
    if let Ok(eq) = poly.cast::<Eq>() {
        return Context {
            inner: Arc::clone(&eq.borrow().ctx),
        }
        .real_roots(poly, var);
    }
    default_context().real_roots(poly, var)
}

#[pyfunction]
#[pyo3(signature = (expr_or_eq, var = None))]
pub(crate) fn solve(expr_or_eq: &Bound<'_, PyAny>, var: Option<&Expr>) -> PyResult<Vec<Expr>> {
    if let Some(v) = var {
        return Context {
            inner: Arc::clone(&v.ctx),
        }
        .solve(expr_or_eq, var);
    }
    if let Ok(e) = expr_or_eq.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .solve(expr_or_eq, var);
    }
    if let Ok(eq) = expr_or_eq.cast::<Eq>() {
        return Context {
            inner: Arc::clone(&eq.borrow().ctx),
        }
        .solve(expr_or_eq, var);
    }
    default_context().solve(expr_or_eq, var)
}

#[pyfunction]
#[pyo3(signature = (expr_or_eq, var = None, domain = None))]
pub(crate) fn solveset(
    expr_or_eq: &Bound<'_, PyAny>,
    var: Option<&Expr>,
    domain: Option<&Bound<'_, PyAny>>,
) -> PyResult<Set> {
    if let Some(v) = var {
        return Context {
            inner: Arc::clone(&v.ctx),
        }
        .solveset(expr_or_eq, var, domain);
    }
    if let Ok(e) = expr_or_eq.cast::<Expr>() {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .solveset(expr_or_eq, var, domain);
    }
    if let Ok(eq) = expr_or_eq.cast::<Eq>() {
        return Context {
            inner: Arc::clone(&eq.borrow().ctx),
        }
        .solveset(expr_or_eq, var, domain);
    }
    default_context().solveset(expr_or_eq, var, domain)
}

#[pyfunction]
#[pyo3(signature = (system, *vars, max_steps = rsym_polys::DEFAULT_GROEBNER_MAX_STEPS, max_basis = rsym_polys::DEFAULT_GROEBNER_MAX_BASIS, max_coeff_bits = None))]
pub(crate) fn nonlinsolve(
    system: &Bound<'_, PyAny>,
    vars: &Bound<'_, PyTuple>,
    max_steps: usize,
    max_basis: usize,
    max_coeff_bits: Option<usize>,
) -> PyResult<Set> {
    if let Ok(first) = vars.get_item(0)
        && let Ok(e) = first.cast::<Expr>()
    {
        return Context {
            inner: Arc::clone(&e.borrow().ctx),
        }
        .nonlinsolve(system, vars, max_steps, max_basis, max_coeff_bits);
    }
    default_context().nonlinsolve(system, vars, max_steps, max_basis, max_coeff_bits)
}

#[pyfunction]
pub(crate) fn expr_node_size() -> usize {
    std::mem::size_of::<ExprNode>()
}
#[pyfunction]
pub(crate) fn expr_meta_size() -> usize {
    std::mem::size_of::<ExprMeta>()
}
#[pyfunction]
pub(crate) fn build_target() -> &'static str {
    if cfg!(target_env = "msvc") {
        "msvc"
    } else if cfg!(all(target_env = "gnu", target_abi = "llvm")) {
        "gnullvm"
    } else if cfg!(target_env = "gnu") {
        "gnu"
    } else if cfg!(target_env = "musl") {
        "musl"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else {
        "other"
    }
}

