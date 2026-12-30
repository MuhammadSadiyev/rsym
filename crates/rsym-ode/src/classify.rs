//! ODE inspection, function auto-detection, derivative-to-symbol lowering,
//! linear coefficient extraction, and fresh integration constant generation.

use rsym_core::{Arena, AssumptionBits, ExprId, ExprNode, FuncId, NaryOp, num};
use rsym_integrate::expr_poly::{depends_on, is_zero_exact};
use rsym_polys::{expand, expr_cancel};
use rsym_solvers::eval::free_symbols;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::OdeError;

/// Auto-detects the unique applied 1-arg unknown function `y(x)` in `ode_expr`.
pub fn detect_func(arena: &Arena, ode_expr: ExprId) -> Result<(ExprId, FuncId, ExprId), OdeError> {
    let mut found: Option<(ExprId, FuncId, ExprId)> = None;
    let mut visited = FxHashSet::default();
    let mut stack = vec![ode_expr];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::NaryFn {
                op: NaryOp::User(fid),
                args,
            } => {
                let slice = arena.expr_args(args);
                if slice.len() == 1 && matches!(arena.node(slice[0]), ExprNode::Symbol(_)) {
                    if let Some((prev_id, _, _)) = found
                        && prev_id != id
                    {
                        return Err(OdeError::InvalidArgument(
                            "ODE contains multiple unknown functions; pass func= explicitly".into(),
                        ));
                    }
                    found = Some((id, fid, slice[0]));
                }
            }
            ExprNode::NaryFn { args, .. } => stack.extend_from_slice(arena.expr_args(args)),
            ExprNode::UnaryFn { arg, .. } => stack.push(arg),
            ExprNode::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
            }
            ExprNode::Add { terms, .. } => {
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::Mul { comm, noncomm, .. } => {
                for p in arena.pow_terms(comm) {
                    stack.push(p.base);
                    stack.push(p.exp);
                }
                stack.extend_from_slice(arena.expr_args(noncomm));
            }
            _ => {}
        }
    }
    found.ok_or_else(|| {
        OdeError::InvalidArgument("no applied unknown function y(x) found in ODE".into())
    })
}

/// Validates an explicit `func` argument `y(x)` and extracts `(func, fid, var)`.
pub fn unpack_func(arena: &Arena, func: ExprId) -> Result<(ExprId, FuncId, ExprId), OdeError> {
    if let ExprNode::NaryFn {
        op: NaryOp::User(fid),
        args,
    } = *arena.node(func)
    {
        let slice = arena.expr_args(args);
        if slice.len() == 1 && matches!(arena.node(slice[0]), ExprNode::Symbol(_)) {
            return Ok((func, fid, slice[0]));
        }
    }
    Err(OdeError::InvalidArgument(
        "func must be an applied single-variable function like y(x)".into(),
    ))
}

/// Replaces `y(x), y'(x), ..., y^(n)(x)` with algebraic placeholder symbols
/// `deriv_syms = [y_0, y_1, ..., y_n]` and returns `(alg_expr, order, deriv_syms)`.
pub fn lower_ode_derivs(
    arena: &mut Arena,
    ode_expr: ExprId,
    func: ExprId,
    var: ExprId,
) -> Result<(ExprId, usize, Vec<ExprId>), OdeError> {
    let mut max_order = 0usize;
    let mut visited = FxHashSet::default();
    let mut stack = vec![ode_expr];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::NaryFn {
                op: NaryOp::Derivative,
                args,
            } => {
                let slice = arena.expr_args(args);
                if slice.len() >= 2 && slice[0] == func && slice[1..].iter().all(|&v| v == var) {
                    max_order = max_order.max(slice.len() - 1);
                } else if slice.iter().any(|&a| a == func) {
                    return Err(OdeError::NotImplemented(
                        "partial or mixed derivatives are not supported in dsolve".into(),
                    ));
                }
            }
            ExprNode::NaryFn { args, .. } => stack.extend_from_slice(arena.expr_args(args)),
            ExprNode::UnaryFn { arg, .. } => stack.push(arg),
            ExprNode::Pow { base, exp } => {
                stack.push(base);
                stack.push(exp);
            }
            ExprNode::Add { terms, .. } => {
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::Mul { comm, noncomm, .. } => {
                for p in arena.pow_terms(comm) {
                    stack.push(p.base);
                    stack.push(p.exp);
                }
                stack.extend_from_slice(arena.expr_args(noncomm));
            }
            _ => {}
        }
    }

    let mut deriv_syms = Vec::with_capacity(max_order + 1);
    let mut map: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    for k in 0..=max_order {
        let sym = arena.intern_symbol(
            &format!("__rsym_ode_y{k}__"),
            AssumptionBits::default_symbol(),
        )?;
        deriv_syms.push(sym);
        let target = if k == 0 {
            func
        } else {
            let vars = vec![var; k];
            arena.derivative(func, &vars)?
        };
        map.insert(target, sym);
    }

    let alg = arena.xreplace(ode_expr, &map)?;
    Ok((alg, max_order, deriv_syms))
}

/// If `alg_ode == 0` is strictly linear in `deriv_syms = [y_0, ..., y_n]`, returns
/// `(coeffs [a_0, ..., a_n], rhs g(x))` such that `sum a_k(x)*y_k = g(x)`.
pub fn extract_linear_ode(
    arena: &mut Arena,
    alg_ode: ExprId,
    deriv_syms: &[ExprId],
) -> Result<Option<(Vec<ExprId>, ExprId)>, OdeError> {
    let n = deriv_syms.len();
    let zero = arena.intern_int(0)?;
    let ex = expand(arena, alg_ode).unwrap_or(alg_ode);

    let items: Vec<ExprId> = match *arena.node(ex) {
        ExprNode::Add { coeff, terms } => {
            let mut v = Vec::with_capacity(terms.len as usize + 1);
            if !num::is_exact_zero(arena, coeff) {
                v.push(coeff);
            }
            for t in arena.add_terms(terms).to_vec() {
                v.push(arena.mul(t.coeff, t.term)?);
            }
            v
        }
        _ => vec![ex],
    };

    let mut coeffs = vec![zero; n];
    let mut neg_rhs_parts: Vec<ExprId> = Vec::new();
    let contains_any_deriv = |arena: &Arena, e: ExprId| -> bool {
        deriv_syms.iter().any(|&s| depends_on(arena, e, s))
    };

    for item in items {
        if !contains_any_deriv(arena, item) {
            neg_rhs_parts.push(item);
            continue;
        }
        if let Some(pos) = deriv_syms.iter().position(|&s| s == item) {
            let one = arena.intern_int(1)?;
            coeffs[pos] = arena.add(coeffs[pos], one)?;
            continue;
        }
        if let ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } = *arena.node(item)
            && noncomm.is_empty()
        {
            let mut found_pos: Option<usize> = None;
            let mut c_parts = vec![coeff];
            let mut ok = true;
            for p in arena.pow_terms(comm).to_vec() {
                if let Some(pos) = deriv_syms.iter().position(|&s| s == p.base) {
                    if found_pos.is_some() || !num::is_exact_one(arena, p.exp) {
                        ok = false;
                        break;
                    }
                    found_pos = Some(pos);
                } else {
                    let fac = if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    };
                    if contains_any_deriv(arena, fac) {
                        ok = false;
                        break;
                    }
                    c_parts.push(fac);
                }
            }
            if ok && let Some(pos) = found_pos {
                let c = arena.mul_many(&c_parts)?;
                coeffs[pos] = arena.add(coeffs[pos], c)?;
                continue;
            }
        }
        return Ok(None);
    }

    for c in &mut coeffs {
        *c = expr_cancel(arena, *c).unwrap_or(*c);
    }
    let rhs = if neg_rhs_parts.is_empty() {
        zero
    } else {
        let s = arena.add_many(&neg_rhs_parts)?;
        let ns = arena.neg(s)?;
        expr_cancel(arena, ns).unwrap_or(ns)
    };
    if is_zero_exact(arena, coeffs[n - 1])? {
        return Ok(None);
    }
    Ok(Some((coeffs, rhs)))
}

/// Generates `count` fresh integration constants `C1, C2, ...` avoiding collisions with `expr`.
pub fn fresh_constants(
    arena: &mut Arena,
    expr: ExprId,
    count: usize,
) -> Result<Vec<ExprId>, OdeError> {
    let used_names: FxHashSet<String> = free_symbols(arena, expr)
        .into_iter()
        .filter_map(|id| match *arena.node(id) {
            ExprNode::Symbol(sid) => Some(arena.symbol_data(sid).name.to_string()),
            _ => None,
        })
        .collect();
    let mut out = Vec::with_capacity(count);
    let mut idx = 1usize;
    while out.len() < count {
        let name = format!("C{idx}");
        idx += 1;
        if !used_names.contains(&name) {
            out.push(arena.intern_symbol(&name, AssumptionBits::default_symbol())?);
        }
    }
    Ok(out)
}
