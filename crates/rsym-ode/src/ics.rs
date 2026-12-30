//! Initial & boundary value condition solver (`ics={y(0): 1, y'(0): 0, ...}`).

use rsym_core::{Arena, ExprId, ExprNode, FuncId, NaryOp};
use rsym_integrate::expr_poly::depends_on;
use rsym_polys::GroebnerConfig;
use rsym_simplify::{SimplifyConfig, simplify};
use rsym_solvers::eval::free_symbols;
use rsym_solvers::{SymSet, linsolve, nonlinsolve, solve};

use crate::error::OdeError;
use crate::verify::check_expr_zero;

/// Returns `true` if any reachable node is non-finite (`oo`, `-oo`, `zoo`, `nan`, or non-finite `f64`).
fn contains_nonfinite(arena: &Arena, root: ExprId) -> bool {
    let mut visited = rustc_hash::FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Const(c) if c.is_nonfinite() => return true,
            ExprNode::Float64(bits) if !f64::from_bits(bits).is_finite() => return true,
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
    false
}

/// Applies initial/boundary conditions `ics` (`[(cond_expr, val_expr), ...]`) to
/// `(sol_lhs, sol_rhs)` by solving for integration constants `consts = [C1, ..., Cn]`.
#[allow(clippy::too_many_arguments)]
pub fn apply_ics(
    arena: &mut Arena,
    sol_lhs: ExprId,
    sol_rhs: ExprId,
    func: ExprId,
    fid: FuncId,
    var: ExprId,
    consts: &[ExprId],
    ics: &[(ExprId, ExprId)],
) -> Result<(ExprId, ExprId), OdeError> {
    if ics.is_empty() {
        return Ok((sol_lhs, sol_rhs));
    }
    let active_consts: Vec<ExprId> = consts
        .iter()
        .copied()
        .filter(|&c| depends_on(arena, sol_lhs, c) || depends_on(arena, sol_rhs, c))
        .collect();
    if active_consts.is_empty() {
        return Ok((sol_lhs, sol_rhs));
    }

    let is_explicit = sol_lhs == func;
    let mut eqs = Vec::with_capacity(ics.len());
    let mut parsed_ics = Vec::with_capacity(ics.len());

    for &(cond, val) in ics {
        let (order, pt) = parse_ic_key(arena, cond, fid, var)?;
        parsed_ics.push((order, pt, val));
        if is_explicit {
            let mut d_sol = sol_rhs;
            for _ in 0..order {
                d_sol = arena.diff(d_sol, var)?;
            }
            let lhs_val = arena.subs(d_sol, &[(var, pt)], false)?;
            if contains_nonfinite(arena, lhs_val) {
                return Err(OdeError::InvalidArgument(
                    "initial condition evaluates at a singular/undefined point".into(),
                ));
            }
            eqs.push(arena.sub(lhs_val, val)?);
        } else if order == 0 {
            let phi = arena.sub(sol_lhs, sol_rhs)?;
            let sub1 = arena.subs(phi, &[(func, val)], false)?;
            let eval_pt = arena.subs(sub1, &[(var, pt)], false)?;
            if contains_nonfinite(arena, eval_pt) {
                return Err(OdeError::InvalidArgument(
                    "initial condition evaluates at a singular/undefined point".into(),
                ));
            }
            eqs.push(eval_pt);
        } else {
            return Err(OdeError::NotImplemented(
                "derivative IC on implicit ODE solution is not supported".into(),
            ));
        }
    }

    // Solve for constants: try `linsolve` -> `solve` (1 const) -> `nonlinsolve`.
    let mut sub_pairs: Vec<(ExprId, ExprId)> = Vec::new();
    if let Ok(SymSet::FiniteTupleSet(tuples)) = linsolve(arena, &eqs, &active_consts)
        && let Some(first) = tuples.first()
    {
        for (&c, &v) in active_consts.iter().zip(first.iter()) {
            sub_pairs.push((c, v));
        }
    } else if active_consts.len() == 1 && eqs.len() == 1 {
        let roots = solve(arena, eqs[0], active_consts[0])?;
        let Some(&v) = roots.first() else {
            return Err(OdeError::InvalidArgument(
                "initial condition has no solution for integration constant".into(),
            ));
        };
        sub_pairs.push((active_consts[0], v));
    } else if let Ok(SymSet::FiniteTupleSet(tuples)) =
        nonlinsolve(arena, &eqs, &active_consts, GroebnerConfig::default())
        && let Some(first) = tuples.first()
    {
        for (&c, &v) in active_consts.iter().zip(first.iter()) {
            sub_pairs.push((c, v));
        }
    } else {
        return Err(OdeError::InvalidArgument(
            "could not solve initial/boundary conditions for integration constants".into(),
        ));
    }

    let new_lhs = arena.subs(sol_lhs, &sub_pairs, true)?;
    let new_rhs = arena.subs(sol_rhs, &sub_pairs, true)?;
    let s_lhs = simplify(arena, new_lhs, SimplifyConfig::default()).unwrap_or(new_lhs);
    let s_rhs = simplify(arena, new_rhs, SimplifyConfig::default()).unwrap_or(new_rhs);

    // Post-verify EVERY initial/boundary condition against the substituted solution.
    // Prevents spurious solutions at singular points (e.g. `x*y' + y = 0, y(0) = 1`
    // where `C1*zoo - 1 = 0` must never produce `y(x) = 0`).
    for (order, pt, val) in parsed_ics {
        let residual = if s_lhs == func {
            let mut d_sol = s_rhs;
            for _ in 0..order {
                d_sol = arena.diff(d_sol, var)?;
            }
            let lhs_val = arena.subs(d_sol, &[(var, pt)], false)?;
            if contains_nonfinite(arena, lhs_val) {
                return Err(OdeError::InvalidArgument(
                    "solution does not satisfy initial/boundary condition".into(),
                ));
            }
            arena.sub(lhs_val, val)?
        } else {
            let phi = arena.sub(s_lhs, s_rhs)?;
            let sub1 = arena.subs(phi, &[(func, val)], false)?;
            let eval_pt = arena.subs(sub1, &[(var, pt)], false)?;
            if contains_nonfinite(arena, eval_pt) {
                return Err(OdeError::InvalidArgument(
                    "solution does not satisfy initial/boundary condition".into(),
                ));
            }
            eval_pt
        };
        if !check_expr_zero(arena, residual, var)? {
            return Err(OdeError::InvalidArgument(
                "solution does not satisfy initial/boundary condition".into(),
            ));
        }
    }

    Ok((s_lhs, s_rhs))
}

/// Parses an IC key:
/// - `y(x0)` -> `(0, x0)`
/// - `Subs(Derivative(y(x), x, ..., x), x, x0)` -> `(order, x0)`
fn parse_ic_key(
    arena: &Arena,
    cond: ExprId,
    fid: FuncId,
    var: ExprId,
) -> Result<(usize, ExprId), OdeError> {
    match *arena.node(cond) {
        ExprNode::NaryFn {
            op: NaryOp::User(cfid),
            args,
        } if cfid == fid => {
            let slice = arena.expr_args(args);
            if slice.len() == 1 {
                return Ok((0, slice[0]));
            }
        }
        ExprNode::NaryFn {
            op: NaryOp::Subs,
            args,
        } => {
            let slice = arena.expr_args(args);
            if slice.len() == 3
                && slice[1] == var
                && let ExprNode::NaryFn {
                    op: NaryOp::Derivative,
                    args: dargs,
                } = *arena.node(slice[0])
            {
                let dslice = arena.expr_args(dargs);
                if dslice.len() >= 2
                    && let ExprNode::NaryFn {
                        op: NaryOp::User(cfid),
                        args: fargs,
                    } = *arena.node(dslice[0])
                    && cfid == fid
                    && arena.expr_args(fargs) == [var]
                    && dslice[1..].iter().all(|&v| v == var)
                {
                    return Ok((dslice.len() - 1, slice[2]));
                }
            }
        }
        _ => {}
    }
    Err(OdeError::InvalidArgument(format!(
        "invalid initial condition key: {}",
        arena.display_expr(cond)
    )))
}

/// Collects all integration constant symbols `C1, C2, ...` appearing in `(lhs, rhs)`.
pub fn collect_const_syms(arena: &Arena, lhs: ExprId, rhs: ExprId) -> Vec<ExprId> {
    let mut out = Vec::new();
    for s in free_symbols(arena, lhs)
        .into_iter()
        .chain(free_symbols(arena, rhs))
    {
        if let ExprNode::Symbol(sid) = *arena.node(s) {
            let name = &arena.symbol_data(sid).name;
            if let Some(rest) = name.strip_prefix('C')
                && !rest.is_empty()
                && rest.chars().all(|c| c.is_ascii_digit())
                && !out.contains(&s)
            {
                out.push(s);
            }
        }
    }
    out
}
