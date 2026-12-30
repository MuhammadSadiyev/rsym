//! Discontinuity- & branch-cut-safe definite integration (`integrate(f, (x, a, b))`).
//!
//! NEVER blindly evaluates `F(b) - F(a)`. Instead:
//! 1. Finds interior poles, `log` zeros, even-root branch points, `tan(g(x))` jumps
//!    (e.g. Weierstrass `tan(x/2)` at `x = pi`!), and `Abs`/`Sign` kinks of BOTH `f` and `F`.
//! 2. Splits `[a, b]` at all sorted interior singular points.
//! 3. Aligns real-valued `c * log(u(x))` terms on negative subintervals (`log(-u(x))`,
//!    exact same derivative `u'/u`, zero spurious `I*pi`).
//! 4. Evaluates every subinterval endpoint via Phase 3B `rsym_calculus::limit(..., dir="+"/"-")`.

use std::cmp::Ordering;

use rsym_calculus::{LimitBudget, limit};
use rsym_core::{Arena, ExprId, ExprNode, MathConst, UnaryOp, num};
use rsym_polys::expr_together;
use rsym_simplify::{SimplifyConfig, simplify};
use rsym_solvers::eval::{cmp_real_expr, eval_complex_f64, free_symbols};
use rsym_solvers::{Domain, solve_in_domain};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::{IntegrateBudget, IntegrateError};
use crate::expr_poly::{depends_on, extract_linear, is_zero_exact, split_const_factor};

/// Evaluates definite integral `∫_lo^hi expr d(var)` with full discontinuity,
/// branch-cut, and improper-endpoint limit handling.
pub fn integrate_definite(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
    budget: IntegrateBudget,
) -> Result<ExprId, IntegrateError> {
    let zero = arena.intern_int(0)?;
    if lo == hi {
        return Ok(zero);
    }

    // Reversed bounds: `∫_a^b = -∫_b^a` when both endpoints are real constants with `a > b`.
    if let Some(Ordering::Greater) = cmp_real_expr(arena, lo, hi) {
        let rev = integrate_definite(arena, expr, var, hi, lo, budget)?;
        return Ok(arena.neg(rev)?);
    }

    // Check integrand == 0.
    if is_zero_exact(arena, expr)? {
        return Ok(zero);
    }

    // Find indefinite antiderivative `F`.
    let Some(ant) = crate::integrate_indefinite_core(arena, expr, var, budget)? else {
        return Ok(arena.integral(expr, var, Some((lo, hi)))?);
    };

    // Symbolic bounds check: allow direct evaluation only when guaranteed smooth.
    let lo_sym = has_symbolic_param(arena, lo);
    let hi_sym = has_symbolic_param(arena, hi);
    if lo_sym || hi_sym {
        if has_potential_singularity(arena, expr, var) || has_potential_singularity(arena, ant, var) {
            return Ok(arena.integral(expr, var, Some((lo, hi)))?);
        }
        let f_hi = arena.subs(ant, &[(var, hi)], false)?;
        let f_lo = arena.subs(ant, &[(var, lo)], false)?;
        let diff = arena.sub(f_hi, f_lo)?;
        return Ok(simplify(arena, diff, SimplifyConfig::default()).unwrap_or(diff));
    }

    // Collect ALL interior singular/discontinuity/branch-cut points strictly in `(lo, hi)`.
    let mut split_pts = collect_interior_singularities(arena, expr, ant, var, lo, hi)?;
    split_pts.sort_by(|&a, &b| cmp_real_expr(arena, a, b).unwrap_or_else(|| a.cmp(&b)));
    split_pts.dedup_by(|&mut a, &mut b| cmp_real_expr(arena, a, b) == Some(Ordering::Equal));

    let mut nodes = Vec::with_capacity(split_pts.len() + 2);
    nodes.push(lo);
    nodes.extend(split_pts);
    nodes.push(hi);

    let lim_budget = LimitBudget::default();
    let mut total = zero;

    for win in nodes.windows(2) {
        let a_i = win[0];
        let b_i = win[1];

        // Choose strictly interior real test point `mid` for real-log branch alignment.
        let ant_sub = if let Some(mid_v) = interior_sample_point(arena, a_i, b_i) {
            align_real_logs_on_interval(arena, expr, ant, var, mid_v)?
        } else {
            ant
        };

        let hi_dir = if is_pos_inf(arena, b_i) { "+" } else { "-" };
        let lo_dir = if is_neg_inf(arena, a_i) { "+" } else { "+" };

        let Ok(lim_hi) = limit(arena, ant_sub, var, b_i, hi_dir, lim_budget) else {
            return Ok(arena.integral(expr, var, Some((lo, hi)))?);
        };
        let Ok(lim_lo) = limit(arena, ant_sub, var, a_i, lo_dir, lim_budget) else {
            return Ok(arena.integral(expr, var, Some((lo, hi)))?);
        };

        if is_accum_bounds(arena, lim_hi) || is_accum_bounds(arena, lim_lo) {
            return Ok(arena.integral(expr, var, Some((lo, hi)))?);
        }

        let sub = arena.sub(lim_hi, lim_lo)?;
        if is_nan_or_zoo(arena, sub) {
            return Ok(arena.intern_const(MathConst::NaN)?);
        }
        total = arena.add(total, sub)?;
        if is_nan_or_zoo(arena, total) {
            return Ok(arena.intern_const(MathConst::NaN)?);
        }
    }

    if matches!(
        arena.node(total),
        ExprNode::Const(MathConst::Inf | MathConst::NegInf | MathConst::NaN | MathConst::Zoo)
    ) {
        return Ok(total);
    }
    Ok(simplify(arena, total, SimplifyConfig::default()).unwrap_or(total))
}

fn has_symbolic_param(arena: &Arena, expr: ExprId) -> bool {
    !free_symbols(arena, expr).is_empty()
}

fn is_pos_inf(arena: &Arena, expr: ExprId) -> bool {
    matches!(arena.node(expr), ExprNode::Const(MathConst::Inf))
}

fn is_neg_inf(arena: &Arena, expr: ExprId) -> bool {
    matches!(arena.node(expr), ExprNode::Const(MathConst::NegInf))
}

fn is_nan_or_zoo(arena: &Arena, expr: ExprId) -> bool {
    matches!(
        arena.node(expr),
        ExprNode::Const(MathConst::NaN | MathConst::Zoo)
    )
}

fn is_accum_bounds(arena: &Arena, expr: ExprId) -> bool {
    matches!(
        arena.node(expr),
        ExprNode::NaryFn {
            op: rsym_core::NaryOp::AccumBounds,
            ..
        }
    )
}

fn has_potential_singularity(arena: &Arena, root: ExprId, var: ExprId) -> bool {
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Pow { base, exp } => {
                if depends_on(arena, base, var) {
                    if num::is_negative_num(arena, exp) {
                        return true;
                    }
                    if let Some((_, d)) = num::as_small_rat(arena, exp)
                        && d % 2 == 0
                    {
                        return true;
                    }
                }
                stack.push(base);
                stack.push(exp);
            }
            ExprNode::UnaryFn { op, arg } => {
                if depends_on(arena, arg, var)
                    && matches!(
                        op,
                        UnaryOp::Log | UnaryOp::Tan | UnaryOp::Abs | UnaryOp::Sign
                    )
                {
                    return true;
                }
                stack.push(arg);
            }
            ExprNode::Add { terms, .. } => {
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::Mul { comm, .. } => {
                for p in arena.pow_terms(comm) {
                    if depends_on(arena, p.base, var) {
                        if num::is_negative_num(arena, p.exp) {
                            return true;
                        }
                        if let Some((_, d)) = num::as_small_rat(arena, p.exp)
                            && d % 2 == 0
                        {
                            return true;
                        }
                    }
                    stack.push(p.base);
                    stack.push(p.exp);
                }
            }
            _ => {}
        }
    }
    false
}

/// Scans BOTH `expr` and `ant` for every interior singularity/jump/branch point in `(lo, hi)`.
fn collect_interior_singularities(
    arena: &mut Arena,
    expr: ExprId,
    ant: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
) -> Result<Vec<ExprId>, IntegrateError> {
    let mut eq_targets: Vec<ExprId> = Vec::new();
    let mut tan_args: Vec<ExprId> = Vec::new();

    let expr_tog = expr_together(arena, expr).unwrap_or(expr);
    let ant_tog = expr_together(arena, ant).unwrap_or(ant);

    for root in [expr, expr_tog, ant, ant_tog] {
        let mut visited = FxHashSet::default();
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            match *arena.node(id) {
                ExprNode::Pow { base, exp } => {
                    if depends_on(arena, base, var)
                        && (num::is_negative_num(arena, exp)
                            || num::as_small_rat(arena, exp).is_some_and(|(_, d)| d % 2 == 0))
                    {
                        eq_targets.push(base);
                    }
                    stack.push(base);
                    stack.push(exp);
                }
                ExprNode::UnaryFn { op, arg } => {
                    if depends_on(arena, arg, var) {
                        match op {
                            UnaryOp::Log | UnaryOp::Abs | UnaryOp::Sign => eq_targets.push(arg),
                            UnaryOp::Tan => tan_args.push(arg),
                            _ => {}
                        }
                    }
                    stack.push(arg);
                }
                ExprNode::Add { terms, .. } => {
                    for t in arena.add_terms(terms) {
                        stack.push(t.term);
                    }
                }
                ExprNode::Mul { comm, .. } => {
                    for p in arena.pow_terms(comm) {
                        if depends_on(arena, p.base, var)
                            && (num::is_negative_num(arena, p.exp)
                                || num::as_small_rat(arena, p.exp).is_some_and(|(_, d)| d % 2 == 0))
                        {
                            eq_targets.push(p.base);
                        }
                        stack.push(p.base);
                        stack.push(p.exp);
                    }
                }
                _ => {}
            }
        }
    }

    let mut pts: Vec<ExprId> = Vec::new();
    let keep_if_interior = |arena: &Arena, r: ExprId, out: &mut Vec<ExprId>| {
        if cmp_real_expr(arena, lo, r) == Some(Ordering::Less)
            && cmp_real_expr(arena, r, hi) == Some(Ordering::Less)
        {
            out.push(r);
        }
    };

    // Solve zero-sets for denominators, logs, even roots, Abs, Sign.
    eq_targets.sort_unstable();
    eq_targets.dedup();
    for t in eq_targets {
        if let Ok(rs) = solve_in_domain(arena, t, var, Domain::Reals) {
            for r in rs {
                keep_if_interior(arena, r, &mut pts);
            }
        }
    }

    // Solve exact `tan(g(x))` poles: `g(x) = pi/2 + k*pi` inside `(lo, hi)`.
    tan_args.sort_unstable();
    tan_args.dedup();
    let empty = FxHashMap::default();
    let pi_e = arena.intern_const(MathConst::Pi)?;
    let pi_f = std::f64::consts::PI;

    for g in tan_args {
        if let Some((a, b)) = extract_linear(arena, g, var)? {
            // Finite interval exact enumeration of `k` in `((a*lo + b - pi/2)/pi, (a*hi + b - pi/2)/pi)`.
            let (Some(lo_z), Some(hi_z), Some(a_z), Some(b_z)) = (
                eval_complex_f64(arena, lo, &empty),
                eval_complex_f64(arena, hi, &empty),
                eval_complex_f64(arena, a, &empty),
                eval_complex_f64(arena, b, &empty),
            ) else {
                continue;
            };
            if !lo_z.0.is_finite() || !hi_z.0.is_finite() || a_z.0.abs() < 1e-14 {
                continue;
            }
            let k1 = (a_z.0 * lo_z.0 + b_z.0 - pi_f * 0.5) / pi_f;
            let k2 = (a_z.0 * hi_z.0 + b_z.0 - pi_f * 0.5) / pi_f;
            let k_lo = k1.min(k2).floor() as i64 - 1;
            let k_hi = k1.max(k2).ceil() as i64 + 1;
            if k_hi - k_lo > 64 {
                continue;
            }
            for k in k_lo..=k_hi {
                let half_odd = arena.intern_rat(2 * k + 1, 2)?;
                let rhs = arena.mul(half_odd, pi_e)?;
                let diff = arena.sub(rhs, b)?;
                let x_k = arena.div(diff, a)?;
                let x_k = simplify(arena, x_k, SimplifyConfig::default()).unwrap_or(x_k);
                keep_if_interior(arena, x_k, &mut pts);
            }
        } else {
            let cs = arena.unary_fn(UnaryOp::Cos, g)?;
            if let Ok(rs) = solve_in_domain(arena, cs, var, Domain::Reals) {
                for r in rs {
                    keep_if_interior(arena, r, &mut pts);
                }
            }
        }
    }

    Ok(pts)
}

/// Computes a strictly interior `f64` sample point inside `(a, b)`.
fn interior_sample_point(arena: &Arena, a: ExprId, b: ExprId) -> Option<f64> {
    let empty = FxHashMap::default();
    let a_inf = is_neg_inf(arena, a);
    let b_inf = is_pos_inf(arena, b);
    match (a_inf, b_inf) {
        (true, true) => Some(0.0),
        (true, false) => {
            let bv = eval_complex_f64(arena, b, &empty)?.0;
            Some(bv - 1.0)
        }
        (false, true) => {
            let av = eval_complex_f64(arena, a, &empty)?.0;
            Some(av + 1.0)
        }
        (false, false) => {
            let av = eval_complex_f64(arena, a, &empty)?.0;
            let bv = eval_complex_f64(arena, b, &empty)?.0;
            if av.is_finite() && bv.is_finite() {
                Some(0.5 * (av + bv))
            } else {
                None
            }
        }
    }
}

/// For real integrands on an interval containing `mid`, replaces any additive `c * log(u(x))`
/// (with `c` independent of `var`!) where `u(mid) < 0` with `c * log(-u(x))`.
/// Preserves the exact derivative `c * u'(x)/u(x)` while eliminating spurious `I*pi`!
fn align_real_logs_on_interval(
    arena: &mut Arena,
    expr: ExprId,
    ant: ExprId,
    var: ExprId,
    mid: f64,
) -> Result<ExprId, IntegrateError> {
    let mut env = FxHashMap::default();
    env.insert(var, (mid, 0.0));
    let Some(f_mid) = eval_complex_f64(arena, expr, &env) else {
        return Ok(ant);
    };
    if f_mid.1.abs() > 1e-10 {
        return Ok(ant);
    }

    let items: Vec<ExprId> = match *arena.node(ant) {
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
        _ => vec![ant],
    };

    let mut changed = false;
    let mut rebuilt = Vec::with_capacity(items.len());
    for item in items {
        let (c, core) = split_const_factor(arena, item, var)?;
        if let ExprNode::UnaryFn {
            op: UnaryOp::Log,
            arg,
        } = *arena.node(core)
            && depends_on(arena, arg, var)
            && let Some(u_mid) = eval_complex_f64(arena, arg, &env)
            && u_mid.1.abs() < 1e-10
            && u_mid.0 < -1e-12
        {
            let neg_u = arena.neg(arg)?;
            let lg = arena.unary_fn(UnaryOp::Log, neg_u)?;
            rebuilt.push(arena.mul(c, lg)?);
            changed = true;
            continue;
        }
        rebuilt.push(item);
    }
    if changed {
        Ok(arena.add_many(&rebuilt)?)
    } else {
        Ok(ant)
    }
}
