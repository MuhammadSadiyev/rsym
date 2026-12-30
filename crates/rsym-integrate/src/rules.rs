//! Systematic structural integration rules:
//! - Direct elementary & linear-argument `f(a*x + b)`
//! - General `u`-substitution (`f(g(x)) * g'(x)`)
//! - Trigonometric & hyperbolic powers (`sin^m * cos^n`, `tan^n`, product-to-sum,
//!   Weierstrass `t = tan((a*x + b)/2)`)
//! - Quadratic radicals (`1/sqrt(a^2 - x^2)`, `1/sqrt(x^2 ± a^2)`, `sqrt(a^2 - x^2)`, etc.)
//! - Cycle-guarded integration by parts (`x^n*sin/cos`, `exp(a*x)*sin/cos`, `x^n*atan/asin/acos`)

use rsym_core::{Arena, ExprId, ExprNode, UnaryOp, num};
use rsym_polys::{expand, expr_cancel};
use rsym_simplify::trigsimp;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::{IntegrateBudget, IntegrateError};
use crate::expr_poly::{
    depends_on, eval_poly_expr, extract_linear, is_zero_exact, make_sqrt, split_const_factor,
    try_expr_poly_in_var,
};
use crate::rational::try_integrate_rational;

/// Attempts direct elementary / linear-arg integration `f(a*x + b)` (very fast).
pub fn try_direct_rule(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<Option<ExprId>, IntegrateError> {
    let one = arena.intern_int(1)?;
    if !depends_on(arena, expr, var) {
        return Ok(Some(arena.mul(expr, var)?));
    }
    let (c, core) = split_const_factor(arena, expr, var)?;
    if core == var {
        let two = arena.intern_int(2)?;
        let x2 = arena.pow(var, two)?;
        let half_x2 = arena.div(x2, two)?;
        return Ok(Some(arena.mul(c, half_x2)?));
    }

    // Power rule: `(a*x + b)^p` for `p` independent of `var`
    if let ExprNode::Pow { base, exp } = *arena.node(core)
        && !depends_on(arena, exp, var)
        && let Some((a, _)) = extract_linear(arena, base, var)?
    {
        if num::is_exact_neg_one(arena, exp) {
            let lg = arena.unary_fn(UnaryOp::Log, base)?;
            let res = arena.div(lg, a)?;
            return Ok(Some(arena.mul(c, res)?));
        }
        let ep1 = arena.add(exp, one)?;
        if !is_zero_exact(arena, ep1)? {
            let bp = arena.pow(base, ep1)?;
            let den = arena.mul(a, ep1)?;
            let res = arena.div(bp, den)?;
            return Ok(Some(arena.mul(c, res)?));
        }
    }

    // Exponential with constant base: `base^(a*x + b)`
    if let ExprNode::Pow { base, exp } = *arena.node(core)
        && !depends_on(arena, base, var)
        && let Some((a, _)) = extract_linear(arena, exp, var)?
    {
        let lb = arena.unary_fn(UnaryOp::Log, base)?;
        let den = arena.mul(a, lb)?;
        let res = arena.div(core, den)?;
        return Ok(Some(arena.mul(c, res)?));
    }

    // `1/cos(a*x+b)^2 -> tan(a*x+b)/a`, `1/sin^2 -> -cot/a`, `1/cosh^2 -> tanh/a`, `1/sinh^2 -> -coth/a`
    if let ExprNode::Pow { base, exp } = *arena.node(core)
        && num::as_i64(arena, exp) == Some(-2)
        && let ExprNode::UnaryFn { op, arg } = *arena.node(base)
        && let Some((a, _)) = extract_linear(arena, arg, var)?
    {
        let ant = match op {
            UnaryOp::Cos => Some(arena.unary_fn(UnaryOp::Tan, arg)?),
            UnaryOp::Sin => {
                let cs = arena.unary_fn(UnaryOp::Cos, arg)?;
                let sn = arena.unary_fn(UnaryOp::Sin, arg)?;
                let q = arena.div(cs, sn)?;
                Some(arena.neg(q)?)
            }
            UnaryOp::Cosh => Some(arena.unary_fn(UnaryOp::Tanh, arg)?),
            UnaryOp::Sinh => {
                let cs = arena.unary_fn(UnaryOp::Cosh, arg)?;
                let sn = arena.unary_fn(UnaryOp::Sinh, arg)?;
                let q = arena.div(cs, sn)?;
                Some(arena.neg(q)?)
            }
            _ => None,
        };
        if let Some(a_expr) = ant {
            let q = arena.div(a_expr, a)?;
            return Ok(Some(arena.mul(c, q)?));
        }
    }

    // Direct unary functions `op(a*x + b)`
    if let ExprNode::UnaryFn { op, arg } = *arena.node(core)
        && let Some((a, _)) = extract_linear(arena, arg, var)?
    {
        let ant = match op {
            UnaryOp::Sin => {
                let cs = arena.unary_fn(UnaryOp::Cos, arg)?;
                Some(arena.neg(cs)?)
            }
            UnaryOp::Cos => Some(arena.unary_fn(UnaryOp::Sin, arg)?),
            UnaryOp::Tan => {
                let cs = arena.unary_fn(UnaryOp::Cos, arg)?;
                let lg = arena.unary_fn(UnaryOp::Log, cs)?;
                Some(arena.neg(lg)?)
            }
            UnaryOp::Exp => Some(core),
            UnaryOp::Log => {
                let u_log = arena.mul(arg, core)?;
                Some(arena.sub(u_log, arg)?)
            }
            UnaryOp::Sinh => Some(arena.unary_fn(UnaryOp::Cosh, arg)?),
            UnaryOp::Cosh => Some(arena.unary_fn(UnaryOp::Sinh, arg)?),
            UnaryOp::Tanh => {
                let ch = arena.unary_fn(UnaryOp::Cosh, arg)?;
                Some(arena.unary_fn(UnaryOp::Log, ch)?)
            }
            UnaryOp::Atan => {
                let two = arena.intern_int(2)?;
                let a2 = arena.pow(arg, two)?;
                let u2p1 = arena.add(a2, one)?;
                let half = arena.intern_rat(1, 2)?;
                let t1 = arena.mul(arg, core)?;
                let lg = arena.unary_fn(UnaryOp::Log, u2p1)?;
                let t2 = arena.mul(half, lg)?;
                Some(arena.sub(t1, t2)?)
            }
            UnaryOp::Asin => {
                let two = arena.intern_int(2)?;
                let a2 = arena.pow(arg, two)?;
                let om = arena.sub(one, a2)?;
                let s = make_sqrt(arena, om)?;
                let t1 = arena.mul(arg, core)?;
                Some(arena.add(t1, s)?)
            }
            UnaryOp::Acos => {
                let two = arena.intern_int(2)?;
                let a2 = arena.pow(arg, two)?;
                let om = arena.sub(one, a2)?;
                let s = make_sqrt(arena, om)?;
                let t1 = arena.mul(arg, core)?;
                Some(arena.sub(t1, s)?)
            }
            _ => None,
        };
        if let Some(a_expr) = ant {
            let q = arena.div(a_expr, a)?;
            return Ok(Some(arena.mul(c, q)?));
        }
    }

    Ok(None)
}

/// Attempts general `u`-substitution `f(g(x)) * g'(x)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn try_u_sub(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    depth: usize,
    budget: IntegrateBudget,
    seen: &mut FxHashSet<ExprId>,
    steps: &mut usize,
    recurse: fn(
        &mut Arena,
        ExprId,
        ExprId,
        usize,
        IntegrateBudget,
        &mut FxHashSet<ExprId>,
        &mut usize,
    ) -> Result<Option<ExprId>, IntegrateError>,
) -> Result<Option<ExprId>, IntegrateError> {
    if depth >= budget.max_depth {
        return Ok(None);
    }
    let mut cands: Vec<ExprId> = Vec::new();
    let mut visited = FxHashSet::default();
    let mut stack = vec![expr];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::UnaryFn { op, arg } if depends_on(arena, arg, var) => {
                if arg != var && !cands.contains(&arg) {
                    cands.push(arg);
                }
                if !matches!(op, UnaryOp::Abs | UnaryOp::Sign) && !cands.contains(&id) {
                    cands.push(id);
                }
                stack.push(arg);
            }
            ExprNode::Pow { base, exp } => {
                if depends_on(arena, base, var) && base != var && !cands.contains(&base) {
                    cands.push(base);
                }
                if depends_on(arena, exp, var) && exp != var && !cands.contains(&exp) {
                    cands.push(exp);
                }
                stack.push(base);
                stack.push(exp);
            }
            ExprNode::Add { terms, .. } => {
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::Mul { comm, .. } => {
                for p in arena.pow_terms(comm) {
                    stack.push(p.base);
                    stack.push(p.exp);
                }
            }
            _ => {}
        }
    }
    // Cap candidate count for DoS safety.
    cands.truncate(16);

    let t_sym = arena.intern_symbol(
        &format!("__rsym_usub_{depth}__"),
        rsym_core::AssumptionBits::default_symbol(),
    )?;
    let one = arena.intern_int(1)?;
    let two = arena.intern_int(2)?;

    for u in cands {
        let du = arena.diff(u, var)?;
        if is_zero_exact(arena, du)? {
            continue;
        }
        let q_raw = arena.div(expr, du)?;
        let q = expr_cancel(arena, q_raw).unwrap_or(q_raw);
        let mut q_sub = arena.subs(q, &[(u, t_sym)], false)?;

        // Pythagorean companion substitution when `u` is `sin(g)` or `cos(g)`.
        if depends_on(arena, q_sub, var)
            && let ExprNode::UnaryFn { op, arg } = *arena.node(u)
            && matches!(op, UnaryOp::Sin | UnaryOp::Cos)
        {
            let other = if op == UnaryOp::Sin {
                arena.unary_fn(UnaryOp::Cos, arg)?
            } else {
                arena.unary_fn(UnaryOp::Sin, arg)?
            };
            let other_sq = arena.pow(other, two)?;
            let t2 = arena.pow(t_sym, two)?;
            let repl = arena.sub(one, t2)?;
            let q_try = arena.subs(q_sub, &[(other_sq, repl)], false)?;
            q_sub = expr_cancel(arena, q_try).unwrap_or(q_try);
        }

        if !depends_on(arena, q_sub, var) {
            // Try direct/rational first, then bounded recursive integration.
            let ant_t = if let Some(r) = try_direct_rule(arena, q_sub, t_sym)? {
                Some(r)
            } else if let Some(r) = try_integrate_rational(arena, q_sub, t_sym)? {
                Some(r)
            } else if depth + 1 < budget.max_depth && q_sub != expr {
                recurse(arena, q_sub, t_sym, depth + 1, budget, seen, steps)?
            } else {
                None
            };
            if let Some(res_t) = ant_t {
                return Ok(Some(arena.subs(res_t, &[(t_sym, u)], false)?));
            }
        }
    }
    Ok(None)
}

/// Integrates trigonometric & hyperbolic powers, product-to-sum, and Weierstrass
/// `t = tan((a*x + b)/2)` for rational functions of `sin`, `cos`, `tan`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn try_trig_rules(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    depth: usize,
    budget: IntegrateBudget,
    seen: &mut FxHashSet<ExprId>,
    steps: &mut usize,
    recurse: fn(
        &mut Arena,
        ExprId,
        ExprId,
        usize,
        IntegrateBudget,
        &mut FxHashSet<ExprId>,
        &mut usize,
    ) -> Result<Option<ExprId>, IntegrateError>,
) -> Result<Option<ExprId>, IntegrateError> {
    if depth >= budget.max_depth {
        return Ok(None);
    }
    let (c, core) = split_const_factor(arena, expr, var)?;

    // 1. `sin(u)^m * cos(u)^n` (including `tan(u)^k` and `sin(u)^m` / `cos(u)^n`)
    if let Some((arg, m, n)) = extract_sin_cos_powers(arena, core, var)?
        && let Some((a, _)) = extract_linear(arena, arg, var)? {
            let res = integrate_sin_cos_pow(arena, arg, a, m, n, var)?;
            if let Some(r) = res {
                return Ok(Some(arena.mul(c, r)?));
            }
        }

    // 2. `tan(u)^k` for integer `k >= 2`
    if let ExprNode::Pow { base, exp } = *arena.node(core)
        && let Some(k) = num::as_i64(arena, exp)
        && (2..=20).contains(&k)
        && let ExprNode::UnaryFn {
            op: UnaryOp::Tan,
            arg,
        } = *arena.node(base)
        && let Some((a, _)) = extract_linear(arena, arg, var)?
    {
        let u_sym = arena.intern_symbol(
            "__rsym_tan_u__",
            rsym_core::AssumptionBits::default_symbol(),
        )?;
        let res = integrate_tan_pow(arena, u_sym, k as u32)?;
        let back = arena.subs(res, &[(u_sym, arg)], false)?;
        let q = arena.div(back, a)?;
        return Ok(Some(arena.mul(c, q)?));
    }

    // 3. Product-to-sum for `sin(a*x+b)*cos(c*x+d)` / `sin*sin` / `cos*cos`
    if let Some(pts_sum) = try_product_to_sum(arena, core, var)?
        && let Some(res) = recurse(arena, pts_sum, var, depth + 1, budget, seen, steps)? {
            return Ok(Some(arena.mul(c, res)?));
        }

    // 4. Hyperbolic rewrite to `exp(u)` -> rational in `t = exp(u)`!
    if let Some(u_arg) = detect_single_hyp_arg(arena, core, var)?
        && let Some((a, _)) = extract_linear(arena, u_arg, var)?
    {
        let t_sym = arena.intern_symbol(
            "__rsym_hyp_t__",
            rsym_core::AssumptionBits::default_symbol(),
        )?;
        let rewritten = rewrite_hyp_to_t(arena, core, u_arg, t_sym)?;
        let two = arena.intern_int(2)?;
        let one = arena.intern_int(1)?;
        let at = arena.mul(a, t_sym)?;
        let half_dt = arena.div(one, at)?;
        let _ = two;
        let integrand = arena.mul(rewritten, half_dt)?;
        let integrand = expr_cancel(arena, integrand).unwrap_or(integrand);
        if !depends_on(arena, integrand, var)
            && let Some(ant_t) = try_integrate_rational(arena, integrand, t_sym)?
        {
            let exp_u = arena.unary_fn(UnaryOp::Exp, u_arg)?;
            let back = arena.subs(ant_t, &[(t_sym, exp_u)], false)?;
            return Ok(Some(arena.mul(c, back)?));
        }
    }

    // 5. Weierstrass substitution `t = tan((a*x + b)/2)` for rational functions of
    //    `sin(a*x+b), cos(a*x+b), tan(a*x+b)` (handles `1/(2 + cos(x))` -> exact real `atan`!).
    if let Some(u_arg) = detect_single_trig_arg(arena, core, var)?
        && let Some((a, _)) = extract_linear(arena, u_arg, var)?
    {
        let t_sym = arena.intern_symbol(
            "__rsym_weier_t__",
            rsym_core::AssumptionBits::default_symbol(),
        )?;
        let one = arena.intern_int(1)?;
        let two = arena.intern_int(2)?;
        let t2 = arena.pow(t_sym, two)?;
        let op_t2 = arena.add(one, t2)?;
        let om_t2 = arena.sub(one, t2)?;
        let sin_u = arena.unary_fn(UnaryOp::Sin, u_arg)?;
        let cos_u = arena.unary_fn(UnaryOp::Cos, u_arg)?;
        let tan_u = arena.unary_fn(UnaryOp::Tan, u_arg)?;
        let two_t = arena.mul(two, t_sym)?;
        let sin_sub = arena.div(two_t, op_t2)?;
        let cos_sub = arena.div(om_t2, op_t2)?;
        let tan_sub = arena.div(two_t, om_t2)?;

        let mut map = FxHashMap::default();
        map.insert(sin_u, sin_sub);
        map.insert(cos_u, cos_sub);
        map.insert(tan_u, tan_sub);
        let replaced = arena.xreplace(core, &map)?;
        let a_op = arena.mul(a, op_t2)?;
        let dt_fac = arena.div(two, a_op)?;
        let integrand = arena.mul(replaced, dt_fac)?;
        let integrand = expr_cancel(arena, integrand).unwrap_or(integrand);
        if !depends_on(arena, integrand, var)
            && let Some(ant_t) = try_integrate_rational(arena, integrand, t_sym)?
        {
            let half_u = arena.div(u_arg, two)?;
            let tan_half = arena.unary_fn(UnaryOp::Tan, half_u)?;
            let back = arena.subs(ant_t, &[(t_sym, tan_half)], false)?;
            return Ok(Some(arena.mul(c, back)?));
        }
    }

    Ok(None)
}

fn extract_sin_cos_powers(
    arena: &Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<Option<(ExprId, i64, i64)>, IntegrateError> {
    let mut arg: Option<ExprId> = None;
    let mut m: i64 = 0;
    let mut n: i64 = 0;

    let mut accept = |base: ExprId, exp_i: i64| -> bool {
        if let ExprNode::UnaryFn { op, arg: a } = *arena.node(base)
            && depends_on(arena, a, var)
        {
            if arg.is_some_and(|prev| prev != a) {
                return false;
            }
            match op {
                UnaryOp::Sin => {
                    arg = Some(a);
                    m += exp_i;
                    true
                }
                UnaryOp::Cos => {
                    arg = Some(a);
                    n += exp_i;
                    true
                }
                _ => false,
            }
        } else {
            false
        }
    };

    match *arena.node(expr) {
        ExprNode::UnaryFn { .. } => {
            if !accept(expr, 1) {
                return Ok(None);
            }
        }
        ExprNode::Pow { base, exp } => {
            let Some(k) = num::as_i64(arena, exp) else {
                return Ok(None);
            };
            if k.abs() > 20 || !accept(base, k) {
                return Ok(None);
            }
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } if noncomm.is_empty() && !depends_on(arena, coeff, var) => {
            for p in arena.pow_terms(comm) {
                let Some(k) = num::as_i64(arena, p.exp) else {
                    return Ok(None);
                };
                if k.abs() > 20 || !accept(p.base, k) {
                    return Ok(None);
                }
            }
        }
        _ => return Ok(None),
    }

    Ok(arg.map(|a| (a, m, n)))
}

fn integrate_sin_cos_pow(
    arena: &mut Arena,
    arg: ExprId,
    a: ExprId,
    m: i64,
    n: i64,
    var: ExprId,
) -> Result<Option<ExprId>, IntegrateError> {
    let one = arena.intern_int(1)?;
    let two = arena.intern_int(2)?;
    let t_sym = arena.intern_symbol(
        "__rsym_sc_t__",
        rsym_core::AssumptionBits::default_symbol(),
    )?;

    // Odd positive power of sin: `u = cos(arg)`, `du = -a*sin(arg) dx`.
    if m > 0 && m % 2 == 1 {
        let k = (m - 1) / 2;
        let t2 = arena.pow(t_sym, two)?;
        let om_t2 = arena.sub(one, t2)?;
        let n_id = arena.intern_int(n)?;
        let t_n = arena.pow(t_sym, n_id)?;
        let k_id = arena.intern_int(k)?;
        let om_k = arena.pow(om_t2, k_id)?;
        let poly = arena.mul(om_k, t_n)?;
        let exp_poly = expand(arena, poly)?;
        if let Some(ant_t) = try_integrate_rational(arena, exp_poly, t_sym)? {
            let cs = arena.unary_fn(UnaryOp::Cos, arg)?;
            let back = arena.subs(ant_t, &[(t_sym, cs)], false)?;
            let nb = arena.neg(back)?;
            return Ok(Some(arena.div(nb, a)?));
        }
    }

    // Odd positive power of cos: `u = sin(arg)`, `du = a*cos(arg) dx`.
    if n > 0 && n % 2 == 1 {
        let k = (n - 1) / 2;
        let t2 = arena.pow(t_sym, two)?;
        let om_t2 = arena.sub(one, t2)?;
        let m_id = arena.intern_int(m)?;
        let t_m = arena.pow(t_sym, m_id)?;
        let k_id = arena.intern_int(k)?;
        let om_k = arena.pow(om_t2, k_id)?;
        let poly = arena.mul(om_k, t_m)?;
        let exp_poly = expand(arena, poly)?;
        if let Some(ant_t) = try_integrate_rational(arena, exp_poly, t_sym)? {
            let sn = arena.unary_fn(UnaryOp::Sin, arg)?;
            let back = arena.subs(ant_t, &[(t_sym, sn)], false)?;
            return Ok(Some(arena.div(back, a)?));
        }
    }

    // Both even and non-negative: half-angle power reduction!
    if m >= 0 && n >= 0 && m % 2 == 0 && n % 2 == 0 {
        let half = arena.intern_rat(1, 2)?;
        let two_arg = arena.mul(two, arg)?;
        let cos_2 = arena.unary_fn(UnaryOp::Cos, two_arg)?;
        let om_c = arena.sub(one, cos_2)?;
        let op_c = arena.add(one, cos_2)?;
        let sin2 = arena.mul(half, om_c)?;
        let cos2 = arena.mul(half, op_c)?;
        let f1 = if m == 0 {
            one
        } else {
            let mh = arena.intern_int(m / 2)?;
            arena.pow(sin2, mh)?
        };
        let f2 = if n == 0 {
            one
        } else {
            let nh = arena.intern_int(n / 2)?;
            arena.pow(cos2, nh)?
        };
        let prod = arena.mul(f1, f2)?;
        let reduced = expand(arena, prod)?;
        // Integrate term-by-term recursively (strictly smaller total power!).
        let items: Vec<ExprId> = match *arena.node(reduced) {
            ExprNode::Add { coeff, terms } => {
                let mut v = Vec::new();
                if !num::is_exact_zero(arena, coeff) {
                    v.push(coeff);
                }
                for t in arena.add_terms(terms).to_vec() {
                    v.push(arena.mul(t.coeff, t.term)?);
                }
                v
            }
            _ => vec![reduced],
        };
        let mut out = Vec::with_capacity(items.len());
        for it in items {
            let (ci, core_i) = split_const_factor(arena, it, var)?;
            if core_i == one {
                out.push(arena.mul(ci, var)?);
                continue;
            }
            if let Some((arg_i, mi, ni)) = extract_sin_cos_powers(arena, core_i, var)? {
                let Some((ai, _)) = extract_linear(arena, arg_i, var)? else {
                    return Ok(None);
                };
                if let Some(sub) = integrate_sin_cos_pow(arena, arg_i, ai, mi, ni, var)? {
                    out.push(arena.mul(ci, sub)?);
                } else {
                    return Ok(None);
                }
            } else {
                return Ok(None);
            }
        }
        return Ok(Some(arena.add_many(&out)?));
    }

    Ok(None)
}

fn integrate_tan_pow(arena: &mut Arena, u: ExprId, k: u32) -> Result<ExprId, IntegrateError> {
    if k == 0 {
        return Ok(u);
    }
    let tan_u = arena.unary_fn(UnaryOp::Tan, u)?;
    if k == 1 {
        let cs = arena.unary_fn(UnaryOp::Cos, u)?;
        let lg = arena.unary_fn(UnaryOp::Log, cs)?;
        return Ok(arena.neg(lg)?);
    }
    let km1 = arena.intern_int((k - 1) as i64)?;
    let tp = arena.pow(tan_u, km1)?;
    let term = arena.div(tp, km1)?;
    let rest = integrate_tan_pow(arena, u, k - 2)?;
    Ok(arena.sub(term, rest)?)
}

fn try_product_to_sum(
    arena: &mut Arena,
    core: ExprId,
    var: ExprId,
) -> Result<Option<ExprId>, IntegrateError> {
    let ExprNode::Mul {
        coeff,
        comm,
        noncomm,
    } = *arena.node(core)
    else {
        return Ok(None);
    };
    if !noncomm.is_empty() {
        return Ok(None);
    }
    let pts = arena.pow_terms(comm).to_vec();
    if pts.len() != 2 || !num::is_exact_one(arena, pts[0].exp) || !num::is_exact_one(arena, pts[1].exp)
    {
        return Ok(None);
    }
    let (ExprNode::UnaryFn { op: op1, arg: a1 }, ExprNode::UnaryFn { op: op2, arg: a2 }) =
        (*arena.node(pts[0].base), *arena.node(pts[1].base))
    else {
        return Ok(None);
    };
    if !depends_on(arena, a1, var) || !depends_on(arena, a2, var) || a1 == a2 {
        return Ok(None);
    }
    let half = arena.intern_rat(1, 2)?;
    let sum = arena.add(a1, a2)?;
    let diff = arena.sub(a1, a2)?;
    let expr_out = match (op1, op2) {
        (UnaryOp::Sin, UnaryOp::Cos) => {
            let s1 = arena.unary_fn(UnaryOp::Sin, sum)?;
            let s2 = arena.unary_fn(UnaryOp::Sin, diff)?;
            let sd = arena.add(s1, s2)?;
            arena.mul(half, sd)?
        }
        (UnaryOp::Cos, UnaryOp::Sin) => {
            let s1 = arena.unary_fn(UnaryOp::Sin, sum)?;
            let s2 = arena.unary_fn(UnaryOp::Sin, diff)?;
            let sd = arena.sub(s1, s2)?;
            arena.mul(half, sd)?
        }
        (UnaryOp::Cos, UnaryOp::Cos) => {
            let c1 = arena.unary_fn(UnaryOp::Cos, sum)?;
            let c2 = arena.unary_fn(UnaryOp::Cos, diff)?;
            let sd = arena.add(c1, c2)?;
            arena.mul(half, sd)?
        }
        (UnaryOp::Sin, UnaryOp::Sin) => {
            let c1 = arena.unary_fn(UnaryOp::Cos, diff)?;
            let c2 = arena.unary_fn(UnaryOp::Cos, sum)?;
            let sd = arena.sub(c1, c2)?;
            arena.mul(half, sd)?
        }
        _ => return Ok(None),
    };
    Ok(Some(arena.mul(coeff, expr_out)?))
}

fn detect_single_hyp_arg(
    arena: &Arena,
    root: ExprId,
    var: ExprId,
) -> Result<Option<ExprId>, IntegrateError> {
    let mut found: Option<ExprId> = None;
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::UnaryFn {
                op: UnaryOp::Sinh | UnaryOp::Cosh | UnaryOp::Tanh,
                arg,
            } => {
                if !depends_on(arena, arg, var) {
                    continue;
                }
                if let Some(prev) = found
                    && prev != arg
                {
                    return Ok(None);
                }
                found = Some(arg);
            }
            ExprNode::UnaryFn { .. } => return Ok(None),
            ExprNode::Pow { base, exp } => {
                if num::as_i64(arena, exp).is_none() {
                    return Ok(None);
                }
                stack.push(base);
            }
            ExprNode::Add { terms, .. } => {
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::Mul { comm, .. } => {
                for p in arena.pow_terms(comm) {
                    if depends_on(arena, p.base, var) && num::as_i64(arena, p.exp).is_none() {
                        return Ok(None);
                    }
                    stack.push(p.base);
                }
            }
            ExprNode::Symbol(_) if id == var => return Ok(None),
            _ => {}
        }
    }
    Ok(found)
}

fn rewrite_hyp_to_t(
    arena: &mut Arena,
    root: ExprId,
    u_arg: ExprId,
    t_sym: ExprId,
) -> Result<ExprId, IntegrateError> {
    let one = arena.intern_int(1)?;
    let two = arena.intern_int(2)?;
    let neg_one = arena.intern_int(-1)?;
    let t_inv = arena.pow(t_sym, neg_one)?;
    let sinh_u = arena.unary_fn(UnaryOp::Sinh, u_arg)?;
    let cosh_u = arena.unary_fn(UnaryOp::Cosh, u_arg)?;
    let tanh_u = arena.unary_fn(UnaryOp::Tanh, u_arg)?;
    let t2 = arena.pow(t_sym, two)?;
    let mut map = FxHashMap::default();
    let tm = arena.sub(t_sym, t_inv)?;
    let tp = arena.add(t_sym, t_inv)?;
    let t2m = arena.sub(t2, one)?;
    let t2p = arena.add(t2, one)?;
    map.insert(sinh_u, arena.div(tm, two)?);
    map.insert(cosh_u, arena.div(tp, two)?);
    map.insert(tanh_u, arena.div(t2m, t2p)?);
    Ok(arena.xreplace(root, &map)?)
}

fn detect_single_trig_arg(
    arena: &Arena,
    root: ExprId,
    var: ExprId,
) -> Result<Option<ExprId>, IntegrateError> {
    let mut found: Option<ExprId> = None;
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::UnaryFn {
                op: UnaryOp::Sin | UnaryOp::Cos | UnaryOp::Tan,
                arg,
            } => {
                if !depends_on(arena, arg, var) {
                    continue;
                }
                if let Some(prev) = found
                    && prev != arg
                {
                    return Ok(None);
                }
                found = Some(arg);
            }
            ExprNode::UnaryFn { .. } => return Ok(None),
            ExprNode::Pow { base, exp } => {
                if depends_on(arena, base, var) && num::as_i64(arena, exp).is_none() {
                    return Ok(None);
                }
                stack.push(base);
            }
            ExprNode::Add { terms, .. } => {
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::Mul { comm, .. } => {
                for p in arena.pow_terms(comm) {
                    if depends_on(arena, p.base, var) && num::as_i64(arena, p.exp).is_none() {
                        return Ok(None);
                    }
                    stack.push(p.base);
                }
            }
            ExprNode::Symbol(_) if id == var => return Ok(None),
            _ => {}
        }
    }
    Ok(found)
}

/// Integrates quadratic radical forms:
/// - `1 / sqrt(a*x^2 + b*x + c)`
/// - `sqrt(a*x^2 + b*x + c)`
pub fn try_quadratic_radical(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<Option<ExprId>, IntegrateError> {
    let (c, core) = split_const_factor(arena, expr, var)?;
    let ExprNode::Pow { base, exp } = *arena.node(core) else {
        return Ok(None);
    };
    let Some((num_e, den_e)) = num::as_small_rat(arena, exp) else {
        return Ok(None);
    };
    if den_e != 2 || (num_e != 1 && num_e != -1) {
        return Ok(None);
    }
    let Some(poly) = try_expr_poly_in_var(arena, base, var)? else {
        return Ok(None);
    };
    if poly.len() != 3 {
        return Ok(None);
    }
    let qa = poly[2];
    let qb = poly[1];
    let qc = poly[0];
    let one = arena.intern_int(1)?;
    let two = arena.intern_int(2)?;
    let four = arena.intern_int(4)?;
    // Complete square: `qa * ((x + qb/(2*qa))^2 + k)` with `k = qc/qa - (qb/(2*qa))^2`.
    let two_a = arena.mul(two, qa)?;
    let shift = arena.div(qb, two_a)?;
    let u = arena.add(var, shift)?;
    let qc_qa = arena.div(qc, qa)?;
    let sh2 = arena.pow(shift, two)?;
    let k_raw = arena.sub(qc_qa, sh2)?;
    let k = expr_cancel(arena, k_raw).unwrap_or(k_raw);
    let _ = four;

    // Check sign of `qa` when constant.
    let qa_neg = is_const_negative(arena, qa);
    let s_orig = make_sqrt(arena, base)?;

    if num_e == -1 {
        // `1 / sqrt(qa * (u^2 + k))`
        if qa_neg {
            let neg_a = arena.neg(qa)?;
            let r2 = arena.neg(k)?;
            let r = simplify_rad_const(arena, r2)?;
            let ur = arena.div(u, r)?;
            let asin_e = arena.unary_fn(UnaryOp::Asin, ur)?;
            let sq_na = make_sqrt(arena, neg_a)?;
            let pref = arena.div(one, sq_na)?;
            return Ok(Some(arena.mul_many(&[c, pref, asin_e])?));
        } else {
            let sq_a = make_sqrt(arena, qa)?;
            let pref = arena.div(one, sq_a)?;
            let u2 = arena.pow(u, two)?;
            let u2pk = arena.add(u2, k)?;
            let sq_u = make_sqrt(arena, u2pk)?;
            let lg_arg = arena.add(u, sq_u)?;
            let lg = arena.unary_fn(UnaryOp::Log, lg_arg)?;
            return Ok(Some(arena.mul_many(&[c, pref, lg])?));
        }
    }

    // `num_e == 1`: `sqrt(qa * (u^2 + k))`
    let half = arena.intern_rat(1, 2)?;
    if qa_neg {
        let neg_a = arena.neg(qa)?;
        let r2 = arena.neg(k)?;
        let r = simplify_rad_const(arena, r2)?;
        let sqrt_na = make_sqrt(arena, neg_a)?;
        let ur = arena.div(u, r)?;
        let asin_e = arena.unary_fn(UnaryOp::Asin, ur)?;
        let t1 = arena.mul_many(&[half, u, s_orig])?;
        let t2 = arena.mul_many(&[half, sqrt_na, r2, asin_e])?;
        let sum = arena.add(t1, t2)?;
        Ok(Some(arena.mul(c, sum)?))
    } else {
        let sqrt_a = make_sqrt(arena, qa)?;
        let u2 = arena.pow(u, two)?;
        let u2pk = arena.add(u2, k)?;
        let sq_u = make_sqrt(arena, u2pk)?;
        let lg_arg = arena.add(u, sq_u)?;
        let lg = arena.unary_fn(UnaryOp::Log, lg_arg)?;
        let t1 = arena.mul_many(&[half, u, s_orig])?;
        let t2 = arena.mul_many(&[half, sqrt_a, k, lg])?;
        let sum = arena.add(t1, t2)?;
        Ok(Some(arena.mul(c, sum)?))
    }
}

fn is_const_negative(arena: &Arena, expr: ExprId) -> bool {
    let empty = FxHashMap::default();
    if let Some(z) = rsym_solvers::eval::eval_complex_f64(arena, expr, &empty) {
        return z.1.abs() < 1e-12 && z.0 < -1e-12;
    }
    false
}

fn simplify_rad_const(arena: &mut Arena, expr: ExprId) -> Result<ExprId, IntegrateError> {
    if let ExprNode::Pow { base, exp } = *arena.node(expr)
        && num::as_i64(arena, exp) == Some(2)
    {
        return Ok(base);
    }
    make_sqrt(arena, expr)
}

/// Cycle-guarded integration by parts:
/// - Tabular IBP for `P(x) * sin/cos/sinh/cosh(a*x + b)`
/// - Cyclic IBP for `P(x) * exp(a*x + b) * sin/cos(c*x + d)`
/// - LIATE IBP for `P(x) * {log(Q(x)), atan(a*x+b), asin(a*x+b), acos(a*x+b)}`
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn try_ibp(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    depth: usize,
    budget: IntegrateBudget,
    seen: &mut FxHashSet<ExprId>,
    steps: &mut usize,
    recurse: fn(
        &mut Arena,
        ExprId,
        ExprId,
        usize,
        IntegrateBudget,
        &mut FxHashSet<ExprId>,
        &mut usize,
    ) -> Result<Option<ExprId>, IntegrateError>,
) -> Result<Option<ExprId>, IntegrateError> {
    if depth >= budget.max_depth {
        return Ok(None);
    }
    let (c, core) = split_const_factor(arena, expr, var)?;
    let ExprNode::Mul {
        coeff,
        comm,
        noncomm,
    } = *arena.node(core)
    else {
        return Ok(None);
    };
    if !noncomm.is_empty() {
        return Ok(None);
    }
    let pts = arena.pow_terms(comm).to_vec();

    // 1. Cyclic IBP: `P(x) * exp(a*x + b) * sin/cos(c*x + d)`
    if let Some((poly_e, exp_arg, trig_op, trig_arg)) = extract_poly_exp_trig(arena, core, var)?
        && let Some((a, _)) = extract_linear(arena, exp_arg, var)?
        && let Some((w, _)) = extract_linear(arena, trig_arg, var)?
        && let Some(p_c) = try_expr_poly_in_var(arena, poly_e, var)?
        && p_c.len() <= 10
        && let Some(res) = integrate_poly_exp_trig(arena, &p_c, exp_arg, a, trig_op, trig_arg, w, var)? {
            return Ok(Some(arena.mul(c, res)?));
        }

    // 2. Tabular IBP: `P(x) * {sin, cos, sinh, cosh}(a*x + b)`
    if pts.len() == 2 {
        for i in 0..2 {
            let fn_t = pts[i];
            let p_t = pts[1 - i];
            if !num::is_exact_one(arena, fn_t.exp) {
                continue;
            }
            if let ExprNode::UnaryFn { op, arg } = *arena.node(fn_t.base)
                && matches!(op, UnaryOp::Sin | UnaryOp::Cos | UnaryOp::Sinh | UnaryOp::Cosh)
                && let Some((a, _)) = extract_linear(arena, arg, var)?
            {
                let p_e = if num::is_exact_one(arena, p_t.exp) {
                    p_t.base
                } else {
                    arena.pow(p_t.base, p_t.exp)?
                };
                if let Some(p_c) = try_expr_poly_in_var(arena, p_e, var)?
                    && p_c.len() <= 15
                {
                    let res = integrate_poly_trig_tabular(arena, &p_c, op, arg, a, var)?;
                    return Ok(Some(arena.mul_many(&[c, coeff, res])?));
                }
            }
        }
    }

    // 3. LIATE IBP: `P(x) * {log(Q(x)), atan(u), asin(u), acos(u)}`
    for (i, pt) in pts.iter().enumerate() {
        if !num::is_exact_one(arena, pt.exp) {
            continue;
        }
        let is_liate = matches!(
            arena.node(pt.base),
            ExprNode::UnaryFn {
                op: UnaryOp::Log | UnaryOp::Atan | UnaryOp::Asin | UnaryOp::Acos,
                ..
            }
        );
        if !is_liate {
            continue;
        }
        let mut rest = vec![coeff];
        for (j, other) in pts.iter().enumerate() {
            if j != i {
                rest.push(if num::is_exact_one(arena, other.exp) {
                    other.base
                } else {
                    arena.pow(other.base, other.exp)?
                });
            }
        }
        let dv = arena.mul_many(&rest)?;
        let Some(v) = try_integrate_rational(arena, dv, var)? else {
            continue;
        };
        let u = pt.base;
        let du = arena.diff(u, var)?;
        let v_du = arena.mul(v, du)?;
        let new_int = expr_cancel(arena, v_du)?;
        if seen.contains(&new_int) {
            continue;
        }
        if let Some(sub) = recurse(arena, new_int, var, depth + 1, budget, seen, steps)? {
            let uv = arena.mul(u, v)?;
            let res = arena.sub(uv, sub)?;
            return Ok(Some(arena.mul(c, res)?));
        }
    }

    let _ = eval_poly_expr;
    Ok(None)
}

fn integrate_poly_trig_tabular(
    arena: &mut Arena,
    p_c: &[ExprId],
    op: UnaryOp,
    arg: ExprId,
    a: ExprId,
    var: ExprId,
) -> Result<ExprId, IntegrateError> {
    let mut cur_p = p_c.to_vec();
    let mut cur_op = op;
    let mut sign = 1i64;
    let mut acc_sign = 1i64;
    let mut inv_a_pow = arena.intern_int(1)?;
    let mut terms = Vec::new();
    let one = arena.intern_int(1)?;

    while !cur_p.is_empty() {
        // Antiderivative of `cur_op(arg)` is `s * next_op(arg) / a`
        let (ds, next_op) = match cur_op {
            UnaryOp::Sin => (-1i64, UnaryOp::Cos),
            UnaryOp::Cos => (1i64, UnaryOp::Sin),
            UnaryOp::Sinh => (1i64, UnaryOp::Cosh),
            UnaryOp::Cosh => (1i64, UnaryOp::Sinh),
            _ => unreachable!(),
        };
        acc_sign *= ds;
        inv_a_pow = arena.div(inv_a_pow, a)?;
        let p_e = eval_poly_expr(arena, &cur_p, var)?;
        let fn_e = arena.unary_fn(next_op, arg)?;
        let s_e = arena.intern_int(sign * acc_sign)?;
        terms.push(arena.mul_many(&[s_e, inv_a_pow, p_e, fn_e])?);

        // Next derivative of `cur_p`
        let mut next_p = Vec::with_capacity(cur_p.len().saturating_sub(1));
        for (i, &ci) in cur_p.iter().enumerate().skip(1) {
            let ii = arena.intern_int(i as i64)?;
            next_p.push(arena.mul(ci, ii)?);
        }
        cur_p = next_p;
        cur_op = next_op;
        sign = -sign;
    }
    let _ = one;
    Ok(if terms.is_empty() {
        arena.intern_int(0)?
    } else {
        arena.add_many(&terms)?
    })
}

fn extract_poly_exp_trig(
    arena: &mut Arena,
    core: ExprId,
    var: ExprId,
) -> Result<Option<(ExprId, ExprId, UnaryOp, ExprId)>, IntegrateError> {
    let ExprNode::Mul {
        coeff,
        comm,
        noncomm,
    } = *arena.node(core)
    else {
        return Ok(None);
    };
    if !noncomm.is_empty() {
        return Ok(None);
    }
    let mut exp_arg: Option<ExprId> = None;
    let mut trig: Option<(UnaryOp, ExprId)> = None;
    let mut poly_parts = vec![coeff];

    for p in arena.pow_terms(comm).to_vec() {
        if num::is_exact_one(arena, p.exp)
            && let ExprNode::UnaryFn { op, arg } = *arena.node(p.base)
            && depends_on(arena, arg, var)
        {
            if op == UnaryOp::Exp && exp_arg.is_none() {
                exp_arg = Some(arg);
                continue;
            }
            if matches!(op, UnaryOp::Sin | UnaryOp::Cos) && trig.is_none() {
                trig = Some((op, arg));
                continue;
            }
        }
        poly_parts.push(if num::is_exact_one(arena, p.exp) {
            p.base
        } else {
            arena.pow(p.base, p.exp)?
        });
    }
    let (Some(ea), Some((to, ta))) = (exp_arg, trig) else {
        return Ok(None);
    };
    let poly_e = arena.mul_many(&poly_parts)?;
    Ok(Some((poly_e, ea, to, ta)))
}

/// Exact recurrence for `∫ P(x) * exp(exp_arg) * {sin, cos}(trig_arg) dx`:
/// solves `(A' + a*A - w*B) = P` and `(B' + a*B + w*A) = 0` (for sin) top-down!
#[allow(clippy::too_many_arguments)]
fn integrate_poly_exp_trig(
    arena: &mut Arena,
    p_c: &[ExprId],
    exp_arg: ExprId,
    a: ExprId,
    trig_op: UnaryOp,
    trig_arg: ExprId,
    w: ExprId,
    var: ExprId,
) -> Result<Option<ExprId>, IntegrateError> {
    if p_c.is_empty() {
        return Ok(Some(arena.intern_int(0)?));
    }
    let two = arena.intern_int(2)?;
    let d = p_c.len() - 1;
    let zero = arena.intern_int(0)?;
    let mut r_sin = if trig_op == UnaryOp::Sin {
        p_c.to_vec()
    } else {
        vec![zero; d + 1]
    };
    let mut r_cos = if trig_op == UnaryOp::Cos {
        p_c.to_vec()
    } else {
        vec![zero; d + 1]
    };
    let a2 = arena.pow(a, two)?;
    let w2 = arena.pow(w, two)?;
    let denom = arena.add(a2, w2)?;
    if is_zero_exact(arena, denom)? {
        return Ok(None);
    }

    let mut a_c = vec![zero; d + 1];
    let mut b_c = vec![zero; d + 1];
    // Derivative of `(A*sin(w*x) + B*cos(w*x)) * exp(a*x)` is
    // `[(A' + a*A - w*B)*sin + (B' + a*B + w*A)*cos] * exp(a*x)`.
    for k in (0..=d).rev() {
        let rs = r_sin[k];
        let rc = r_cos[k];
        // Solve: `a*A_k - w*B_k = rs`, `w*A_k + a*B_k = rc`.
        let ars = arena.mul(a, rs)?;
        let wrc = arena.mul(w, rc)?;
        let an = arena.add(ars, wrc)?;
        let ak = arena.div(an, denom)?;
        let arc = arena.mul(a, rc)?;
        let wrs = arena.mul(w, rs)?;
        let bn = arena.sub(arc, wrs)?;
        let bk = arena.div(bn, denom)?;
        a_c[k] = ak;
        b_c[k] = bk;
        if k > 0 {
            let k_id = arena.intern_int(k as i64)?;
            let kak = arena.mul(k_id, ak)?;
            let kbk = arena.mul(k_id, bk)?;
            r_sin[k - 1] = arena.sub(r_sin[k - 1], kak)?;
            r_cos[k - 1] = arena.sub(r_cos[k - 1], kbk)?;
        }
    }
    let ae = eval_poly_expr(arena, &a_c, var)?;
    let be = eval_poly_expr(arena, &b_c, var)?;
    let ex = arena.unary_fn(UnaryOp::Exp, exp_arg)?;
    let sn = arena.unary_fn(UnaryOp::Sin, trig_arg)?;
    let cs = arena.unary_fn(UnaryOp::Cos, trig_arg)?;
    let t_sn = arena.mul(ae, sn)?;
    let t_cs = arena.mul(be, cs)?;
    let body = arena.add(t_sn, t_cs)?;
    Ok(Some(arena.mul(body, ex)?))
}

#[allow(dead_code)]
fn _unused_trigsimp(arena: &mut Arena, e: ExprId) -> Result<ExprId, IntegrateError> {
    Ok(trigsimp(arena, e)?)
}
