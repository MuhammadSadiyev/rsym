//! First-order ODE solvers:
//! 1. 1st-order Linear (`y' + P(x)*y = Q(x)`)
//! 2. Separable (`y' = f(x)*g(y)`)
//! 3. Bernoulli (`y' + P(x)*y = Q(x)*y^n`)
//! 4. Homogeneous (`y' = F(y/x)`)
//! 5. Exact (`M + N*y' = 0`) + integrating factors `mu(x)` and `mu(y)`

use rsym_core::{Arena, AssumptionBits, ExprId, ExprNode, UnaryOp, num};
use rsym_integrate::{IntegrateBudget, expr_poly::depends_on, expr_poly::is_zero_exact, expr_poly::is_zero_strong, integrate, is_unevaluated_integral};
use rsym_polys::multi::rational::split_fraction;
use rsym_polys::{expand, expr_cancel, expr_together};
use rsym_simplify::{PowCombine, SimplifyConfig, powsimp, simplify};
use rsym_solvers::solve;

use crate::classify::{extract_linear_ode, fresh_constants};
use crate::error::OdeError;

/// Solves a 1st-order ODE `alg_ode(x, y_0, y_1) = 0`, returning `(sol_lhs, sol_rhs)`.
pub fn solve_first_order(
    arena: &mut Arena,
    alg_ode: ExprId,
    func: ExprId,
    var: ExprId,
    y_sym: ExprId,
    yp_sym: ExprId,
) -> Result<(ExprId, ExprId), OdeError> {
    let c1 = fresh_constants(arena, alg_ode, 1)?[0];
    let budget = IntegrateBudget::default();

    // 1. Direct 1st-order linear ODE: `a_1(x)*y' + a_0(x)*y = g(x)`.
    if let Some((coeffs, rhs)) = extract_linear_ode(arena, alg_ode, &[y_sym, yp_sym])? {
        let p_raw = arena.div(coeffs[0], coeffs[1])?;
        let p = expr_cancel(arena, p_raw).unwrap_or(p_raw);
        let q_raw = arena.div(rhs, coeffs[1])?;
        let q = expr_cancel(arena, q_raw).unwrap_or(q_raw);
        if let Some(sol_rhs) = solve_linear_1(arena, p, q, var, c1, budget)? {
            return Ok((func, sol_rhs));
        }
    }

    // Extract `M(x, y) + N(x, y) * y' = 0` (linear in `y'`).
    let Some((mn, neg_m)) = extract_linear_ode(arena, alg_ode, &[yp_sym])? else {
        return Err(OdeError::NotImplemented(
            "nonlinear 1st-order ODE (implicit in y') is not yet supported".into(),
        ));
    };
    let n_expr = mn[0];
    let m_expr = arena.neg(neg_m)?;
    let n_neg_m = arena.neg(m_expr)?;
    let rhs_raw = arena.div(n_neg_m, n_expr)?;
    let rhs = expr_cancel(arena, rhs_raw).unwrap_or(rhs_raw);

    // 2. Separable: `y' = f(x) * g(y)`
    if let Some(sol) = try_separable(arena, rhs, func, var, y_sym, c1, budget)? {
        return Ok(sol);
    }

    // 3. Bernoulli: `y' + P(x)*y = Q(x)*y^n`
    if let Some(sol) = try_bernoulli(arena, rhs, func, var, y_sym, c1, budget)? {
        return Ok(sol);
    }

    // 4. Exact ODE + integrating factors `mu(x)` / `mu(y)`
    if let Some(sol) = try_exact(arena, m_expr, n_expr, func, var, y_sym, c1, budget)? {
        return Ok(sol);
    }

    // 5. Homogeneous: `y' = F(y/x)`
    if let Some(sol) = try_homogeneous(arena, rhs, func, var, y_sym, c1, budget)? {
        return Ok(sol);
    }

    Err(OdeError::NotImplemented(
        "1st-order ODE did not match linear, separable, Bernoulli, exact, or homogeneous forms".into(),
    ))
}

fn simplify_exp_log(arena: &mut Arena, expr: ExprId) -> Result<ExprId, OdeError> {
    let s = simplify(arena, expr, SimplifyConfig::default()).unwrap_or(expr);
    let p = powsimp(arena, s, PowCombine::All, true).unwrap_or(s);
    // Explicitly rewrite `exp(a * log(u)) -> u**a` and `exp(log(u)) -> u` (force real/positive for IF).
    rewrite_exp_log_force(arena, p)
}

fn rewrite_exp_log_force(arena: &mut Arena, root: ExprId) -> Result<ExprId, OdeError> {
    match *arena.node(root) {
        ExprNode::UnaryFn {
            op: UnaryOp::Exp,
            arg,
        } => {
            if let ExprNode::UnaryFn {
                op: UnaryOp::Log,
                arg: u,
            } = *arena.node(arg)
            {
                return Ok(u);
            }
            if let ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } = *arena.node(arg)
                && noncomm.is_empty()
                && comm.len == 1
            {
                let p = arena.pow_terms(comm)[0];
                if num::is_exact_one(arena, p.exp)
                    && let ExprNode::UnaryFn {
                        op: UnaryOp::Log,
                        arg: u,
                    } = *arena.node(p.base)
                {
                    return Ok(arena.pow(u, coeff)?);
                }
            }
            // Handle `exp(a + b)` where one term is `c*log(u)`.
            if let ExprNode::Add { coeff, terms } = *arena.node(arg) {
                let mut facs = Vec::new();
                if !num::is_exact_zero(arena, coeff) {
                    facs.push(arena.unary_fn(UnaryOp::Exp, coeff)?);
                }
                let mut any_log = false;
                for t in arena.add_terms(terms).to_vec() {
                    let term_e = arena.mul(t.coeff, t.term)?;
                    let ex_t = arena.unary_fn(UnaryOp::Exp, term_e)?;
                    let rw = rewrite_exp_log_force(arena, ex_t)?;
                    if rw != ex_t {
                        any_log = true;
                    }
                    facs.push(rw);
                }
                if any_log {
                    return Ok(arena.mul_many(&facs)?);
                }
            }
            Ok(root)
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } if noncomm.is_empty() => {
            let mut changed = false;
            let mut args = vec![coeff];
            for p in arena.pow_terms(comm).to_vec() {
                let nb = rewrite_exp_log_force(arena, p.base)?;
                changed |= nb != p.base;
                args.push(arena.pow(nb, p.exp)?);
            }
            if changed {
                Ok(arena.mul_many(&args)?)
            } else {
                Ok(root)
            }
        }
        ExprNode::Pow { base, exp } => {
            let nb = rewrite_exp_log_force(arena, base)?;
            if nb != base {
                Ok(arena.pow(nb, exp)?)
            } else {
                Ok(root)
            }
        }
        _ => Ok(root),
    }
}

/// Solves `y' + P(x)*y = Q(x)` via integrating factor `mu = exp(∫ P dx)`.
fn solve_linear_1(
    arena: &mut Arena,
    p: ExprId,
    q: ExprId,
    var: ExprId,
    c1: ExprId,
    budget: IntegrateBudget,
) -> Result<Option<ExprId>, OdeError> {
    let int_p = integrate(arena, p, var, budget)?;
    if is_unevaluated_integral(arena, int_p) {
        return Ok(None);
    }
    let exp_int_p = arena.unary_fn(UnaryOp::Exp, int_p)?;
    let mu = simplify_exp_log(arena, exp_int_p)?;
    let mu_q_raw = arena.mul(mu, q)?;
    let mu_q = expr_cancel(arena, mu_q_raw).unwrap_or(mu_q_raw);
    let int_mq = integrate(arena, mu_q, var, budget)?;
    if is_unevaluated_integral(arena, int_mq) {
        return Ok(None);
    }
    let num_e = arena.add(int_mq, c1)?;
    let sol_raw = arena.div(num_e, mu)?;
    let sol_c = expr_cancel(arena, sol_raw).unwrap_or(sol_raw);
    Ok(Some(simplify(arena, sol_c, SimplifyConfig::default()).unwrap_or(sol_c)))
}

/// Splits `expr` into `(f(x), g(y))` if separable (`exp(a*x + b*y)` split automatically!).
fn split_separable(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    y_sym: ExprId,
) -> Result<Option<(ExprId, ExprId)>, OdeError> {
    let one = arena.intern_int(1)?;
    let tog = expr_together(arena, expr).unwrap_or(expr);
    let (num_e, den_e) = split_fraction(arena, tog).unwrap_or((tog, one));

    let split_part = |arena: &mut Arena, part: ExprId| -> Result<Option<(ExprId, ExprId)>, OdeError> {
        if !depends_on(arena, part, y_sym) {
            return Ok(Some((part, one)));
        }
        if !depends_on(arena, part, var) {
            return Ok(Some((one, part)));
        }
        // Handle `exp(a + b)` splitting into `exp(a)*exp(b)`!
        if let ExprNode::UnaryFn {
            op: UnaryOp::Exp,
            arg,
        } = *arena.node(part)
            && let ExprNode::Add { coeff, terms } = *arena.node(arg)
        {
            let mut fx_sum = vec![coeff];
            let mut gy_sum = Vec::new();
            for t in arena.add_terms(terms).to_vec() {
                let term = arena.mul(t.coeff, t.term)?;
                let hx = depends_on(arena, term, var);
                let hy = depends_on(arena, term, y_sym);
                if hx && hy {
                    return Ok(None);
                } else if hy {
                    gy_sum.push(term);
                } else {
                    fx_sum.push(term);
                }
            }
            let fx_s = arena.add_many(&fx_sum)?;
            let ex_x = arena.unary_fn(UnaryOp::Exp, fx_s)?;
            let ex_y = if gy_sum.is_empty() {
                one
            } else {
                let gy_s = arena.add_many(&gy_sum)?;
                arena.unary_fn(UnaryOp::Exp, gy_s)?
            };
            return Ok(Some((ex_x, ex_y)));
        }
        if let ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } = *arena.node(part)
            && noncomm.is_empty()
        {
            let mut fx = vec![coeff];
            let mut gy = Vec::new();
            for p in arena.pow_terms(comm).to_vec() {
                let fac = if num::is_exact_one(arena, p.exp) {
                    p.base
                } else {
                    arena.pow(p.base, p.exp)?
                };
                let hx = depends_on(arena, fac, var);
                let hy = depends_on(arena, fac, y_sym);
                if hx && hy {
                    if let ExprNode::UnaryFn {
                        op: UnaryOp::Exp,
                        arg,
                    } = *arena.node(p.base)
                        && !depends_on(arena, p.exp, var)
                        && !depends_on(arena, p.exp, y_sym)
                    {
                        let prod_arg = arena.mul(p.exp, arg)?;
                        let exp_n = arena.unary_fn(UnaryOp::Exp, prod_arg)?;
                        if let Some((sx, sy)) = split_separable_exp(arena, exp_n, var, y_sym)? {
                            fx.push(sx);
                            gy.push(sy);
                            continue;
                        }
                    }
                    return Ok(None);
                } else if hy {
                    gy.push(fac);
                } else {
                    fx.push(fac);
                }
            }
            let f = arena.mul_many(&fx)?;
            let g = if gy.is_empty() { one } else { arena.mul_many(&gy)? };
            return Ok(Some((f, g)));
        }
        Ok(None)
    };

    let Some((fx_n, gy_n)) = split_part(arena, num_e)? else {
        return Ok(None);
    };
    let Some((fx_d, gy_d)) = split_part(arena, den_e)? else {
        return Ok(None);
    };
    Ok(Some((arena.div(fx_n, fx_d)?, arena.div(gy_n, gy_d)?)))
}

fn split_separable_exp(
    arena: &mut Arena,
    part: ExprId,
    var: ExprId,
    y_sym: ExprId,
) -> Result<Option<(ExprId, ExprId)>, OdeError> {
    let one = arena.intern_int(1)?;
    if let ExprNode::UnaryFn {
        op: UnaryOp::Exp,
        arg,
    } = *arena.node(part)
        && let ExprNode::Add { coeff, terms } = *arena.node(arg)
    {
        let mut fx_sum = vec![coeff];
        let mut gy_sum = Vec::new();
        for t in arena.add_terms(terms).to_vec() {
            let term = arena.mul(t.coeff, t.term)?;
            let hx = depends_on(arena, term, var);
            let hy = depends_on(arena, term, y_sym);
            if hx && hy {
                return Ok(None);
            } else if hy {
                gy_sum.push(term);
            } else {
                fx_sum.push(term);
            }
        }
        let fx_s = arena.add_many(&fx_sum)?;
        let ex_x = arena.unary_fn(UnaryOp::Exp, fx_s)?;
        let ex_y = if gy_sum.is_empty() {
            one
        } else {
            let gy_s = arena.add_many(&gy_sum)?;
            arena.unary_fn(UnaryOp::Exp, gy_s)?
        };
        return Ok(Some((ex_x, ex_y)));
    }
    Ok(None)
}

fn try_separable(
    arena: &mut Arena,
    rhs: ExprId,
    func: ExprId,
    var: ExprId,
    y_sym: ExprId,
    c1: ExprId,
    budget: IntegrateBudget,
) -> Result<Option<(ExprId, ExprId)>, OdeError> {
    let Some((fx, gy)) = split_separable(arena, rhs, var, y_sym)? else {
        return Ok(None);
    };
    let one = arena.intern_int(1)?;
    let inv_g = arena.div(one, gy)?;
    let g_int = integrate(arena, inv_g, y_sym, budget)?;
    let f_int = integrate(arena, fx, var, budget)?;
    if is_unevaluated_integral(arena, g_int) || is_unevaluated_integral(arena, f_int) {
        return Ok(None);
    }

    // Absorb `exp(C1) -> C1` for clean explicit separable solutions (e.g. `y' = x*y -> C1*exp(x^2/2)`).
    let lhs_g = simplify(arena, g_int, SimplifyConfig::default()).unwrap_or(g_int);
    let rhs_f = arena.add(f_int, c1)?;
    let eq = arena.sub(lhs_g, rhs_f)?;

    if let Ok(roots) = solve(arena, eq, y_sym)
        && let Some(&first_r) = roots.first()
    {
        let mut sol = rewrite_exp_c1_to_c1(arena, first_r, c1)?;
        sol = simplify(arena, sol, SimplifyConfig::default()).unwrap_or(sol);
        return Ok(Some((func, sol)));
    }

    // Fallback: implicit `G(y(x)) = F(x) + C1`.
    let g_sub = arena.subs(lhs_g, &[(y_sym, func)], false)?;
    Ok(Some((g_sub, rhs_f)))
}

/// Simplifies `exp(C1)` -> `C1` and `exp(-C1)` -> `C1` inside explicit 1st-order ODE solutions.
pub fn rewrite_exp_c1_to_c1(
    arena: &mut Arena,
    expr: ExprId,
    c1: ExprId,
) -> Result<ExprId, OdeError> {
    let exp_c1 = arena.unary_fn(UnaryOp::Exp, c1)?;
    let neg_c1 = arena.neg(c1)?;
    let exp_neg_c1 = arena.unary_fn(UnaryOp::Exp, neg_c1)?;
    let mut cur = arena.subs(expr, &[(exp_c1, c1)], false)?;
    cur = arena.subs(cur, &[(exp_neg_c1, c1)], false)?;
    // Also handle `exp(a + C1) -> C1 * exp(a)`!
    cur = expand_exp_plus_c1(arena, cur, c1)?;
    Ok(cur)
}

fn expand_exp_plus_c1(arena: &mut Arena, root: ExprId, c1: ExprId) -> Result<ExprId, OdeError> {
    match *arena.node(root) {
        ExprNode::UnaryFn {
            op: UnaryOp::Exp,
            arg,
        } => {
            if let ExprNode::Add { coeff, terms } = *arena.node(arg) {
                let mut rest = vec![coeff];
                let mut found_c1 = false;
                for t in arena.add_terms(terms).to_vec() {
                    if t.term == c1 && (num::is_exact_one(arena, t.coeff) || num::is_exact_neg_one(arena, t.coeff)) {
                        found_c1 = true;
                    } else {
                        rest.push(arena.mul(t.coeff, t.term)?);
                    }
                }
                if found_c1 {
                    let rs = arena.add_many(&rest)?;
                    let e_rest = arena.unary_fn(UnaryOp::Exp, rs)?;
                    return Ok(arena.mul(c1, e_rest)?);
                }
            }
            Ok(root)
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } if noncomm.is_empty() => {
            let mut changed = false;
            let mut args = vec![coeff];
            for p in arena.pow_terms(comm).to_vec() {
                let nb = expand_exp_plus_c1(arena, p.base, c1)?;
                changed |= nb != p.base;
                args.push(arena.pow(nb, p.exp)?);
            }
            if changed {
                Ok(arena.mul_many(&args)?)
            } else {
                Ok(root)
            }
        }
        ExprNode::Add { coeff, terms } => {
            let mut changed = false;
            let mut args = vec![coeff];
            for t in arena.add_terms(terms).to_vec() {
                let nt = expand_exp_plus_c1(arena, t.term, c1)?;
                changed |= nt != t.term;
                args.push(arena.mul(t.coeff, nt)?);
            }
            if changed {
                Ok(arena.add_many(&args)?)
            } else {
                Ok(root)
            }
        }
        ExprNode::Pow { base, exp } => {
            let nb = expand_exp_plus_c1(arena, base, c1)?;
            if nb != base {
                Ok(arena.pow(nb, exp)?)
            } else {
                Ok(root)
            }
        }
        _ => Ok(root),
    }
}

/// Solves Bernoulli ODE `y' = -P(x)*y + Q(x)*y^n` (`n != 0, 1` constant).
fn try_bernoulli(
    arena: &mut Arena,
    rhs: ExprId,
    func: ExprId,
    var: ExprId,
    y_sym: ExprId,
    c1: ExprId,
    budget: IntegrateBudget,
) -> Result<Option<(ExprId, ExprId)>, OdeError> {
    let ex = expand(arena, rhs).unwrap_or(rhs);
    let items: Vec<ExprId> = match *arena.node(ex) {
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
        _ => return Ok(None),
    };

    let mut p_neg_parts: Vec<ExprId> = Vec::new();
    let mut q_parts: Vec<ExprId> = Vec::new();
    let mut n_exp: Option<ExprId> = None;
    let one = arena.intern_int(1)?;

    for it in items {
        if !depends_on(arena, it, y_sym) {
            return Ok(None);
        }
        if it == y_sym {
            p_neg_parts.push(one);
            continue;
        }
        let (c_x, y_part) = rsym_integrate::expr_poly::split_const_factor(arena, it, y_sym)?;
        if y_part == y_sym {
            p_neg_parts.push(c_x);
            continue;
        }
        if let ExprNode::Pow { base, exp } = *arena.node(y_part)
            && base == y_sym
            && !depends_on(arena, exp, var)
            && !depends_on(arena, exp, y_sym)
            && !num::is_exact_zero(arena, exp)
            && !num::is_exact_one(arena, exp)
        {
            if let Some(prev) = n_exp
                && prev != exp
            {
                return Ok(None);
            }
            n_exp = Some(exp);
            q_parts.push(c_x);
            continue;
        }
        return Ok(None);
    }

    let Some(n) = n_exp else {
        return Ok(None);
    };
    if p_neg_parts.is_empty() || q_parts.is_empty() {
        return Ok(None);
    }
    let p_sum = arena.add_many(&p_neg_parts)?;
    let p_expr = arena.neg(p_sum)?;
    let q_expr = arena.add_many(&q_parts)?;
    let one_m_n = arena.sub(one, n)?;
    let pv = arena.mul(one_m_n, p_expr)?;
    let qv = arena.mul(one_m_n, q_expr)?;
    let Some(v_sol) = solve_linear_1(arena, pv, qv, var, c1, budget)? else {
        return Ok(None);
    };
    let inv = arena.div(one, one_m_n)?;
    let y_sol = arena.pow(v_sol, inv)?;
    Ok(Some((func, simplify(arena, y_sol, SimplifyConfig::default()).unwrap_or(y_sol))))
}

/// Solves Exact ODE `M + N*y' = 0` and checks simple integrating factors `mu(x)` / `mu(y)`.
#[allow(clippy::too_many_arguments)]
fn try_exact(
    arena: &mut Arena,
    m: ExprId,
    n: ExprId,
    func: ExprId,
    var: ExprId,
    y_sym: ExprId,
    c1: ExprId,
    budget: IntegrateBudget,
) -> Result<Option<(ExprId, ExprId)>, OdeError> {
    let dm_dy = arena.diff(m, y_sym)?;
    let dn_dx = arena.diff(n, var)?;
    let delta_raw = arena.sub(dm_dy, dn_dx)?;
    let delta = expr_cancel(arena, delta_raw).unwrap_or(delta_raw);

    let (m_eff, n_eff) = if is_zero_strong(arena, delta)? {
        (m, n)
    } else {
        // Integrating factor `mu(x)` when `(dM/dy - dN/dx) / N` depends only on `x`.
        let rx_raw = arena.div(delta, n)?;
        let rx = expr_cancel(arena, rx_raw).unwrap_or(rx_raw);
        if !depends_on(arena, rx, y_sym) {
            let int_rx = integrate(arena, rx, var, budget)?;
            if !is_unevaluated_integral(arena, int_rx) {
                let ex_rx = arena.unary_fn(UnaryOp::Exp, int_rx)?;
                let mu = simplify_exp_log(arena, ex_rx)?;
                (arena.mul(mu, m)?, arena.mul(mu, n)?)
            } else {
                return Ok(None);
            }
        } else {
            // Integrating factor `mu(y)` when `(dN/dx - dM/dy) / M` depends only on `y`.
            let neg_d = arena.neg(delta)?;
            let ry_raw = arena.div(neg_d, m)?;
            let ry = expr_cancel(arena, ry_raw).unwrap_or(ry_raw);
            if !depends_on(arena, ry, var) {
                let int_ry = integrate(arena, ry, y_sym, budget)?;
                if !is_unevaluated_integral(arena, int_ry) {
                    let ex_ry = arena.unary_fn(UnaryOp::Exp, int_ry)?;
                    let mu = simplify_exp_log(arena, ex_ry)?;
                    (arena.mul(mu, m)?, arena.mul(mu, n)?)
                } else {
                    return Ok(None);
                }
            } else {
                return Ok(None);
            }
        }
    };

    let phi_x = integrate(arena, m_eff, var, budget)?;
    if is_unevaluated_integral(arena, phi_x) {
        return Ok(None);
    }
    let dphi_dy = arena.diff(phi_x, y_sym)?;
    let hp_raw = arena.sub(n_eff, dphi_dy)?;
    let hp_c = expr_cancel(arena, hp_raw).unwrap_or(hp_raw);
    let hp = simplify(arena, hp_c, SimplifyConfig::default()).unwrap_or(hp_raw);
    if depends_on(arena, hp, var) {
        return Ok(None);
    }
    let h_y = integrate(arena, hp, y_sym, budget)?;
    if is_unevaluated_integral(arena, h_y) {
        return Ok(None);
    }
    let phi_raw = arena.add(phi_x, h_y)?;
    let phi = simplify(arena, phi_raw, SimplifyConfig::default()).unwrap_or(phi_raw);
    let eq = arena.sub(phi, c1)?;

    // Prefer explicit `y(x) = ...` when solvable cleanly (e.g. quadratic/linear in `y`).
    if let Ok(roots) = solve(arena, eq, y_sym)
        && roots.len() == 1
    {
        return Ok(Some((func, roots[0])));
    }
    let phi_sub = arena.subs(phi, &[(y_sym, func)], false)?;
    Ok(Some((phi_sub, c1)))
}

/// Solves homogeneous 1st-order ODE `y' = F(y/x)` via `y = v*x`.
fn try_homogeneous(
    arena: &mut Arena,
    rhs: ExprId,
    func: ExprId,
    var: ExprId,
    y_sym: ExprId,
    c1: ExprId,
    budget: IntegrateBudget,
) -> Result<Option<(ExprId, ExprId)>, OdeError> {
    let v_sym = arena.intern_symbol("__rsym_hom_v__", AssumptionBits::default_symbol())?;
    let vx = arena.mul(v_sym, var)?;
    let sub_raw = arena.subs(rhs, &[(y_sym, vx)], false)?;
    let sub_c = expr_cancel(arena, sub_raw).unwrap_or(sub_raw);
    let h_v = powsimp(arena, sub_c, PowCombine::All, true).unwrap_or(sub_c);
    if depends_on(arena, h_v, var) {
        return Ok(None);
    }
    let denom = arena.sub(h_v, v_sym)?;
    if is_zero_exact(arena, denom)? {
        return Ok(Some((func, arena.mul(c1, var)?)));
    }
    let one = arena.intern_int(1)?;
    let inv_d = arena.div(one, denom)?;
    let g_v = integrate(arena, inv_d, v_sym, budget)?;
    if is_unevaluated_integral(arena, g_v) {
        return Ok(None);
    }
    let log_x = arena.unary_fn(UnaryOp::Log, var)?;
    let rhs_x = arena.add(log_x, c1)?;
    let eq_v = arena.sub(g_v, rhs_x)?;
    if let Ok(roots) = solve(arena, eq_v, v_sym)
        && let Some(&vr) = roots.first()
    {
        let mut vx_sol = arena.mul(var, vr)?;
        vx_sol = rewrite_exp_c1_to_c1(arena, vx_sol, c1)?;
        vx_sol = simplify(arena, vx_sol, SimplifyConfig::default()).unwrap_or(vx_sol);
        return Ok(Some((func, vx_sol)));
    }
    let y_over_x = arena.div(func, var)?;
    let lhs_imp = arena.subs(g_v, &[(v_sym, y_over_x)], false)?;
    Ok(Some((lhs_imp, rhs_x)))
}
