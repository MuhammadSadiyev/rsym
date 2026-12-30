//! Built-in ODE solution verifier (`checkodesol`).

use rsym_core::{Arena, ExprId, ExprNode, UnaryOp};
use rsym_integrate::expr_poly::{is_zero_exact, is_zero_strong};
use rsym_polys::expr_cancel;
use rsym_simplify::{PowCombine, SimplifyConfig, exptrigsimp, powsimp, simplify, trigsimp};
use rustc_hash::FxHashMap;

use crate::classify::lower_ode_derivs;
use crate::doit::doit;
use crate::error::OdeError;

/// Verifies whether `sol_lhs == sol_rhs` satisfies `ode_expr == 0` for `func = y(var)`.
pub fn checkodesol(
    arena: &mut Arena,
    ode_expr: ExprId,
    sol_lhs: ExprId,
    sol_rhs: ExprId,
    func: ExprId,
    var: ExprId,
) -> Result<bool, OdeError> {
    // Explicit solution: `y(x) == f(x)`
    if sol_lhs == func {
        let sub = arena.subs(ode_expr, &[(func, sol_rhs)], false)?;
        let eval = doit(arena, sub)?;
        return check_expr_zero(arena, eval, var);
    }

    // Implicit 1st-order solution: `Phi(x, y(x)) == C`
    let (alg_ode, order, deriv_syms) = lower_ode_derivs(arena, ode_expr, func, var)?;
    if order != 1 {
        return Ok(false);
    }
    let y_sym = deriv_syms[0];
    let yp_sym = deriv_syms[1];
    let phi = arena.sub(sol_lhs, sol_rhs)?;
    let phi_y = arena.subs(phi, &[(func, y_sym)], false)?;
    let dphi_dx = arena.diff(phi_y, var)?;
    let dphi_dy = arena.diff(phi_y, y_sym)?;
    if is_zero_exact(arena, dphi_dy)? {
        return Ok(false);
    }
    let neg_d = arena.neg(dphi_dx)?;
    let yp_expr = arena.div(neg_d, dphi_dy)?;
    let sub_ode = arena.subs(alg_ode, &[(yp_sym, yp_expr)], false)?;
    check_expr_zero(arena, sub_ode, var)
}

pub(crate) fn check_expr_zero(arena: &mut Arena, expr: ExprId, var: ExprId) -> Result<bool, OdeError> {
    if is_zero_strong(arena, expr)? {
        return Ok(true);
    }
    let c = expr_cancel(arena, expr).unwrap_or(expr);
    if is_zero_exact(arena, c)? {
        return Ok(true);
    }
    let t = trigsimp(arena, c).unwrap_or(c);
    if is_zero_exact(arena, t)? {
        return Ok(true);
    }
    let p = powsimp(arena, t, PowCombine::All, true).unwrap_or(t);
    if is_zero_exact(arena, p)? {
        return Ok(true);
    }
    let et = exptrigsimp(arena, p).unwrap_or(p);
    if is_zero_exact(arena, et)? {
        return Ok(true);
    }
    let s = simplify(arena, et, SimplifyConfig::default()).unwrap_or(et);
    if is_zero_exact(arena, s)? {
        return Ok(true);
    }
    // Clear negative rational powers of a common compound base (e.g. Bernoulli
    // `u**(-1/2) + ... * u**(-3/2)` -> multiply each Add term by `u**(3/2)`).
    if check_cleared_fractional_powers(arena, expr)?
        || (s != expr && check_cleared_fractional_powers(arena, s)?)
    {
        return Ok(true);
    }
    // Weierstrass check when solution contains `tan(x/2)` (from `1/cos(x)` or `tan(x)` variation of parameters).
    let two = arena.intern_int(2)?;
    let one = arena.intern_int(1)?;
    let half_x = arena.div(var, two)?;
    let tan_half = arena.unary_fn(UnaryOp::Tan, half_x)?;
    let w_t = arena.intern_symbol("__rsym_chk_t__", rsym_core::AssumptionBits::default_symbol())?;
    let t2 = arena.pow(w_t, two)?;
    let op_t2 = arena.add(one, t2)?;
    let om_t2 = arena.sub(one, t2)?;
    let two_t = arena.mul(two, w_t)?;
    let mut map = FxHashMap::default();
    map.insert(tan_half, w_t);
    map.insert(arena.unary_fn(UnaryOp::Sin, var)?, arena.div(two_t, op_t2)?);
    map.insert(arena.unary_fn(UnaryOp::Cos, var)?, arena.div(om_t2, op_t2)?);
    map.insert(arena.unary_fn(UnaryOp::Tan, var)?, arena.div(two_t, om_t2)?);
    let rw = arena.xreplace(s, &map)?;
    if rw != s && is_zero_exact(arena, rw)? {
        return Ok(true);
    }
    Ok(false)
}

/// Multiplies an `Add` expression term-by-term by `base**(-min_exp)` for each base
/// appearing with a negative fractional exponent (`p/q`, `q > 1`, `p < 0`), then checks
/// whether the cleared expression cancels identically to zero.
/// Sound because `base**k * expr == 0` identically iff `expr == 0` identically.
fn check_cleared_fractional_powers(arena: &mut Arena, expr: ExprId) -> Result<bool, OdeError> {
    let ExprNode::Add { coeff, terms } = *arena.node(expr) else {
        return Ok(false);
    };
    let mut items: Vec<ExprId> = Vec::new();
    if !matches!(*arena.node(coeff), ExprNode::Int(0)) {
        items.push(coeff);
    }
    let term_list: Vec<(ExprId, ExprId)> = arena
        .add_terms(terms)
        .iter()
        .map(|t| (t.coeff, t.term))
        .collect();
    for (c, t) in term_list {
        items.push(arena.mul(c, t)?);
    }
    if items.is_empty() {
        return Ok(true);
    }

    // Find minimum negative rational exponent `(num, den)` per base appearing in any factor.
    let mut min_neg: FxHashMap<ExprId, (i64, u64)> = FxHashMap::default();
    let mut stack: Vec<ExprId> = Vec::new();
    for &it in &items {
        stack.clear();
        stack.push(it);
        while let Some(id) = stack.pop() {
            match *arena.node(id) {
                ExprNode::Pow { base, exp } => {
                    if let ExprNode::Rat { num, den } = *arena.node(exp)
                        && num < 0
                        && den.get() > 1
                    {
                        let d = den.get();
                        min_neg
                            .entry(base)
                            .and_modify(|cur| {
                                if (num as i128) * (cur.1 as i128) < (cur.0 as i128) * (d as i128) {
                                    *cur = (num, d);
                                }
                            })
                            .or_insert((num, d));
                    }
                }
                ExprNode::Mul { comm, .. } => {
                    let pows: Vec<(ExprId, ExprId)> =
                        arena.pow_terms(comm).iter().map(|p| (p.base, p.exp)).collect();
                    for (base, exp) in pows {
                        if let ExprNode::Rat { num, den } = *arena.node(exp)
                            && num < 0
                            && den.get() > 1
                        {
                            let d = den.get();
                            min_neg
                                .entry(base)
                                .and_modify(|cur| {
                                    if (num as i128) * (cur.1 as i128)
                                        < (cur.0 as i128) * (d as i128)
                                    {
                                        *cur = (num, d);
                                    }
                                })
                                .or_insert((num, d));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if min_neg.is_empty() {
        return Ok(false);
    }

    let mut factors: Vec<ExprId> = Vec::with_capacity(min_neg.len());
    for (base, (num, den)) in min_neg {
        let Some(pos_num) = num.checked_neg() else {
            return Ok(false);
        };
        let Ok(den_i64) = i64::try_from(den) else {
            return Ok(false);
        };
        let pos_exp = arena.intern_rat(pos_num, den_i64)?;
        factors.push(arena.pow(base, pos_exp)?);
    }

    let mut scaled_terms = Vec::with_capacity(items.len());
    for it in items {
        let mut cur = it;
        for &fac in &factors {
            cur = arena.mul(cur, fac)?;
        }
        scaled_terms.push(cur);
    }
    let scaled = arena.add_many(&scaled_terms)?;
    if is_zero_strong(arena, scaled)? {
        return Ok(true);
    }
    let c = expr_cancel(arena, scaled).unwrap_or(scaled);
    if is_zero_exact(arena, c)? {
        return Ok(true);
    }
    let exp = rsym_polys::expand(arena, scaled).unwrap_or(scaled);
    is_zero_exact(arena, exp).map_err(Into::into)
}
