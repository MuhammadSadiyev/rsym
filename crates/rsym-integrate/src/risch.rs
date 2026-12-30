//! Basic transcendental Risch algorithm (exp/log tower) and fast Liouville
//! non-elementary rejection (`exp(-x^2)`, `exp(x)/x`, `sin(x)/x`, `1/log(x)`, `x^x`, `sqrt(1+x^3)`).

use dashu_int::IBig;
use dashu_ratio::RBig;
use rsym_core::{Arena, ExprId, ExprNode, UnaryOp, num};
use rsym_matrices::DenseMatrix;
use rsym_polys::dup::bridge::expr_to_dup_qq;
use rsym_polys::dup::zz::{DupQQ, DupZZ};
use rsym_polys::expand;
use rsym_solvers::linsolve_matrix;

use crate::error::IntegrateError;
use crate::expr_poly::{
    as_fraction, depends_on, dup_qq_to_expr, eval_poly_expr, extract_linear, is_zero_exact,
    split_const_factor, try_expr_poly_in_var,
};
use crate::rational::try_integrate_rational;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RischOutcome {
    Solved(ExprId),
    /// Proven non-elementary — caller may immediately return unevaluated `Integral`.
    NonElementary,
    /// Not handled by this Risch sub-case — continue to other strategies.
    Unknown,
}

/// Attempts exact transcendental Risch integration for:
/// 1. `R(x) * exp(g(x))` (rational `R`, polynomial `g` of degree >= 1)
/// 2. `R(log(u(x))) * u'(x)/u(x)` and `P(x) * log(a*x+b)^k`
/// 3. Fast Liouville non-elementary recognition (`sin(x)/x`, `cos(x)/x`, `1/log(x)`, `x^x`, `sqrt(1+x^3)`).
pub fn try_risch(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<RischOutcome, IntegrateError> {
    let (c, core) = split_const_factor(arena, expr, var)?;
    match try_risch_exp(arena, core, var)? {
        RischOutcome::Solved(res) => return Ok(RischOutcome::Solved(arena.mul(c, res)?)),
        RischOutcome::NonElementary => return Ok(RischOutcome::NonElementary),
        RischOutcome::Unknown => {}
    }
    match try_risch_log(arena, core, var)? {
        RischOutcome::Solved(res) => return Ok(RischOutcome::Solved(arena.mul(c, res)?)),
        RischOutcome::NonElementary => return Ok(RischOutcome::NonElementary),
        RischOutcome::Unknown => {}
    }
    if is_known_nonelementary(arena, core, var)? {
        return Ok(RischOutcome::NonElementary);
    }
    Ok(RischOutcome::Unknown)
}

/// Recognizes `R(x) * exp(g(x))` with `g(x)` polynomial (`deg >= 1`) and `R(x) = P(x)/Q(x)` rational.
fn try_risch_exp(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<RischOutcome, IntegrateError> {
    let (rat_part, g_expr) = match extract_exp_factor(arena, expr, var)? {
        Some(pair) => pair,
        None => return Ok(RischOutcome::Unknown),
    };
    let (num_e, den_e) = as_fraction(arena, rat_part)?;

    // Fast exact QQ path.
    if let (Ok((g_qq, _)), Ok((p_qq, _)), Ok((q_qq, _))) = (
        expr_to_dup_qq(arena, g_expr, Some(var)),
        expr_to_dup_qq(arena, num_e, Some(var)),
        expr_to_dup_qq(arena, den_e, Some(var)),
    ) {
        if g_qq.degree() == 0 {
            return Ok(RischOutcome::Unknown);
        }
        if p_qq.is_zero() {
            return Ok(RischOutcome::Solved(arena.intern_int(0)?));
        }
        let dg = dup_qq_deriv(&g_qq);
        // Polynomial Risch ODE: `y' + g' * y = P(x)`
        if q_qq.degree() == 0 {
            let p_scaled = scale_dup_qq(&p_qq, &q_qq);
            return match solve_risch_ode_poly_qq(&dg, &p_scaled) {
                Some(y_qq) => {
                    let y_e = dup_qq_to_expr(arena, &y_qq, var)?;
                    let ex = arena.unary_fn(UnaryOp::Exp, g_expr)?;
                    Ok(RischOutcome::Solved(arena.mul(y_e, ex)?))
                }
                None => Ok(RischOutcome::NonElementary),
            };
        }
        // Rational Risch ODE: `y' + g' * y = P / Q`.
        return match solve_risch_ode_rat_qq(arena, &dg, &p_qq, &q_qq)? {
            Some((u_qq, v_qq)) => {
                let u_e = dup_qq_to_expr(arena, &u_qq, var)?;
                let v_e = dup_qq_to_expr(arena, &v_qq, var)?;
                let rat = arena.div(u_e, v_e)?;
                let ex = arena.unary_fn(UnaryOp::Exp, g_expr)?;
                Ok(RischOutcome::Solved(arena.mul(rat, ex)?))
            }
            None => Ok(RischOutcome::NonElementary),
        };
    }

    // Parametric polynomial Risch ODE: `P(x) * exp(g(x))` with symbolic constant coeffs.
    if depends_on(arena, den_e, var) {
        return Ok(RischOutcome::Unknown);
    }
    let (Some(g_c), Some(p_c)) = (
        try_expr_poly_in_var(arena, g_expr, var)?,
        try_expr_poly_in_var(arena, num_e, var)?,
    ) else {
        return Ok(RischOutcome::Unknown);
    };
    if g_c.len() <= 1 || p_c.is_empty() {
        return Ok(RischOutcome::Unknown);
    }
    // `g'(x)`
    let mut dg_c = Vec::with_capacity(g_c.len() - 1);
    for (i, &ci) in g_c.iter().enumerate().skip(1) {
        let i_id = arena.intern_int(i as i64)?;
        dg_c.push(arena.mul(ci, i_id)?);
    }
    if let Some(y_c) = solve_risch_ode_poly_expr(arena, &dg_c, &p_c)? {
        let y_e = eval_poly_expr(arena, &y_c, var)?;
        let y_div = arena.div(y_e, den_e)?;
        let ex = arena.unary_fn(UnaryOp::Exp, g_expr)?;
        return Ok(RischOutcome::Solved(arena.mul(y_div, ex)?));
    }
    Ok(RischOutcome::Unknown)
}

/// Solves `y' + dg * y = p` for polynomial `y` over `QQ[x]` in $O(\deg p \cdot \deg dg)$.
fn solve_risch_ode_poly_qq(dg: &DupQQ, p: &DupQQ) -> Option<DupQQ> {
    if p.is_zero() {
        return Some(DupQQ::zero());
    }
    let d_dg = dg.degree();
    let d_p = p.degree();
    if d_p < d_dg {
        return None;
    }
    let d_y = d_p - d_dg;
    let lc_dg = dup_qq_coeff(dg, d_dg);
    let mut rem: Vec<RBig> = (0..=d_p).map(|i| dup_qq_coeff(p, i)).collect();
    let mut y = vec![RBig::ZERO; d_y + 1];

    for k in (0..=d_y).rev() {
        let lead = rem[k + d_dg].clone();
        if lead == RBig::ZERO {
            continue;
        }
        let yk = lead / &lc_dg;
        for j in 0..=d_dg {
            let dgj = dup_qq_coeff(dg, j);
            if dgj != RBig::ZERO {
                rem[k + j] -= &yk * dgj;
            }
        }
        if k > 0 {
            rem[k - 1] -= &yk * RBig::from(k as i64);
        }
        y[k] = yk;
    }
    if rem.iter().all(|c| c == &RBig::ZERO) {
        Some(rsym_polys::dup::zz::dup_qq_from_rbig_vec(y))
    } else {
        None
    }
}

/// Solves `y' + dg * y = p / q` for rational `y = u / v` over `QQ[x]`.
fn solve_risch_ode_rat_qq(
    arena: &mut Arena,
    dg: &DupQQ,
    p: &DupQQ,
    q: &DupQQ,
) -> Result<Option<(DupQQ, DupQQ)>, IntegrateError> {
    // Liouville pole theorem: for polynomial `dg`, `y' + dg * y = P/Q` can only have a
    // rational solution if every irreducible factor of `Q` appears with multiplicity >= 2!
    let (c_q, sqf_parts) = q.sqf_list();
    let mut v_zz = DupZZ::one();
    for (fac, m) in &sqf_parts {
        if *m == 1 {
            // Simple pole in `P/Q` cannot be produced by `y' + dg*y` with polynomial `dg`!
            // Double-check `Q` does not divide `P`:
            if p.div_rem(&DupQQ::from_zz(fac.clone()))?.1.is_zero() {
                continue;
            }
            return Ok(None);
        }
        for _ in 0..(m - 1) {
            v_zz = v_zz.mul(fac);
        }
    }
    if v_zz.degree() == 0 {
        return Ok(None);
    }
    let v = DupQQ::from_zz(v_zz);
    let dv = dup_qq_deriv(&v);
    let v2 = v.mul(&v);
    let q_norm = q.mul(&DupQQ::from_rbig(RBig::ONE / &c_q));
    let p_norm = p.mul(&DupQQ::from_rbig(RBig::ONE / &c_q));
    let (rhs, rem) = p_norm.mul(&v2).div_rem(&q_norm)?;
    if !rem.is_zero() {
        return Ok(None);
    }
    // Solve `U' * V + (dg * V - V') * U = rhs` via bounded degree + linear system.
    let coeff_u = dg.mul(&v).sub(&dv);
    let d_rhs = rhs.degree();
    let d_v = v.degree();
    let d_cu = coeff_u.degree();
    let max_du = d_rhs.saturating_sub(d_cu).max(d_rhs.saturating_sub(d_v));
    if max_du > 20 || max_du + 1 > 24 {
        return Ok(None);
    }
    let n_vars = max_du + 1;
    let max_eq_deg = d_rhs.max(max_du + d_cu).max(max_du.saturating_sub(1) + d_v);
    let n_eqs = max_eq_deg + 1;

    let mut a_rows: Vec<Vec<ExprId>> = Vec::with_capacity(n_eqs);
    let mut b_vals: Vec<ExprId> = Vec::with_capacity(n_eqs);
    let zero = arena.intern_int(0)?;
    for row in 0..n_eqs {
        a_rows.push(vec![zero; n_vars]);
        let rv = dup_qq_coeff(&rhs, row);
        b_vals.push(crate::expr_poly::rbig_to_expr(arena, &rv)?);
    }
    #[allow(clippy::needless_range_loop)]
    for k in 0..=max_du {
        // Contribution of `c_k * x^k` to `U' * V + (dg * V - V') * U`:
        // 1) `k * x^(k-1) * V`
        if k > 0 {
            let kr = RBig::from(k as i64);
            for j in 0..=d_v {
                let row = k - 1 + j;
                if row < n_eqs {
                    let add = &kr * dup_qq_coeff(&v, j);
                    let add_e = crate::expr_poly::rbig_to_expr(arena, &add)?;
                    a_rows[row][k] = arena.add(a_rows[row][k], add_e)?;
                }
            }
        }
        // 2) `x^k * coeff_u`
        for j in 0..=d_cu {
            let row = k + j;
            if row < n_eqs {
                let add = dup_qq_coeff(&coeff_u, j);
                let add_e = crate::expr_poly::rbig_to_expr(arena, &add)?;
                a_rows[row][k] = arena.add(a_rows[row][k], add_e)?;
            }
        }
    }
    let mut flat_a = Vec::with_capacity(n_eqs * n_vars);
    for r in a_rows {
        flat_a.extend(r);
    }
    let mat_a = DenseMatrix::new(n_eqs, n_vars, flat_a)?;
    let mat_b = DenseMatrix::new(n_eqs, 1, b_vals)?;
    let dummy_vars: Vec<ExprId> = (0..n_vars)
        .map(|i| {
            arena.intern_symbol(
                &format!("__rsym_rode_{i}__"),
                rsym_core::AssumptionBits::default_symbol(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let Ok(sol) = linsolve_matrix(arena, &mat_a, &mat_b, &dummy_vars) else {
        return Ok(None);
    };
    let rsym_solvers::SymSet::FiniteTupleSet(tuples) = sol else {
        return Ok(None);
    };
    let Some(first) = tuples.first() else {
        return Ok(None);
    };
    // Verify solution (free parameters set to 0 if underdetermined).
    let mut u_coeffs = Vec::with_capacity(n_vars);
    for &c_expr in first {
        let mut val = c_expr;
        for &dv_sym in &dummy_vars {
            val = arena.subs(val, &[(dv_sym, zero)], false)?;
        }
        let Ok((c_qq, _)) = expr_to_dup_qq(arena, val, None) else {
            return Ok(None);
        };
        u_coeffs.push(dup_qq_coeff(&c_qq, 0));
    }
    let u = rsym_polys::dup::zz::dup_qq_from_rbig_vec(u_coeffs);
    // Double-check `U'*V + (dg*V - V')*U == rhs`.
    let lhs = dup_qq_deriv(&u).mul(&v).add(&coeff_u.mul(&u));
    if lhs == rhs {
        Ok(Some((u, v)))
    } else {
        Ok(None)
    }
}

fn solve_risch_ode_poly_expr(
    arena: &mut Arena,
    dg: &[ExprId],
    p: &[ExprId],
) -> Result<Option<Vec<ExprId>>, IntegrateError> {
    if p.is_empty() {
        return Ok(Some(Vec::new()));
    }
    if dg.is_empty() || p.len() < dg.len() {
        return Ok(None);
    }
    let d_dg = dg.len() - 1;
    let d_y = p.len() - dg.len();
    let lc_dg = dg[d_dg];
    let zero = arena.intern_int(0)?;
    let mut rem = p.to_vec();
    let mut y = vec![zero; d_y + 1];

    for k in (0..=d_y).rev() {
        let lead = rem[k + d_dg];
        if is_zero_exact(arena, lead)? {
            rem[k + d_dg] = zero;
            continue;
        }
        let yk = arena.div(lead, lc_dg)?;
        for j in 0..=d_dg {
            let prod = arena.mul(yk, dg[j])?;
            rem[k + j] = arena.sub(rem[k + j], prod)?;
        }
        if k > 0 {
            let k_id = arena.intern_int(k as i64)?;
            let prod = arena.mul(yk, k_id)?;
            rem[k - 1] = arena.sub(rem[k - 1], prod)?;
        }
        y[k] = yk;
    }
    for r in rem {
        if !is_zero_exact(arena, r)? {
            return Ok(None);
        }
    }
    Ok(Some(y))
}

/// Extracts `(rat_part, g)` if `expr` has the form `rat_part * exp(g)` with a single `exp(g)` factor
/// (and `rat_part` free of `exp`, `log`, `sin`, `cos`, etc.).
fn extract_exp_factor(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<Option<(ExprId, ExprId)>, IntegrateError> {
    let one = arena.intern_int(1)?;
    match *arena.node(expr) {
        ExprNode::UnaryFn {
            op: UnaryOp::Exp,
            arg,
        } if depends_on(arena, arg, var) => Ok(Some((one, arg))),
        ExprNode::Pow { base, exp } => {
            if let ExprNode::UnaryFn {
                op: UnaryOp::Exp,
                arg,
            } = *arena.node(base)
                && depends_on(arena, arg, var)
                && !depends_on(arena, exp, var)
            {
                let g = arena.mul(exp, arg)?;
                return Ok(Some((one, g)));
            }
            Ok(None)
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } if noncomm.is_empty() => {
            let mut g_parts = Vec::new();
            let mut rat_parts = vec![coeff];
            for p in arena.pow_terms(comm).to_vec() {
                if let ExprNode::UnaryFn {
                    op: UnaryOp::Exp,
                    arg,
                } = *arena.node(p.base)
                    && depends_on(arena, arg, var)
                    && !depends_on(arena, p.exp, var)
                {
                    g_parts.push(arena.mul(p.exp, arg)?);
                } else {
                    rat_parts.push(if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    });
                }
            }
            if g_parts.is_empty() {
                return Ok(None);
            }
            let g = arena.add_many(&g_parts)?;
            let rat = arena.mul_many(&rat_parts)?;
            Ok(Some((rat, g)))
        }
        _ => Ok(None),
    }
}

/// Handles logarithmic tower cases:
/// - `P(x) * log(a*x + b)^k` (exact reduction)
/// - `R(log(u(x))) * u'(x)/u(x)` (substitution `t = log(u)`)
/// - Fast Liouville reject for `1 / log(a*x + b)^k` (`k >= 1`)
fn try_risch_log(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<RischOutcome, IntegrateError> {
    // Pattern 1: `1 / log(a*x + b)^k` -> proven non-elementary (`li(x)` family).
    if let ExprNode::Pow { base, exp } = *arena.node(expr)
        && let Some(k) = num::as_i64(arena, exp)
        && k <= -1
        && let ExprNode::UnaryFn {
            op: UnaryOp::Log,
            arg,
        } = *arena.node(base)
        && extract_linear(arena, arg, var)?.is_some()
    {
        return Ok(RischOutcome::NonElementary);
    }

    // Pattern 2: `x^n * log(x)^k` (or `(a*x+b)^n * log(a*x+b)^k`) for integer `k >= 1`.
    let one = arena.intern_int(1)?;
    if let ExprNode::Mul {
        coeff,
        comm,
        noncomm,
    } = *arena.node(expr)
        && noncomm.is_empty()
    {
        let pts = arena.pow_terms(comm).to_vec();
        if pts.len() == 2 {
            let mut log_info: Option<(ExprId, i64)> = None;
            let mut poly_info: Option<(ExprId, i64)> = None;
            for p in &pts {
                if let ExprNode::UnaryFn {
                    op: UnaryOp::Log,
                    arg,
                } = *arena.node(p.base)
                    && let Some(k) = num::as_i64(arena, p.exp)
                    && k >= 1
                {
                    log_info = Some((arg, k));
                } else if let Some(n) = num::as_i64(arena, p.exp) {
                    poly_info = Some((p.base, n));
                }
            }
            if let (Some((log_arg, k)), Some((lin_base, n))) = (log_info, poly_info)
                && let Some((a, b)) = extract_linear(arena, log_arg, var)?
                && let Some((a2, b2)) = extract_linear(arena, lin_base, var)?
            {
                let ratio_a = arena.div(a2, a)?;
                let rb = arena.mul(ratio_a, b)?;
                let diff_b = arena.sub(b2, rb)?;
                if is_zero_exact(arena, diff_b)? {
                    // `lin_base = ratio_a * log_arg`, so reduce to `∫ u^n * log(u)^k du`!
                    let u_sym = arena.intern_symbol(
                        "__rsym_log_u__",
                        rsym_core::AssumptionBits::default_symbol(),
                    )?;
                    let inner = integrate_u_pow_log_pow(arena, u_sym, n, k as u32)?;
                    let back = arena.subs(inner, &[(u_sym, log_arg)], false)?;
                    let n_id = arena.intern_int(n)?;
                    let ra_n = arena.pow(ratio_a, n_id)?;
                    let ra_n_a = arena.div(ra_n, a)?;
                    let scale = arena.mul(coeff, ra_n_a)?;
                    return Ok(RischOutcome::Solved(arena.mul(scale, back)?));
                }
            }
            // Also check `P(x) / log(a*x+b)^k` with `deg(P) >= 0` -> non-elementary if `P` is const or non-multiple.
            if let Some((log_arg, k_neg)) = pts.iter().find_map(|p| {
                if let ExprNode::UnaryFn {
                    op: UnaryOp::Log,
                    arg,
                } = *arena.node(p.base)
                    && let Some(k) = num::as_i64(arena, p.exp)
                    && k <= -1
                {
                    Some((arg, k))
                } else {
                    None
                }
            }) && extract_linear(arena, log_arg, var)?.is_some()
                && k_neg <= -1
            {
                let _ = one;
                // Only reject if there's no `u'/u` cancellation (e.g. `1/(x*log(x))` is handled below!).
                if let Some((lin_b, n)) = poly_info
                    && n == -1
                    && let Some((a, b)) = extract_linear(arena, log_arg, var)?
                    && let Some((a2, b2)) = extract_linear(arena, lin_b, var)?
                {
                    let ratio = arena.div(a2, a)?;
                    let rb = arena.mul(ratio, b)?;
                    let diff_b = arena.sub(b2, rb)?;
                    if is_zero_exact(arena, diff_b)? {
                        let lg = arena.unary_fn(UnaryOp::Log, log_arg)?;
                        let res = if k_neg == -1 {
                            arena.unary_fn(UnaryOp::Log, lg)?
                        } else {
                            let new_k = arena.intern_int(k_neg + 1)?;
                            let lp = arena.pow(lg, new_k)?;
                            arena.div(lp, new_k)?
                        };
                        let scale = arena.div(coeff, ratio)?;
                        return Ok(RischOutcome::Solved(arena.mul(scale, res)?));
                    }
                }
            }
        }
    }

    // Pattern 3: `log(u(x))^k` for integer `k >= 1` and linear `u(x)`
    if let ExprNode::Pow { base, exp } = *arena.node(expr)
        && let Some(k) = num::as_i64(arena, exp)
        && k >= 1
        && let ExprNode::UnaryFn {
            op: UnaryOp::Log,
            arg,
        } = *arena.node(base)
        && let Some((a, _)) = extract_linear(arena, arg, var)?
    {
        let u_sym = arena.intern_symbol(
            "__rsym_log_u__",
            rsym_core::AssumptionBits::default_symbol(),
        )?;
        let inner = integrate_u_pow_log_pow(arena, u_sym, 0, k as u32)?;
        let back = arena.subs(inner, &[(u_sym, arg)], false)?;
        return Ok(RischOutcome::Solved(arena.div(back, a)?));
    }

    // Pattern 4: general `R(log(u(x))) * u'(x)/u(x)` via `t = log(u(x))`.
    let mut visited = rustc_hash::FxHashSet::default();
    let mut stack = vec![expr];
    let mut log_atoms = Vec::new();
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::UnaryFn {
                op: UnaryOp::Log,
                arg,
            } if depends_on(arena, arg, var) => {
                log_atoms.push((id, arg));
            }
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
            ExprNode::Mul { comm, .. } => {
                for p in arena.pow_terms(comm) {
                    stack.push(p.base);
                    stack.push(p.exp);
                }
            }
            _ => {}
        }
    }
    if log_atoms.len() == 1 {
        let (log_id, u) = log_atoms[0];
        let du = arena.diff(u, var)?;
        let du_over_u = arena.div(du, u)?;
        let q = arena.div(expr, du_over_u)?;
        let t_sym = arena.intern_symbol(
            "__rsym_log_t__",
            rsym_core::AssumptionBits::default_symbol(),
        )?;
        let q_sub = arena.subs(q, &[(log_id, t_sym)], false)?;
        let q_cancel = rsym_polys::expr_cancel(arena, q_sub).unwrap_or(q_sub);
        if !depends_on(arena, q_cancel, var)
            && let Some(ant_t) = try_integrate_rational(arena, q_cancel, t_sym)?
        {
            let back = arena.subs(ant_t, &[(t_sym, log_id)], false)?;
            return Ok(RischOutcome::Solved(back));
        }
    }
    Ok(RischOutcome::Unknown)
}

/// Closed-form recurrence for `∫ u^n * log(u)^k du` (`n in Z`, `k >= 1`).
fn integrate_u_pow_log_pow(
    arena: &mut Arena,
    u: ExprId,
    n: i64,
    k: u32,
) -> Result<ExprId, IntegrateError> {
    let lg = arena.unary_fn(UnaryOp::Log, u)?;
    if n == -1 {
        let kp1 = arena.intern_int((k + 1) as i64)?;
        let num_e = arena.pow(lg, kp1)?;
        return Ok(arena.div(num_e, kp1)?);
    }
    // `∫ u^n * log(u)^k du = u^(n+1)/(n+1) * log(u)^k - k/(n+1) * ∫ u^n * log(u)^(k-1) du`
    let np1 = arena.intern_int(n + 1)?;
    let u_np1 = arena.pow(u, np1)?;
    let mut terms = Vec::with_capacity((k + 1) as usize);
    let one = arena.intern_int(1)?;
    let mut coeff = arena.div(one, np1)?;
    for j in (0..=k).rev() {
        let lg_p = if j == 0 {
            one
        } else if j == 1 {
            lg
        } else {
            let ji = arena.intern_int(j as i64)?;
            arena.pow(lg, ji)?
        };
        terms.push(arena.mul_many(&[coeff, u_np1, lg_p])?);
        if j > 0 {
            let neg_j = arena.intern_int(-(j as i64))?;
            let step = arena.div(neg_j, np1)?;
            coeff = arena.mul(coeff, step)?;
        }
    }
    Ok(arena.add_many(&terms)?)
}

/// Fast Liouville non-elementary recognition for canonical killer integrands:
/// - `sin(a*x+b)/(c*x+d)`, `cos(a*x+b)/(c*x+d)` (`Si`, `Ci`)
/// - `x**x` (and non-constant `f(x)**g(x)`)
/// - `sqrt(Q(x))` / `1/sqrt(Q(x))` with square-free polynomial `Q(x)` of `deg >= 3`
fn is_known_nonelementary(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<bool, IntegrateError> {
    // `x**x` or `f(x)**g(x)` with non-constant base and exponent.
    if let ExprNode::Pow { base, exp } = *arena.node(expr) {
        if depends_on(arena, base, var) && depends_on(arena, exp, var) {
            return Ok(true);
        }
        // `Q(x)^(±1/2)` for square-free polynomial `Q` of degree >= 3.
        if let Some((num_e, den_e)) = num::as_small_rat(arena, exp)
            && den_e == 2
            && (num_e == 1 || num_e == -1)
            && let Ok((q_qq, _)) = expr_to_dup_qq(arena, base, Some(var))
            && q_qq.degree() >= 3
        {
            let (_, sqf) = q_qq.sqf_list();
            if sqf.iter().all(|(_, m)| *m == 1) {
                return Ok(true);
            }
        }
    }

    // `sin(a*x+b)/(c*x+d)` or `cos(a*x+b)/(c*x+d)`
    if let ExprNode::Mul { comm, noncomm, .. } = *arena.node(expr)
        && noncomm.is_empty()
    {
        let pts = arena.pow_terms(comm).to_vec();
        if pts.len() == 2 {
            let mut trig_lin = false;
            let mut inv_lin = false;
            for p in &pts {
                if num::is_exact_one(arena, p.exp)
                    && let ExprNode::UnaryFn {
                        op: UnaryOp::Sin | UnaryOp::Cos,
                        arg,
                    } = *arena.node(p.base)
                    && extract_linear(arena, arg, var)?.is_some()
                {
                    trig_lin = true;
                }
                if num::is_exact_neg_one(arena, p.exp)
                    && extract_linear(arena, p.base, var)?.is_some()
                {
                    inv_lin = true;
                }
            }
            if trig_lin && inv_lin {
                return Ok(true);
            }
        }
    }

    // `exp(-x^2)` or `exp(p(x))` with `deg(p) >= 2` already handled by `try_risch_exp`.
    let _ = expand;
    Ok(false)
}

fn dup_qq_coeff(p: &DupQQ, i: usize) -> RBig {
    p.num
        .coeffs
        .get(i)
        .map(|c| RBig::from_parts(c.clone(), p.den.clone()))
        .unwrap_or(RBig::ZERO)
}

fn dup_qq_deriv(p: &DupQQ) -> DupQQ {
    DupQQ {
        num: p.num.deriv(),
        den: p.den.clone(),
    }
    .normalize()
}

fn scale_dup_qq(p: &DupQQ, q_const: &DupQQ) -> DupQQ {
    let c = dup_qq_coeff(q_const, 0);
    if c == RBig::ZERO {
        return DupQQ::zero();
    }
    p.mul(&DupQQ::from_rbig(RBig::ONE / c))
}

#[allow(dead_code)]
fn _unused_ibig(_: IBig) {}
