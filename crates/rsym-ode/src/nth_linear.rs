//! Constant-coefficient $n$-th order linear ODEs (homogeneous basis via 4A `roots`,
//! undetermined coefficients with exact resonance `x^s`, and variation of parameters
//! via 3A `DomainMatrix` Wronskian + 4B `integrate`) + Cauchy–Euler equations.

use rsym_core::{Arena, AssumptionBits, ExprId, ExprNode, MathConst, UnaryOp, num};
use rsym_integrate::expr_poly::{
    depends_on, eval_poly_expr, extract_linear, is_zero_exact, split_by_i, try_expr_poly_in_var,
};
use rsym_integrate::{IntegrateBudget, integrate, is_unevaluated_integral};
use rsym_matrices::{DenseMatrix, det, lu_solve};
use rsym_polys::{expand, expr_cancel};
use rsym_simplify::{PowCombine, SimplifyConfig, powsimp, simplify, trigsimp};
use rsym_solvers::{SymSet, linsolve_matrix, poly_roots};
use rustc_hash::FxHashMap;

use crate::classify::{extract_linear_ode, fresh_constants};
use crate::error::OdeError;

/// Solves a linear ODE of order `n >= 2` (constant-coefficient or Cauchy–Euler).
pub fn solve_nth_linear(
    arena: &mut Arena,
    alg_ode: ExprId,
    func: ExprId,
    var: ExprId,
    deriv_syms: &[ExprId],
) -> Result<(ExprId, ExprId), OdeError> {
    let Some((coeffs, rhs)) = extract_linear_ode(arena, alg_ode, deriv_syms)? else {
        return Err(OdeError::NotImplemented(
            "nonlinear or non-linearizable higher-order ODE is not yet supported".into(),
        ));
    };
    let n = coeffs.len() - 1;
    let lead = coeffs[n];
    let mut norm_c = Vec::with_capacity(n + 1);
    for &c in &coeffs {
        let q = arena.div(c, lead)?;
        norm_c.push(expr_cancel(arena, q).unwrap_or(q));
    }
    let rhs_raw = arena.div(rhs, lead)?;
    let g_norm = expr_cancel(arena, rhs_raw).unwrap_or(rhs_raw);

    // 1. Constant-coefficient linear ODE.
    if norm_c.iter().all(|&c| !depends_on(arena, c, var)) {
        let consts = fresh_constants(arena, alg_ode, n)?;
        let sol = solve_const_coeff(arena, &norm_c, g_norm, var, &consts)?;
        return Ok((func, sol));
    }

    // 2. Cauchy–Euler ODE: `a_k / a_n == c_k * x^(k - n)` with all `c_k` free of `x`.
    if let Some(euler_c) = try_extract_cauchy_euler(arena, &norm_c, var)? {
        let t_sym = arena.intern_symbol("__rsym_euler_t__", AssumptionBits::default_symbol())?;
        // Convert `sum c_k * prod_{j=0}^{k-1} (theta - j)` to constant-coeff poly in `theta`.
        let mut theta_poly: Vec<ExprId> = vec![arena.intern_int(0)?; n + 1];
        let one = arena.intern_int(1)?;
        for (k, &ck) in euler_c.iter().enumerate() {
            if is_zero_exact(arena, ck)? {
                continue;
            }
            // Falling factorial polynomial `theta * (theta - 1) * ... * (theta - k + 1)`
            let mut ff = vec![one];
            for j in 0..k {
                let neg_j = arena.intern_int(-(j as i64))?;
                let lin = vec![neg_j, one];
                ff = rsym_integrate::expr_poly::poly_mul(arena, &ff, &lin)?;
            }
            for (deg, &fc) in ff.iter().enumerate() {
                let add = arena.mul(ck, fc)?;
                theta_poly[deg] = arena.add(theta_poly[deg], add)?;
            }
        }
        // `g_t = g(exp(t)) * exp(n*t)` (since `g_norm = g(x) / a_n(x)` where `a_n = c_n*x^n`).
        let exp_t = arena.unary_fn(UnaryOp::Exp, t_sym)?;
        let g_sub = arena.subs(g_norm, &[(var, exp_t)], false)?;
        let n_id = arena.intern_int(n as i64)?;
        let xn_t = arena.pow(exp_t, n_id)?;
        let g_t_raw = arena.mul(g_sub, xn_t)?;
        let g_t = simplify_exp_of_t(arena, g_t_raw, t_sym)?;

        let consts = fresh_constants(arena, alg_ode, n)?;
        let sol_t = solve_const_coeff(arena, &theta_poly, g_t, t_sym, &consts)?;
        let log_x = arena.unary_fn(UnaryOp::Log, var)?;
        let sol_x_raw = arena.subs(sol_t, &[(t_sym, log_x)], false)?;
        let sol_x = rewrite_exp_r_log_x(arena, sol_x_raw, var)?;
        return Ok((func, simplify(arena, sol_x, SimplifyConfig::default()).unwrap_or(sol_x)));
    }

    Err(OdeError::NotImplemented(
        "variable-coefficient higher-order ODE (non Cauchy-Euler) is not yet supported".into(),
    ))
}

/// Checks if `norm_c[k] == c_k * var^(k - n)` for all `k` with `c_k` independent of `var`.
fn try_extract_cauchy_euler(
    arena: &mut Arena,
    norm_c: &[ExprId],
    var: ExprId,
) -> Result<Option<Vec<ExprId>>, OdeError> {
    let n = norm_c.len() - 1;
    let mut out = Vec::with_capacity(n + 1);
    for (k, &ck_norm) in norm_c.iter().enumerate() {
        let shift = arena.intern_int((n - k) as i64)?;
        let x_pow = arena.pow(var, shift)?;
        let prod = arena.mul(ck_norm, x_pow)?;
        let c_k = expr_cancel(arena, prod).unwrap_or(prod);
        if depends_on(arena, c_k, var) {
            return Ok(None);
        }
        out.push(c_k);
    }
    Ok(Some(out))
}

fn simplify_exp_of_t(arena: &mut Arena, expr: ExprId, t_sym: ExprId) -> Result<ExprId, OdeError> {
    let s = powsimp(arena, expr, PowCombine::All, true).unwrap_or(expr);
    let mut cur = s;
    let exp_t = arena.unary_fn(UnaryOp::Exp, t_sym)?;
    let log_exp_t = arena.unary_fn(UnaryOp::Log, exp_t)?;
    cur = arena.subs(cur, &[(log_exp_t, t_sym)], false)?;
    // Rewrite `exp(t)^k -> exp(k*t)`
    cur = rewrite_pow_of_exp(arena, cur)?;
    Ok(simplify(arena, cur, SimplifyConfig::default()).unwrap_or(cur))
}

fn rewrite_pow_of_exp(arena: &mut Arena, root: ExprId) -> Result<ExprId, OdeError> {
    match *arena.node(root) {
        ExprNode::Pow { base, exp } => {
            if let ExprNode::UnaryFn {
                op: UnaryOp::Exp,
                arg,
            } = *arena.node(base)
            {
                let prod = arena.mul(exp, arg)?;
                return Ok(arena.unary_fn(UnaryOp::Exp, prod)?);
            }
            Ok(root)
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } if noncomm.is_empty() => {
            let mut args = vec![coeff];
            let mut changed = false;
            for p in arena.pow_terms(comm).to_vec() {
                if let ExprNode::UnaryFn {
                    op: UnaryOp::Exp,
                    arg,
                } = *arena.node(p.base)
                {
                    let prod = arena.mul(p.exp, arg)?;
                    args.push(arena.unary_fn(UnaryOp::Exp, prod)?);
                    changed = true;
                } else {
                    args.push(arena.pow(p.base, p.exp)?);
                }
            }
            if changed {
                Ok(arena.mul_many(&args)?)
            } else {
                Ok(root)
            }
        }
        ExprNode::Add { coeff, terms } => {
            let mut args = vec![coeff];
            let mut changed = false;
            for t in arena.add_terms(terms).to_vec() {
                let nt = rewrite_pow_of_exp(arena, t.term)?;
                changed |= nt != t.term;
                args.push(arena.mul(t.coeff, nt)?);
            }
            if changed {
                Ok(arena.add_many(&args)?)
            } else {
                Ok(root)
            }
        }
        _ => Ok(root),
    }
}

fn rewrite_exp_r_log_x(arena: &mut Arena, root: ExprId, var: ExprId) -> Result<ExprId, OdeError> {
    let log_x = arena.unary_fn(UnaryOp::Log, var)?;
    match *arena.node(root) {
        ExprNode::UnaryFn {
            op: UnaryOp::Exp,
            arg,
        } => {
            if arg == log_x {
                return Ok(var);
            }
            if let ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } = *arena.node(arg)
                && noncomm.is_empty()
            {
                let mut has_log_x = false;
                let mut rest = vec![coeff];
                for p in arena.pow_terms(comm).to_vec() {
                    if p.base == log_x && num::is_exact_one(arena, p.exp) {
                        has_log_x = true;
                    } else {
                        rest.push(arena.pow(p.base, p.exp)?);
                    }
                }
                if has_log_x {
                    let r_exp = arena.mul_many(&rest)?;
                    if !depends_on(arena, r_exp, var) {
                        return Ok(arena.pow(var, r_exp)?);
                    }
                }
            }
            Ok(root)
        }
        ExprNode::Add { coeff, terms } => {
            let mut args = vec![coeff];
            let mut changed = false;
            for t in arena.add_terms(terms).to_vec() {
                let nt = rewrite_exp_r_log_x(arena, t.term, var)?;
                changed |= nt != t.term;
                args.push(arena.mul(t.coeff, nt)?);
            }
            if changed {
                Ok(arena.add_many(&args)?)
            } else {
                Ok(root)
            }
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } if noncomm.is_empty() => {
            let mut args = vec![coeff];
            let mut changed = false;
            for p in arena.pow_terms(comm).to_vec() {
                let nb = rewrite_exp_r_log_x(arena, p.base, var)?;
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
            let nb = rewrite_exp_r_log_x(arena, base, var)?;
            if nb != base {
                Ok(arena.pow(nb, exp)?)
            } else {
                Ok(root)
            }
        }
        _ => Ok(root),
    }
}

fn solve_const_coeff(
    arena: &mut Arena,
    coeffs: &[ExprId],
    g_norm: ExprId,
    var: ExprId,
    consts: &[ExprId],
) -> Result<ExprId, OdeError> {
    let n = coeffs.len() - 1;
    let lam = arena.intern_symbol("__rsym_ode_lam__", AssumptionBits::default_symbol())?;
    let char_poly = eval_poly_expr(arena, coeffs, lam)?;
    let roots = poly_roots(arena, char_poly, lam)?;

    let mut basis: Vec<ExprId> = Vec::with_capacity(n);
    for (r, mult) in roots {
        let Some((re, im)) = split_by_i(arena, r)? else {
            return Err(OdeError::NotImplemented(
                "could not separate real/imaginary parts of characteristic root".into(),
            ));
        };
        if is_zero_exact(arena, im)? {
            for k in 0..mult {
                let xk = if k == 0 {
                    arena.intern_int(1)?
                } else {
                    let ki = arena.intern_int(k as i64)?;
                    arena.pow(var, ki)?
                };
                let rv = arena.mul(re, var)?;
                let er = arena.unary_fn(UnaryOp::Exp, rv)?;
                basis.push(arena.mul(xk, er)?);
            }
        } else if is_positive_real_expr(arena, im) {
            let ax = arena.mul(re, var)?;
            let eax = arena.unary_fn(UnaryOp::Exp, ax)?;
            let bx = arena.mul(im, var)?;
            let cb = arena.unary_fn(UnaryOp::Cos, bx)?;
            let sb = arena.unary_fn(UnaryOp::Sin, bx)?;
            for k in 0..mult {
                let xk = if k == 0 {
                    arena.intern_int(1)?
                } else {
                    let ki = arena.intern_int(k as i64)?;
                    arena.pow(var, ki)?
                };
                let t_cos = arena.mul_many(&[xk, eax, cb])?;
                let t_sin = arena.mul_many(&[xk, eax, sb])?;
                basis.push(t_cos);
                basis.push(t_sin);
            }
        }
    }

    if basis.len() != n {
        return Err(OdeError::NotImplemented(format!(
            "characteristic polynomial yielded {} of {n} independent basis functions",
            basis.len()
        )));
    }

    let mut hom_terms = Vec::with_capacity(n);
    for (&ci, &ui) in consts.iter().zip(basis.iter()) {
        hom_terms.push(arena.mul(ci, ui)?);
    }
    let y_h = arena.add_many(&hom_terms)?;

    if is_zero_exact(arena, g_norm)? {
        return Ok(y_h);
    }

    // Non-homogeneous particular solution: try Undetermined Coefficients first,
    // then Variation of Parameters (Wronskian via Phase 3A `DenseMatrix` + Phase 4B `integrate`).
    let g_exp = expand(arena, g_norm).unwrap_or(g_norm);
    let pieces: Vec<ExprId> = match *arena.node(g_exp) {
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
        _ => vec![g_exp],
    };

    let mut y_p_terms = Vec::with_capacity(pieces.len());
    for piece in pieces {
        if let Some(yp) = try_undetermined_coeffs(arena, coeffs, piece, var)? {
            y_p_terms.push(yp);
        } else if let Some(yp) = variation_of_parameters(arena, &basis, piece, var)? {
            y_p_terms.push(yp);
        } else {
            return Err(OdeError::NotImplemented(format!(
                "could not find particular solution for forcing term {}",
                arena.display_expr(piece)
            )));
        }
    }
    let y_p = arena.add_many(&y_p_terms)?;
    let full = arena.add(y_h, y_p)?;
    let t_s = trigsimp(arena, full).unwrap_or(full);
    Ok(simplify(arena, t_s, SimplifyConfig::default()).unwrap_or(t_s))
}

fn is_positive_real_expr(arena: &Arena, expr: ExprId) -> bool {
    let empty = FxHashMap::default();
    if let Some(z) = rsym_solvers::eval::eval_complex_f64(arena, expr, &empty) {
        return z.1.abs() < 1e-10 && z.0 > 1e-12;
    }
    false
}

/// Computes exact resonance multiplicity `s` of `alpha + I*beta` in characteristic poly `coeffs`.
fn root_multiplicity(
    arena: &mut Arena,
    coeffs: &[ExprId],
    alpha: ExprId,
    beta: ExprId,
) -> Result<usize, OdeError> {
    let i_unit = arena.intern_const(MathConst::I)?;
    let ib = arena.mul(i_unit, beta)?;
    let r = arena.add(alpha, ib)?;
    let mut cur = coeffs.to_vec();
    let mut mult = 0usize;
    while !cur.is_empty() {
        let mut val = arena.intern_int(0)?;
        let mut rp = arena.intern_int(1)?;
        for &c in &cur {
            let term = arena.mul(c, rp)?;
            val = arena.add(val, term)?;
            rp = arena.mul(rp, r)?;
        }
        let val_e = expand(arena, val).unwrap_or(val);
        if is_zero_exact(arena, val_e)? {
            mult += 1;
            let mut deriv = Vec::with_capacity(cur.len().saturating_sub(1));
            for (k, &ck) in cur.iter().enumerate().skip(1) {
                let ki = arena.intern_int(k as i64)?;
                deriv.push(arena.mul(ck, ki)?);
            }
            cur = deriv;
        } else {
            break;
        }
    }
    Ok(mult)
}

/// Undetermined coefficients for forcing terms of the form
/// `P_d(x) * exp(alpha*x) * {1, cos(beta*x), sin(beta*x)}` with exact resonance `x^s`.
fn try_undetermined_coeffs(
    arena: &mut Arena,
    coeffs: &[ExprId],
    piece: ExprId,
    var: ExprId,
) -> Result<Option<ExprId>, OdeError> {
    let zero = arena.intern_int(0)?;
    let one = arena.intern_int(1)?;

    let Some((alpha, beta, deg, is_trig)) = classify_uc_forcing(arena, piece, var)? else {
        return Ok(None);
    };
    if deg > 8 {
        return Ok(None);
    }
    let s = root_multiplicity(arena, coeffs, alpha, beta)?;
    let eax = if is_zero_exact(arena, alpha)? {
        one
    } else {
        let ax = arena.mul(alpha, var)?;
        arena.unary_fn(UnaryOp::Exp, ax)?
    };
    let xs = if s == 0 {
        one
    } else {
        let si = arena.intern_int(s as i64)?;
        arena.pow(var, si)?
    };

    if !is_trig {
        // Pure polynomial * exp: ansatz `sum_{k=0}^deg c_k * x^(s+k) * exp(alpha*x)`.
        let n_unk = deg + 1;
        let mut syms = Vec::with_capacity(n_unk);
        let mut basis = Vec::with_capacity(n_unk);
        for k in 0..n_unk {
            syms.push(arena.intern_symbol(
                &format!("__rsym_uc_a{k}__"),
                AssumptionBits::default_symbol(),
            )?);
            let ek = arena.intern_int((s + k) as i64)?;
            let xk = arena.pow(var, ek)?;
            basis.push(arena.mul(xk, eax)?);
        }
        let target_raw = arena.div(piece, eax)?;
        let target_c_e = expr_cancel(arena, target_raw).unwrap_or(target_raw);
        let target = expand(arena, target_c_e)?;
        let Some(target_c) = try_expr_poly_in_var(arena, target, var)? else {
            return Ok(None);
        };
        let mut cols: Vec<Vec<ExprId>> = Vec::with_capacity(n_unk);
        let mut max_rows = target_c.len();
        for &bk in &basis {
            let lb = apply_const_coeff_op(arena, coeffs, bk, var)?;
            let lb_div = arena.div(lb, eax)?;
            let lb_c_e = expr_cancel(arena, lb_div).unwrap_or(lb_div);
            let lb_e = expand(arena, lb_c_e)?;
            let Some(lc) = try_expr_poly_in_var(arena, lb_e, var)? else {
                return Ok(None);
            };
            max_rows = max_rows.max(lc.len());
            cols.push(lc);
        }
        let mut a_flat = Vec::with_capacity(max_rows * n_unk);
        let mut b_flat = Vec::with_capacity(max_rows);
        for r in 0..max_rows {
            for col in &cols {
                a_flat.push(col.get(r).copied().unwrap_or(zero));
            }
            b_flat.push(target_c.get(r).copied().unwrap_or(zero));
        }
        let mat_a = DenseMatrix::new(max_rows, n_unk, a_flat)?;
        let mat_b = DenseMatrix::new(max_rows, 1, b_flat)?;
        let Ok(SymSet::FiniteTupleSet(tuples)) = linsolve_matrix(arena, &mat_a, &mat_b, &syms)
        else {
            return Ok(None);
        };
        let Some(first) = tuples.first() else {
            return Ok(None);
        };
        let mut terms = Vec::with_capacity(n_unk);
        for (&cv, &bk) in first.iter().zip(basis.iter()) {
            let mut val = cv;
            for &sym in &syms {
                val = arena.subs(val, &[(sym, zero)], false)?;
            }
            if !is_zero_exact(arena, val)? {
                terms.push(arena.mul(val, bk)?);
            }
        }
        let _ = xs;
        return Ok(Some(if terms.is_empty() {
            zero
        } else {
            arena.add_many(&terms)?
        }));
    }

    // Trig forcing: `x^s * (A(x)*cos(beta*x) + B(x)*sin(beta*x)) * exp(alpha*x)`.
    let bx = arena.mul(beta, var)?;
    let cb = arena.unary_fn(UnaryOp::Cos, bx)?;
    let sb = arena.unary_fn(UnaryOp::Sin, bx)?;
    let n_half = deg + 1;
    let n_unk = 2 * n_half;
    let mut syms = Vec::with_capacity(n_unk);
    let mut basis = Vec::with_capacity(n_unk);
    for k in 0..n_half {
        syms.push(arena.intern_symbol(
            &format!("__rsym_uc_c{k}__"),
            AssumptionBits::default_symbol(),
        )?);
        let ek = arena.intern_int((s + k) as i64)?;
        let xk = arena.pow(var, ek)?;
        basis.push(arena.mul_many(&[xk, eax, cb])?);
    }
    for k in 0..n_half {
        syms.push(arena.intern_symbol(
            &format!("__rsym_uc_s{k}__"),
            AssumptionBits::default_symbol(),
        )?);
        let ek = arena.intern_int((s + k) as i64)?;
        let xk = arena.pow(var, ek)?;
        basis.push(arena.mul_many(&[xk, eax, sb])?);
    }

    let target_raw = arena.div(piece, eax)?;
    let target_c_e = expr_cancel(arena, target_raw).unwrap_or(target_raw);
    let target = expand(arena, target_c_e)?;
    let Some((t_cos, t_sin)) = split_cos_sin_polys(arena, target, cb, sb, var)? else {
        return Ok(None);
    };
    let mut cos_cols = Vec::with_capacity(n_unk);
    let mut sin_cols = Vec::with_capacity(n_unk);
    let mut max_c = t_cos.len();
    let mut max_s = t_sin.len();
    for &bk in &basis {
        let lb = apply_const_coeff_op(arena, coeffs, bk, var)?;
        let lb_div = arena.div(lb, eax)?;
        let lb_c_e = expr_cancel(arena, lb_div).unwrap_or(lb_div);
        let lb_e = expand(arena, lb_c_e)?;
        let Some((lc, ls)) = split_cos_sin_polys(arena, lb_e, cb, sb, var)? else {
            return Ok(None);
        };
        max_c = max_c.max(lc.len());
        max_s = max_s.max(ls.len());
        cos_cols.push(lc);
        sin_cols.push(ls);
    }

    let n_rows = max_c + max_s;
    let mut a_flat = Vec::with_capacity(n_rows * n_unk);
    let mut b_flat = Vec::with_capacity(n_rows);
    for r in 0..max_c {
        for col in &cos_cols {
            a_flat.push(col.get(r).copied().unwrap_or(zero));
        }
        b_flat.push(t_cos.get(r).copied().unwrap_or(zero));
    }
    for r in 0..max_s {
        for col in &sin_cols {
            a_flat.push(col.get(r).copied().unwrap_or(zero));
        }
        b_flat.push(t_sin.get(r).copied().unwrap_or(zero));
    }

    let mat_a = DenseMatrix::new(n_rows, n_unk, a_flat)?;
    let mat_b = DenseMatrix::new(n_rows, 1, b_flat)?;
    let Ok(SymSet::FiniteTupleSet(tuples)) = linsolve_matrix(arena, &mat_a, &mat_b, &syms) else {
        return Ok(None);
    };
    let Some(first) = tuples.first() else {
        return Ok(None);
    };
    let mut terms = Vec::with_capacity(n_unk);
    for (&cv, &bk) in first.iter().zip(basis.iter()) {
        let mut val = cv;
        for &sym in &syms {
            val = arena.subs(val, &[(sym, zero)], false)?;
        }
        if !is_zero_exact(arena, val)? {
            terms.push(arena.mul(val, bk)?);
        }
    }
    let _ = xs;
    Ok(Some(if terms.is_empty() {
        zero
    } else {
        arena.add_many(&terms)?
    }))
}

fn classify_uc_forcing(
    arena: &mut Arena,
    piece: ExprId,
    var: ExprId,
) -> Result<Option<(ExprId, ExprId, usize, bool)>, OdeError> {
    let zero = arena.intern_int(0)?;
    if !depends_on(arena, piece, var) {
        return Ok(Some((zero, zero, 0, false)));
    }
    if let Some(pc) = try_expr_poly_in_var(arena, piece, var)? {
        return Ok(Some((zero, zero, pc.len().saturating_sub(1), false)));
    }
    let ExprNode::Mul {
        coeff: _,
        comm,
        noncomm,
    } = *arena.node(piece)
    else {
        match *arena.node(piece) {
            ExprNode::UnaryFn {
                op: UnaryOp::Exp,
                arg,
            } => {
                if let Some((a, _)) = extract_linear(arena, arg, var)? {
                    return Ok(Some((a, zero, 0, false)));
                }
            }
            ExprNode::UnaryFn {
                op: UnaryOp::Cos | UnaryOp::Sin,
                arg,
            } => {
                if let Some((w, b)) = extract_linear(arena, arg, var)?
                    && is_zero_exact(arena, b)?
                {
                    return Ok(Some((zero, w, 0, true)));
                }
            }
            _ => {}
        }
        return Ok(None);
    };
    if !noncomm.is_empty() {
        return Ok(None);
    }
    let mut alpha = zero;
    let mut beta: Option<ExprId> = None;
    let mut deg = 0usize;
    for p in arena.pow_terms(comm).to_vec() {
        if !depends_on(arena, p.base, var) {
            continue;
        }
        if p.base == var {
            let Some(e) = num::as_i64(arena, p.exp) else {
                return Ok(None);
            };
            if e < 0 {
                return Ok(None);
            }
            deg += e as usize;
            continue;
        }
        if num::is_exact_one(arena, p.exp)
            && let ExprNode::UnaryFn { op, arg } = *arena.node(p.base)
        {
            match op {
                UnaryOp::Exp => {
                    let Some((a, _)) = extract_linear(arena, arg, var)? else {
                        return Ok(None);
                    };
                    alpha = arena.add(alpha, a)?;
                }
                UnaryOp::Cos | UnaryOp::Sin => {
                    let Some((w, b)) = extract_linear(arena, arg, var)? else {
                        return Ok(None);
                    };
                    if !is_zero_exact(arena, b)? || beta.is_some() {
                        return Ok(None);
                    }
                    beta = Some(w);
                }
                _ => return Ok(None),
            }
            continue;
        }
        return Ok(None);
    }
    if let Some(b) = beta {
        Ok(Some((alpha, b, deg, true)))
    } else {
        Ok(Some((alpha, zero, deg, false)))
    }
}

#[allow(clippy::type_complexity)]
fn split_cos_sin_polys(
    arena: &mut Arena,
    expr: ExprId,
    cb: ExprId,
    sb: ExprId,
    var: ExprId,
) -> Result<Option<(Vec<ExprId>, Vec<ExprId>)>, OdeError> {
    let one = arena.intern_int(1)?;
    let ex = expand(arena, expr).unwrap_or(expr);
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
        _ => vec![ex],
    };
    let mut cos_parts = Vec::new();
    let mut sin_parts = Vec::new();
    for it in items {
        if it == cb {
            cos_parts.push(one);
            continue;
        }
        if it == sb {
            sin_parts.push(one);
            continue;
        }
        if let ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } = *arena.node(it)
            && noncomm.is_empty()
        {
            let mut is_c = false;
            let mut is_s = false;
            let mut rest = vec![coeff];
            for p in arena.pow_terms(comm).to_vec() {
                if p.base == cb && num::is_exact_one(arena, p.exp) {
                    is_c = true;
                } else if p.base == sb && num::is_exact_one(arena, p.exp) {
                    is_s = true;
                } else {
                    rest.push(arena.pow(p.base, p.exp)?);
                }
            }
            if is_c && !is_s {
                cos_parts.push(arena.mul_many(&rest)?);
                continue;
            }
            if is_s && !is_c {
                sin_parts.push(arena.mul_many(&rest)?);
                continue;
            }
        }
        return Ok(None);
    }
    let cos_e = if cos_parts.is_empty() {
        arena.intern_int(0)?
    } else {
        arena.add_many(&cos_parts)?
    };
    let sin_e = if sin_parts.is_empty() {
        arena.intern_int(0)?
    } else {
        arena.add_many(&sin_parts)?
    };
    let Some(cp) = try_expr_poly_in_var(arena, cos_e, var)? else {
        return Ok(None);
    };
    let Some(sp) = try_expr_poly_in_var(arena, sin_e, var)? else {
        return Ok(None);
    };
    Ok(Some((cp, sp)))
}

fn apply_const_coeff_op(
    arena: &mut Arena,
    coeffs: &[ExprId],
    y: ExprId,
    var: ExprId,
) -> Result<ExprId, OdeError> {
    let mut cur = y;
    let mut terms = Vec::with_capacity(coeffs.len());
    for &ck in coeffs {
        if !is_zero_exact(arena, ck)? {
            terms.push(arena.mul(ck, cur)?);
        }
        cur = arena.diff(cur, var)?;
    }
    Ok(if terms.is_empty() {
        arena.intern_int(0)?
    } else {
        arena.add_many(&terms)?
    })
}

/// Variation of parameters using Phase 3A `DenseMatrix` Wronskian & Phase 4B `integrate`.
fn variation_of_parameters(
    arena: &mut Arena,
    basis: &[ExprId],
    g_piece: ExprId,
    var: ExprId,
) -> Result<Option<ExprId>, OdeError> {
    let n = basis.len();
    let zero = arena.intern_int(0)?;
    let mut w_data = vec![zero; n * n];
    for c in 0..n {
        let mut cur = basis[c];
        for r in 0..n {
            w_data[r * n + c] = cur;
            if r + 1 < n {
                cur = arena.diff(cur, var)?;
            }
        }
    }
    let w_mat = DenseMatrix::new(n, n, w_data)?;
    let mut rhs = vec![zero; n];
    rhs[n - 1] = g_piece;
    let rhs_mat = DenseMatrix::new(n, 1, rhs)?;

    let v_primes: Vec<ExprId> = match lu_solve(arena, &w_mat, &rhs_mat) {
        Ok(sol_mat) => sol_mat.data,
        Err(_) => {
            // Fallback: Cramer's rule with `trigsimp` on determinant (catches `cos^2 + sin^2 == 1`).
            let d_raw = det(arena, &w_mat)?;
            let d_simp = trigsimp(arena, d_raw).unwrap_or(d_raw);
            if is_zero_exact(arena, d_simp)? {
                return Ok(None);
            }
            let mut out = Vec::with_capacity(n);
            for col in 0..n {
                let mut m_data = w_mat.data.clone();
                for r in 0..n {
                    m_data[r * n + col] = if r + 1 == n { g_piece } else { zero };
                }
                let m = DenseMatrix::new(n, n, m_data)?;
                let dm = det(arena, &m)?;
                let dc = trigsimp(arena, dm).unwrap_or(zero);
                out.push(arena.div(dc, d_simp)?);
            }
            out
        }
    };

    let budget = IntegrateBudget::default();
    let mut sum_terms = Vec::with_capacity(n);
    for (i, &vpi) in v_primes.iter().enumerate() {
        let vp_s = trigsimp(arena, vpi).unwrap_or(vpi);
        let vp_c = expr_cancel(arena, vp_s).unwrap_or(vp_s);
        let vi = integrate(arena, vp_c, var, budget)?;
        if is_unevaluated_integral(arena, vi) {
            return Ok(None);
        }
        sum_terms.push(arena.mul(vi, basis[i])?);
    }
    Ok(Some(arena.add_many(&sum_terms)?))
}
