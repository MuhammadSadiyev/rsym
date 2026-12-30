//! Risch–Norman heuristic integrator (`heurisch`) backed by Phase 3A `DomainMatrix` /
//! Phase 4A `linsolve` with strict DoS budgets (`max_heurisch_terms`, `max_heurisch_dim`).

use rsym_core::{Arena, AssumptionBits, ExprId, ExprNode, UnaryOp, num};
use rsym_matrices::DenseMatrix;
use rsym_polys::{expand, expr_cancel, expr_factor_list, expr_together};
use rsym_solvers::{SymSet, linsolve_matrix};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::{IntegrateBudget, IntegrateError};
use crate::expr_poly::{as_fraction, depends_on, is_zero_exact, verify_derivative_numeric};

/// Attempts Risch–Norman heuristic integration on `expr` w.r.t. `var`.
///
/// Builds a rational ansatz `U(t)/V(t) + sum_j d_j * log(H_j(t))` over differential
/// closure components `t = (var, f_1, ..., f_n)` and solves the resulting linear system
/// using `rsym_solvers::linsolve_matrix`.
pub fn try_heurisch(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    budget: IntegrateBudget,
) -> Result<Option<ExprId>, IntegrateError> {
    if !depends_on(arena, expr, var) {
        return Ok(Some(arena.mul(expr, var)?));
    }

    // 1. Collect differential closure components (small, bounded!).
    let mut comps: Vec<ExprId> = vec![var];
    if !collect_components(arena, expr, var, &mut comps, 6)? {
        return Ok(None);
    }
    if comps.len() == 1 || comps.len() > 6 {
        return Ok(None);
    }

    // 2. Create dummy variables `t_0..t_n` and compute derivatives `D_i(t) = df_i/dx`.
    let n = comps.len();
    let mut t_syms: Vec<ExprId> = Vec::with_capacity(n);
    let mut fwd_map: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let mut rev_pairs: Vec<(ExprId, ExprId)> = Vec::with_capacity(n);
    for (i, &fi) in comps.iter().enumerate() {
        let ts = arena.intern_symbol(
            &format!("__rsym_h_t{i}__"),
            AssumptionBits::default_symbol(),
        )?;
        t_syms.push(ts);
        fwd_map.insert(fi, ts);
        rev_pairs.push((ts, fi));
    }

    let mut derivs: Vec<ExprId> = Vec::with_capacity(n);
    for &fi in &comps {
        let df = arena.diff(fi, var)?;
        let df_t = arena.xreplace(df, &fwd_map)?;
        if depends_on(arena, df_t, var) {
            // Component set is not differentially closed.
            return Ok(None);
        }
        derivs.push(df_t);
    }

    let expr_t = arena.xreplace(expr, &fwd_map)?;
    if depends_on(arena, expr_t, var) {
        return Ok(None);
    }
    let expr_t = expr_together(arena, expr_t).unwrap_or(expr_t);
    let (p_num, q_den) = as_fraction(arena, expr_t)?;

    // 3. Build candidate denominator `V(t)` and logarithmic arguments `H_j(t)`.
    let one = arena.intern_int(1)?;
    let zero = arena.intern_int(0)?;
    let mut log_args: Vec<ExprId> = Vec::new();
    let mut v_factors: Vec<ExprId> = Vec::new();

    if !num::is_exact_one(arena, q_den) {
        if let Ok((_, facs)) = expr_factor_list(arena, q_den) {
            for (fac, mult) in facs {
                if !contains_any(arena, fac, &t_syms) {
                    continue;
                }
                if !log_args.contains(&fac) {
                    log_args.push(fac);
                }
                // Check if `fac` is an exponential-like factor (or repeated).
                let is_exp_like = t_syms.iter().enumerate().any(|(i, &ti)| {
                    fac == ti
                        && matches!(
                            arena.node(comps[i]),
                            ExprNode::UnaryFn {
                                op: UnaryOp::Exp,
                                ..
                            }
                        )
                });
                let v_mult = if is_exp_like {
                    mult
                } else {
                    mult.saturating_sub(1)
                };
                if v_mult > 0 {
                    let fp = if v_mult == 1 {
                        fac
                    } else {
                        let ve = arena.intern_int(v_mult as i64)?;
                        arena.pow(fac, ve)?
                    };
                    v_factors.push(fp);
                }
            }
        } else {
            return Ok(None);
        }
    }

    // Add denominators of `derivs` to candidate logs.
    for &di in &derivs {
        let (_, dm) = as_fraction(arena, di)?;
        if !num::is_exact_one(arena, dm) && contains_any(arena, dm, &t_syms) && !log_args.contains(&dm)
        {
            log_args.push(dm);
        }
    }
    if log_args.len() > 8 {
        return Ok(None);
    }

    let v_den = if v_factors.is_empty() {
        one
    } else {
        let vm = arena.mul_many(&v_factors)?;
        expand(arena, vm)?
    };

    // 4. Determine per-variable degree bounds for numerator `U(t)`.
    let mut deg_bounds: Vec<usize> = Vec::with_capacity(n);
    for (i, &ti) in t_syms.iter().enumerate() {
        let dp = max_deg_in_var(arena, p_num, ti);
        let dq = max_deg_in_var(arena, q_den, ti);
        let dv = max_deg_in_var(arena, v_den, ti);
        let extra = match arena.node(comps[i]) {
            ExprNode::UnaryFn {
                op: UnaryOp::Exp, ..
            } => 1,
            _ => 2,
        };
        let bound = dp.saturating_sub(dq).max(0) + dv + extra;
        deg_bounds.push(bound.min(4));
    }

    // Enumerate monomials of `U(t)` within total-degree & DoS budgets.
    let total_deg_cap: usize = deg_bounds.iter().sum::<usize>().min(5);
    let mut monoms: Vec<Vec<usize>> = Vec::new();
    let mut cur = vec![0usize; n];
    enum_monoms(0, &deg_bounds, total_deg_cap, &mut cur, &mut monoms, budget.max_heurisch_dim);
    let n_u = monoms.len();
    let n_l = log_args.len();
    let n_unk = n_u + n_l;
    if n_unk == 0 || n_unk > budget.max_heurisch_dim || n_u > budget.max_heurisch_terms {
        return Ok(None);
    }

    // 5. Build symbolic derivative of ansatz `U(t)/V(t) + sum d_j * log(H_j(t))`.
    //    Compute basis derivatives `b_k(t)` directly (avoids building giant ansatz!).
    let mut basis_derivs: Vec<ExprId> = Vec::with_capacity(n_unk);
    for m in &monoms {
        let mut fac_m = Vec::new();
        for (i, &e) in m.iter().enumerate() {
            if e == 1 {
                fac_m.push(t_syms[i]);
            } else if e > 1 {
                let ei = arena.intern_int(e as i64)?;
                fac_m.push(arena.pow(t_syms[i], ei)?);
            }
        }
        let m_expr = if fac_m.is_empty() {
            one
        } else {
            arena.mul_many(&fac_m)?
        };
        let term = arena.div(m_expr, v_den)?;
        let d_term = chain_diff(arena, term, &t_syms, &derivs)?;
        basis_derivs.push(d_term);
    }
    for &hj in &log_args {
        let dh = chain_diff(arena, hj, &t_syms, &derivs)?;
        basis_derivs.push(arena.div(dh, hj)?);
    }

    // Clear common denominator: multiply `sum c_k * b_k - expr_t` by `lcm_den`.
    let mut common_den = q_den;
    let two = arena.intern_int(2)?;
    let dv_v = arena.pow(v_den, two)?;
    common_den = rsym_polys::expr_lcm(arena, common_den, dv_v).unwrap_or(common_den);
    for &hj in &log_args {
        common_den = rsym_polys::expr_lcm(arena, common_den, hj).unwrap_or(common_den);
    }
    for &di in &derivs {
        let (_, dm) = as_fraction(arena, di)?;
        if !num::is_exact_one(arena, dm) {
            common_den = rsym_polys::expr_lcm(arena, common_den, dm).unwrap_or(common_den);
        }
    }

    // Extract monomial coefficient rows for `b_k * common_den` and `expr_t * common_den`.
    let rhs_poly_raw = arena.mul(expr_t, common_den)?;
    let rhs_c = expr_cancel(arena, rhs_poly_raw).unwrap_or(rhs_poly_raw);
    let rhs_poly = expand(arena, rhs_c)?;
    let mut rhs_map: FxHashMap<Vec<u16>, ExprId> = FxHashMap::default();
    if !extract_monom_coeffs(arena, rhs_poly, &t_syms, &mut rhs_map)? {
        return Ok(None);
    }

    let mut row_keys: Vec<Vec<u16>> = rhs_map.keys().cloned().collect();
    let mut basis_maps: Vec<FxHashMap<Vec<u16>, ExprId>> = Vec::with_capacity(n_unk);
    for &bk in &basis_derivs {
        let bk_raw = arena.mul(bk, common_den)?;
        let bk_c = expr_cancel(arena, bk_raw).unwrap_or(bk_raw);
        let bk_poly = expand(arena, bk_c)?;
        let mut bm: FxHashMap<Vec<u16>, ExprId> = FxHashMap::default();
        if !extract_monom_coeffs(arena, bk_poly, &t_syms, &mut bm)? {
            return Ok(None);
        }
        for key in bm.keys() {
            if !row_keys.contains(key) {
                row_keys.push(key.clone());
            }
        }
        basis_maps.push(bm);
    }

    if row_keys.is_empty() || row_keys.len() > 256 {
        return Ok(None);
    }

    // Build `A * c = b` and solve via Phase 4A `linsolve_matrix` (Phase 3A Bareiss!).
    let n_rows = row_keys.len();
    let mut a_flat = Vec::with_capacity(n_rows * n_unk);
    let mut b_flat = Vec::with_capacity(n_rows);
    for rk in &row_keys {
        for bm in &basis_maps {
            a_flat.push(bm.get(rk).copied().unwrap_or(zero));
        }
        b_flat.push(rhs_map.get(rk).copied().unwrap_or(zero));
    }

    let mat_a = DenseMatrix::new(n_rows, n_unk, a_flat)?;
    let mat_b = DenseMatrix::new(n_rows, 1, b_flat)?;
    let unk_syms: Vec<ExprId> = (0..n_unk)
        .map(|i| {
            arena.intern_symbol(
                &format!("__rsym_h_c{i}__"),
                AssumptionBits::default_symbol(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;

    let Ok(sol) = linsolve_matrix(arena, &mat_a, &mat_b, &unk_syms) else {
        return Ok(None);
    };
    let SymSet::FiniteTupleSet(tuples) = sol else {
        return Ok(None);
    };
    let Some(tuple) = tuples.first() else {
        return Ok(None);
    };

    // Set any free parameters to zero for the simplest antiderivative.
    let mut c_vals = Vec::with_capacity(n_unk);
    for &v in tuple {
        let mut cur_v = v;
        for &us in &unk_syms {
            cur_v = arena.subs(cur_v, &[(us, zero)], false)?;
        }
        c_vals.push(cur_v);
    }

    // Assemble `F(t) = U(t)/V(t) + sum d_j * log(H_j(t))`.
    let mut u_terms = Vec::new();
    for (k, m) in monoms.iter().enumerate() {
        let ck = c_vals[k];
        if is_zero_exact(arena, ck)? {
            continue;
        }
        let mut fac_m = vec![ck];
        for (i, &e) in m.iter().enumerate() {
            if e == 1 {
                fac_m.push(t_syms[i]);
            } else if e > 1 {
                let ei = arena.intern_int(e as i64)?;
                fac_m.push(arena.pow(t_syms[i], ei)?);
            }
        }
        u_terms.push(arena.mul_many(&fac_m)?);
    }

    let mut out_terms = Vec::new();
    if !u_terms.is_empty() {
        let u_expr = arena.add_many(&u_terms)?;
        out_terms.push(arena.div(u_expr, v_den)?);
    }
    for (j, &hj) in log_args.iter().enumerate() {
        let dj = c_vals[n_u + j];
        if is_zero_exact(arena, dj)? {
            continue;
        }
        let lg = arena.unary_fn(UnaryOp::Log, hj)?;
        out_terms.push(arena.mul(dj, lg)?);
    }

    if out_terms.is_empty() {
        return Ok(None);
    }
    let res_t = arena.add_many(&out_terms)?;
    let res = arena.subs(res_t, &rev_pairs, true)?;

    // Strictly verify `diff(res, var) == expr` before returning!
    if verify_derivative_numeric(arena, res, expr, var) {
        Ok(Some(res))
    } else {
        Ok(None)
    }
}

fn collect_components(
    arena: &mut Arena,
    root: ExprId,
    var: ExprId,
    comps: &mut Vec<ExprId>,
    max_comps: usize,
) -> Result<bool, IntegrateError> {
    let mut visited = FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        if comps.len() > max_comps {
            return Ok(false);
        }
        match *arena.node(id) {
            ExprNode::UnaryFn { op, arg } if depends_on(arena, arg, var) => {
                match op {
                    UnaryOp::Exp
                    | UnaryOp::Log
                    | UnaryOp::Sin
                    | UnaryOp::Cos
                    | UnaryOp::Tan
                    | UnaryOp::Sinh
                    | UnaryOp::Cosh
                    | UnaryOp::Tanh
                    | UnaryOp::Atan
                    | UnaryOp::Asin
                    | UnaryOp::Acos => {
                        if !comps.contains(&id) {
                            comps.push(id);
                        }
                        // Close trig/hyp pairs!
                        match op {
                            UnaryOp::Sin => {
                                let p = arena.unary_fn(UnaryOp::Cos, arg)?;
                                if !comps.contains(&p) {
                                    comps.push(p);
                                }
                            }
                            UnaryOp::Cos => {
                                let p = arena.unary_fn(UnaryOp::Sin, arg)?;
                                if !comps.contains(&p) {
                                    comps.push(p);
                                }
                            }
                            UnaryOp::Sinh => {
                                let p = arena.unary_fn(UnaryOp::Cosh, arg)?;
                                if !comps.contains(&p) {
                                    comps.push(p);
                                }
                            }
                            UnaryOp::Cosh => {
                                let p = arena.unary_fn(UnaryOp::Sinh, arg)?;
                                if !comps.contains(&p) {
                                    comps.push(p);
                                }
                            }
                            _ => {}
                        }
                        stack.push(arg);
                    }
                    _ => return Ok(false),
                }
            }
            ExprNode::NaryFn { .. } => return Ok(false),
            ExprNode::Pow { base, exp } => {
                if depends_on(arena, base, var) && num::as_i64(arena, exp).is_none() {
                    return Ok(false);
                }
                if depends_on(arena, exp, var) {
                    return Ok(false);
                }
                stack.push(base);
            }
            ExprNode::Add { terms, .. } => {
                for t in arena.add_terms(terms) {
                    stack.push(t.term);
                }
            }
            ExprNode::Mul { comm, noncomm, .. } => {
                if !noncomm.is_empty() {
                    return Ok(false);
                }
                for p in arena.pow_terms(comm) {
                    stack.push(p.base);
                    stack.push(p.exp);
                }
            }
            _ => {}
        }
    }
    Ok(true)
}

fn chain_diff(
    arena: &mut Arena,
    expr: ExprId,
    t_syms: &[ExprId],
    derivs: &[ExprId],
) -> Result<ExprId, IntegrateError> {
    let mut sum = Vec::new();
    for (&ti, &di) in t_syms.iter().zip(derivs.iter()) {
        let pd = arena.diff(expr, ti)?;
        if !num::is_exact_zero(arena, pd) {
            sum.push(arena.mul(pd, di)?);
        }
    }
    if sum.is_empty() {
        Ok(arena.intern_int(0)?)
    } else {
        Ok(arena.add_many(&sum)?)
    }
}

fn contains_any(arena: &Arena, root: ExprId, syms: &[ExprId]) -> bool {
    syms.iter().any(|&s| depends_on(arena, root, s))
}

fn max_deg_in_var(arena: &Arena, expr: ExprId, var: ExprId) -> usize {
    let mut best = 0usize;
    let items: Vec<ExprId> = match *arena.node(expr) {
        ExprNode::Add { coeff, terms } => {
            let mut v = vec![coeff];
            for t in arena.add_terms(terms) {
                v.push(t.term);
            }
            v
        }
        _ => vec![expr],
    };
    for it in items {
        let mut d = 0usize;
        if it == var {
            d = 1;
        } else if let ExprNode::Pow { base, exp } = *arena.node(it)
            && base == var
            && let Some(e) = num::as_i64(arena, exp)
            && e > 0
        {
            d = e as usize;
        } else if let ExprNode::Mul { comm, .. } = *arena.node(it) {
            for p in arena.pow_terms(comm) {
                if p.base == var
                    && let Some(e) = num::as_i64(arena, p.exp)
                    && e > 0
                {
                    d += e as usize;
                }
            }
        }
        best = best.max(d);
    }
    best
}

fn enum_monoms(
    idx: usize,
    bounds: &[usize],
    rem_deg: usize,
    cur: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
    cap: usize,
) {
    if out.len() >= cap {
        return;
    }
    if idx == bounds.len() {
        out.push(cur.clone());
        return;
    }
    let hi = bounds[idx].min(rem_deg);
    for e in 0..=hi {
        cur[idx] = e;
        enum_monoms(idx + 1, bounds, rem_deg - e, cur, out, cap);
        if out.len() >= cap {
            return;
        }
    }
    cur[idx] = 0;
}

fn extract_monom_coeffs(
    arena: &mut Arena,
    expr: ExprId,
    t_syms: &[ExprId],
    out: &mut FxHashMap<Vec<u16>, ExprId>,
) -> Result<bool, IntegrateError> {
    if num::is_exact_zero(arena, expr) {
        return Ok(true);
    }
    let items: Vec<ExprId> = match *arena.node(expr) {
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
        _ => vec![expr],
    };

    let n = t_syms.len();
    for item in items {
        let mut exps = vec![0u16; n];
        let mut c_parts = Vec::new();
        if let Some(pos) = t_syms.iter().position(|&s| s == item) {
            exps[pos] = 1;
            c_parts.push(arena.intern_int(1)?);
        } else if let ExprNode::Pow { base, exp } = *arena.node(item) {
            if let Some(pos) = t_syms.iter().position(|&s| s == base) {
                let Some(e) = num::as_i64(arena, exp) else {
                    return Ok(false);
                };
                if e < 0 || e > u16::MAX as i64 {
                    return Ok(false);
                }
                exps[pos] = e as u16;
                c_parts.push(arena.intern_int(1)?);
            } else if contains_any(arena, item, t_syms) {
                return Ok(false);
            } else {
                c_parts.push(item);
            }
        } else if let ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } = *arena.node(item)
            && noncomm.is_empty()
        {
            c_parts.push(coeff);
            for p in arena.pow_terms(comm).to_vec() {
                if let Some(pos) = t_syms.iter().position(|&s| s == p.base) {
                    let Some(e) = num::as_i64(arena, p.exp) else {
                        return Ok(false);
                    };
                    if e < 0 || e > u16::MAX as i64 {
                        return Ok(false);
                    }
                    exps[pos] += e as u16;
                } else {
                    let fac = if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    };
                    if contains_any(arena, fac, t_syms) {
                        return Ok(false);
                    }
                    c_parts.push(fac);
                }
            }
        } else if contains_any(arena, item, t_syms) {
            return Ok(false);
        } else {
            c_parts.push(item);
        }

        let c = arena.mul_many(&c_parts)?;
        if let Some(prev) = out.get(&exps).copied() {
            let sum = arena.add(prev, c)?;
            if num::is_exact_zero(arena, sum) {
                out.remove(&exps);
            } else {
                out.insert(exps, sum);
            }
        } else {
            out.insert(exps, c);
        }
    }
    Ok(true)
}
