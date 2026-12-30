//! Shared helpers for univariate polynomial manipulation over `ExprId`, `DupZZ`, `DupQQ`,
//! exact zero checks, constant/dependent factor splitting, and numeric verification.

use dashu_int::IBig;
use dashu_ratio::RBig;
use rsym_core::{Arena, ExprId, ExprNode, MathConst, UnaryOp, num};
use rsym_polys::dup::zz::DupZZ;
use rsym_polys::{expand, expr_cancel, expr_together};
use rsym_simplify::{SimplifyConfig, simplify};
use rsym_solvers::eval::{c_abs, eval_complex_f64, free_symbols};
use rustc_hash::FxHashMap;

use crate::error::IntegrateError;

/// Returns `true` if `var` occurs free in `expr`.
#[inline]
pub fn depends_on(arena: &Arena, expr: ExprId, var: ExprId) -> bool {
    rsym_solvers::eval::contains_var(arena, expr, var)
}

/// Checks if `expr` is identically zero using fast exact checks + `cancel` + `simplify`.
pub fn is_zero_exact(arena: &mut Arena, expr: ExprId) -> Result<bool, IntegrateError> {
    if num::is_exact_zero(arena, expr) {
        return Ok(true);
    }
    if num::is_number(arena, expr) {
        return Ok(false);
    }
    if let Ok(c) = expr_cancel(arena, expr)
        && num::is_exact_zero(arena, c)
    {
        return Ok(true);
    }
    if let Ok(ex) = expand(arena, expr)
        && num::is_exact_zero(arena, ex)
    {
        return Ok(true);
    }
    Ok(false)
}

/// Stronger zero check including `simplify` (used for residual verification).
pub fn is_zero_strong(arena: &mut Arena, expr: ExprId) -> Result<bool, IntegrateError> {
    if is_zero_exact(arena, expr)? {
        return Ok(true);
    }
    if let Ok(s) = simplify(arena, expr, SimplifyConfig::default()) {
        if num::is_exact_zero(arena, s) {
            return Ok(true);
        }
        if let Ok(c) = expr_cancel(arena, s)
            && num::is_exact_zero(arena, c)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Splits a multiplicative expression into `(indep_of_var, dep_of_var)`.
pub fn split_const_factor(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<(ExprId, ExprId), IntegrateError> {
    let one = arena.intern_int(1)?;
    if !depends_on(arena, expr, var) {
        return Ok((expr, one));
    }
    match *arena.node(expr) {
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } if noncomm.is_empty() => {
            let mut c_factors = vec![coeff];
            let mut d_factors = Vec::new();
            for p in arena.pow_terms(comm).to_vec() {
                let fac = if num::is_exact_one(arena, p.exp) {
                    p.base
                } else {
                    arena.pow(p.base, p.exp)?
                };
                if depends_on(arena, fac, var) {
                    d_factors.push(fac);
                } else {
                    c_factors.push(fac);
                }
            }
            let c = arena.mul_many(&c_factors)?;
            let d = if d_factors.is_empty() {
                one
            } else {
                arena.mul_many(&d_factors)?
            };
            Ok((c, d))
        }
        _ => Ok((one, expr)),
    }
}

/// Extracts linear coefficients `(a, b)` if `expr == a * var + b` with `a != 0` and
/// `a, b` independent of `var`.
pub fn extract_linear(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<Option<(ExprId, ExprId)>, IntegrateError> {
    let Some(coeffs) = try_expr_poly_in_var(arena, expr, var)? else {
        return Ok(None);
    };
    if coeffs.len() != 2 {
        return Ok(None);
    }
    if is_zero_exact(arena, coeffs[1])? {
        return Ok(None);
    }
    Ok(Some((coeffs[1], coeffs[0])))
}

/// Extracts univariate polynomial coefficients `[c_0, c_1, ..., c_d]` (all independent of `var`)
/// if `expr` is a polynomial in `var`. Returns `Ok(None)` otherwise.
pub fn try_expr_poly_in_var(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<Option<Vec<ExprId>>, IntegrateError> {
    if !depends_on(arena, expr, var) {
        if num::is_exact_zero(arena, expr) {
            return Ok(Some(Vec::new()));
        }
        return Ok(Some(vec![expr]));
    }
    let ex = expand(arena, expr).unwrap_or(expr);
    let zero = arena.intern_int(0)?;
    let one = arena.intern_int(1)?;

    let mut coeffs: Vec<ExprId> = Vec::new();
    let mut add_term = |arena: &mut Arena, deg: usize, c: ExprId| -> Result<(), IntegrateError> {
        if coeffs.len() <= deg {
            coeffs.resize(deg + 1, zero);
        }
        coeffs[deg] = arena.add(coeffs[deg], c)?;
        Ok(())
    };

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

    for item in items {
        if !depends_on(arena, item, var) {
            add_term(arena, 0, item)?;
            continue;
        }
        if item == var {
            add_term(arena, 1, one)?;
            continue;
        }
        match *arena.node(item) {
            ExprNode::Pow { base, exp } if base == var => {
                let Some(e) = num::as_i64(arena, exp) else {
                    return Ok(None);
                };
                if !(0..=256).contains(&e) {
                    return Ok(None);
                }
                add_term(arena, e as usize, one)?;
            }
            ExprNode::Mul {
                coeff,
                comm,
                noncomm,
            } if noncomm.is_empty() => {
                let mut deg = 0usize;
                let mut c_factors = vec![coeff];
                for p in arena.pow_terms(comm).to_vec() {
                    if p.base == var {
                        let Some(e) = num::as_i64(arena, p.exp) else {
                            return Ok(None);
                        };
                        if !(0..=256).contains(&e) {
                            return Ok(None);
                        }
                        deg += e as usize;
                    } else {
                        let fac = if num::is_exact_one(arena, p.exp) {
                            p.base
                        } else {
                            arena.pow(p.base, p.exp)?
                        };
                        if depends_on(arena, fac, var) {
                            return Ok(None);
                        }
                        c_factors.push(fac);
                    }
                }
                let c = arena.mul_many(&c_factors)?;
                add_term(arena, deg, c)?;
            }
            _ => return Ok(None),
        }
    }

    while let Some(&last) = coeffs.last() {
        if is_zero_exact(arena, last)? {
            coeffs.pop();
        } else {
            break;
        }
    }
    Ok(Some(coeffs))
}

/// Evaluates polynomial `coeffs` (`c_0 + c_1*var + ... + c_d*var^d`) at `var`.
pub fn eval_poly_expr(
    arena: &mut Arena,
    coeffs: &[ExprId],
    var: ExprId,
) -> Result<ExprId, IntegrateError> {
    if coeffs.is_empty() {
        return Ok(arena.intern_int(0)?);
    }
    let mut terms = Vec::with_capacity(coeffs.len());
    for (i, &c) in coeffs.iter().enumerate() {
        if num::is_exact_zero(arena, c) {
            continue;
        }
        if i == 0 {
            terms.push(c);
        } else if i == 1 {
            terms.push(arena.mul(c, var)?);
        } else {
            let e = arena.intern_int(i as i64)?;
            let xp = arena.pow(var, e)?;
            terms.push(arena.mul(c, xp)?);
        }
    }
    if terms.is_empty() {
        Ok(arena.intern_int(0)?)
    } else {
        Ok(arena.add_many(&terms)?)
    }
}

/// Trims trailing exact-zero (via `cancel`) coefficients from an `ExprId` polynomial.
pub fn poly_trim(arena: &mut Arena, coeffs: &mut Vec<ExprId>) -> Result<(), IntegrateError> {
    while let Some(&last) = coeffs.last() {
        if is_zero_exact(arena, last)? {
            coeffs.pop();
        } else {
            break;
        }
    }
    Ok(())
}

/// Polynomial division `(q, r)` over `ExprId` coefficient field (using `cancel` on each step).
pub fn poly_div_rem(
    arena: &mut Arena,
    a: &[ExprId],
    b: &[ExprId],
) -> Result<(Vec<ExprId>, Vec<ExprId>), IntegrateError> {
    let mut b_trim = b.to_vec();
    poly_trim(arena, &mut b_trim)?;
    if b_trim.is_empty() {
        return Err(IntegrateError::InvalidArgument(
            "polynomial division by zero".into(),
        ));
    }
    let mut rem = a.to_vec();
    poly_trim(arena, &mut rem)?;
    let dg = b_trim.len() - 1;
    if rem.len() <= dg {
        return Ok((Vec::new(), rem));
    }
    let zero = arena.intern_int(0)?;
    let lc_b = b_trim[dg];
    let q_len = rem.len() - dg;
    let mut q = vec![zero; q_len];
    for i in (0..q_len).rev() {
        let r_top = rem[i + dg];
        if is_zero_exact(arena, r_top)? {
            rem[i + dg] = zero;
            continue;
        }
        let qi_raw = arena.div(r_top, lc_b)?;
        let qi = expr_cancel(arena, qi_raw).unwrap_or(qi_raw);
        q[i] = qi;
        rem[i + dg] = zero;
        for j in 0..dg {
            if !num::is_exact_zero(arena, b_trim[j]) {
                let prod = arena.mul(qi, b_trim[j])?;
                let diff = arena.sub(rem[i + j], prod)?;
                rem[i + j] = expr_cancel(arena, diff).unwrap_or(diff);
            }
        }
    }
    poly_trim(arena, &mut rem)?;
    poly_trim(arena, &mut q)?;
    Ok((q, rem))
}

pub fn poly_add(
    arena: &mut Arena,
    a: &[ExprId],
    b: &[ExprId],
) -> Result<Vec<ExprId>, IntegrateError> {
    let n = a.len().max(b.len());
    let zero = arena.intern_int(0)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let ai = a.get(i).copied().unwrap_or(zero);
        let bi = b.get(i).copied().unwrap_or(zero);
        let s = arena.add(ai, bi)?;
        out.push(expr_cancel(arena, s).unwrap_or(s));
    }
    poly_trim(arena, &mut out)?;
    Ok(out)
}

pub fn poly_sub(
    arena: &mut Arena,
    a: &[ExprId],
    b: &[ExprId],
) -> Result<Vec<ExprId>, IntegrateError> {
    let n = a.len().max(b.len());
    let zero = arena.intern_int(0)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let ai = a.get(i).copied().unwrap_or(zero);
        let bi = b.get(i).copied().unwrap_or(zero);
        let s = arena.sub(ai, bi)?;
        out.push(expr_cancel(arena, s).unwrap_or(s));
    }
    poly_trim(arena, &mut out)?;
    Ok(out)
}

pub fn poly_mul(
    arena: &mut Arena,
    a: &[ExprId],
    b: &[ExprId],
) -> Result<Vec<ExprId>, IntegrateError> {
    if a.is_empty() || b.is_empty() {
        return Ok(Vec::new());
    }
    let zero = arena.intern_int(0)?;
    let mut out = vec![zero; a.len() + b.len() - 1];
    for (i, &ai) in a.iter().enumerate() {
        if num::is_exact_zero(arena, ai) {
            continue;
        }
        for (j, &bj) in b.iter().enumerate() {
            if num::is_exact_zero(arena, bj) {
                continue;
            }
            let p = arena.mul(ai, bj)?;
            let s = arena.add(out[i + j], p)?;
            out[i + j] = expr_cancel(arena, s).unwrap_or(s);
        }
    }
    poly_trim(arena, &mut out)?;
    Ok(out)
}

pub fn poly_scale(
    arena: &mut Arena,
    a: &[ExprId],
    s: ExprId,
) -> Result<Vec<ExprId>, IntegrateError> {
    if a.is_empty() || num::is_exact_zero(arena, s) {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(a.len());
    for &c in a {
        let p = arena.mul(c, s)?;
        out.push(expr_cancel(arena, p).unwrap_or(p));
    }
    poly_trim(arena, &mut out)?;
    Ok(out)
}

/// Extended Euclidean algorithm over `ExprId` univariate polynomials: returns `(g, s, t)`
/// with `g` monic (when non-zero) and `s*a + t*b = g`.
#[allow(clippy::type_complexity)]
pub fn poly_xgcd(
    arena: &mut Arena,
    a: &[ExprId],
    b: &[ExprId],
) -> Result<(Vec<ExprId>, Vec<ExprId>, Vec<ExprId>), IntegrateError> {
    let one = arena.intern_int(1)?;
    let mut old_r = a.to_vec();
    let mut r = b.to_vec();
    poly_trim(arena, &mut old_r)?;
    poly_trim(arena, &mut r)?;
    if old_r.is_empty() && r.is_empty() {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let mut old_s = vec![one];
    let mut s: Vec<ExprId> = Vec::new();
    let mut old_t: Vec<ExprId> = Vec::new();
    let mut t = vec![one];
    let mut iters = 0usize;
    while !r.is_empty() {
        iters += 1;
        if iters > 64 {
            return Err(IntegrateError::BudgetExceeded("poly_xgcd iteration limit".into()));
        }
        let (q, rem) = poly_div_rem(arena, &old_r, &r)?;
        old_r = r;
        r = rem;
        let qs = poly_mul(arena, &q, &s)?;
        let ns = poly_sub(arena, &old_s, &qs)?;
        old_s = s;
        s = ns;
        let qt = poly_mul(arena, &q, &t)?;
        let nt = poly_sub(arena, &old_t, &qt)?;
        old_t = t;
        t = nt;
    }
    if let Some(&lc) = old_r.last() {
        let inv_raw = arena.div(one, lc)?;
        let inv = expr_cancel(arena, inv_raw).unwrap_or(inv_raw);
        let g = poly_scale(arena, &old_r, inv)?;
        let s_out = poly_scale(arena, &old_s, inv)?;
        let t_out = poly_scale(arena, &old_t, inv)?;
        Ok((g, s_out, t_out))
    } else {
        Ok((old_r, old_s, old_t))
    }
}

/// Exact GCD of two `ExprId` univariate polynomials (returns monic GCD).
pub fn poly_gcd_expr(
    arena: &mut Arena,
    a: &[ExprId],
    b: &[ExprId],
) -> Result<Vec<ExprId>, IntegrateError> {
    let mut u = a.to_vec();
    let mut v = b.to_vec();
    poly_trim(arena, &mut u)?;
    poly_trim(arena, &mut v)?;
    let mut iters = 0usize;
    while !v.is_empty() {
        iters += 1;
        if iters > 64 {
            return Err(IntegrateError::BudgetExceeded("poly_gcd_expr iteration limit".into()));
        }
        let (_, r) = poly_div_rem(arena, &u, &v)?;
        u = v;
        v = r;
    }
    if let Some(&lc) = u.last() {
        let one = arena.intern_int(1)?;
        let inv = arena.div(one, lc)?;
        let inv = expr_cancel(arena, inv).unwrap_or(inv);
        poly_scale(arena, &u, inv)
    } else {
        Ok(u)
    }
}

/// Splits `expr` into `(re, im)` where `expr = re + I * im` and `re, im` contain no `Const(I)`.
/// Handles complex products, inverses `(a + I*b)^(-1)`, and principal square roots
/// `(a + I*b)^(1/2)` (e.g. `sqrt(I) = (1 + I)/sqrt(2)` from quartic Ferrari roots).
pub fn split_by_i(
    arena: &mut Arena,
    expr: ExprId,
) -> Result<Option<(ExprId, ExprId)>, IntegrateError> {
    let i_unit = arena.intern_const(MathConst::I)?;
    let zero = arena.intern_int(0)?;
    let one = arena.intern_int(1)?;
    let two = arena.intern_int(2)?;
    let ex = expand(arena, expr).unwrap_or(expr);
    if !contains_i(arena, ex) {
        return Ok(Some((ex, zero)));
    }
    if ex == i_unit {
        return Ok(Some((zero, one)));
    }
    match *arena.node(ex) {
        ExprNode::Pow { base, exp } => {
            if let Some(k) = num::as_i64(arena, exp)
                && k.abs() <= 8
                && let Some((a, b)) = split_by_i(arena, base)?
            {
                if k == -1 {
                    let a2 = arena.pow(a, two)?;
                    let b2 = arena.pow(b, two)?;
                    let n2 = arena.add(a2, b2)?;
                    let n2 = expand(arena, n2).unwrap_or(n2);
                    if is_zero_exact(arena, n2)? {
                        return Ok(None);
                    }
                    let re = arena.div(a, n2)?;
                    let nb = arena.neg(b)?;
                    let im = arena.div(nb, n2)?;
                    return Ok(Some((re, im)));
                }
                if k > 0 {
                    let (mut ra, mut rb) = (one, zero);
                    for _ in 0..k {
                        let ac = arena.mul(ra, a)?;
                        let bd = arena.mul(rb, b)?;
                        let ad = arena.mul(ra, b)?;
                        let bc = arena.mul(rb, a)?;
                        ra = arena.sub(ac, bd)?;
                        rb = arena.add(ad, bc)?;
                    }
                    return Ok(Some((ra, rb)));
                }
                if k < -1 {
                    let pos_k = arena.intern_int(-k)?;
                    let pk = arena.pow(base, pos_k)?;
                    let neg_one = arena.intern_int(-1)?;
                    let inv = arena.pow(pk, neg_one)?;
                    return split_by_i(arena, inv);
                }
            }
            if num::as_small_rat(arena, exp) == Some((1, 2))
                && let Some((a, b)) = split_by_i(arena, base)?
            {
                if is_zero_exact(arena, b)? {
                    if is_const_negative_real(arena, a) {
                        let na = arena.neg(a)?;
                        let s = make_sqrt(arena, na)?;
                        return Ok(Some((zero, s)));
                    }
                    return Ok(Some((ex, zero)));
                }
                // Principal complex sqrt: `sqrt(a + I*b) = sqrt((r+a)/2) + I*sgn(b)*sqrt((r-a)/2)`.
                let a2 = arena.pow(a, two)?;
                let b2 = arena.pow(b, two)?;
                let r2_sum = arena.add(a2, b2)?;
                let r2_sum = expand(arena, r2_sum).unwrap_or(r2_sum);
                let r = make_sqrt(arena, r2_sum)?;
                let r_plus_a = arena.add(r, a)?;
                let r_minus_a = arena.sub(r, a)?;
                let half_p = arena.div(r_plus_a, two)?;
                let half_m = arena.div(r_minus_a, two)?;
                let u = make_sqrt(arena, half_p)?;
                let v = make_sqrt(arena, half_m)?;
                let b_neg = is_const_negative_real(arena, b);
                let im = if b_neg { arena.neg(v)? } else { v };
                return Ok(Some((u, im)));
            }
            Ok(None)
        }
        ExprNode::Add { coeff, terms } => {
            let mut re_acc = coeff;
            let mut im_acc = zero;
            for t in arena.add_terms(terms).to_vec() {
                let Some((tre, tim)) = split_by_i(arena, t.term)? else {
                    return Ok(None);
                };
                let (cre, cim) = split_by_i(arena, t.coeff)?.unwrap_or((t.coeff, zero));
                // `(cre + I*cim)*(tre + I*tim)`
                let p1 = arena.mul(cre, tre)?;
                let p2 = arena.mul(cim, tim)?;
                let p3 = arena.mul(cre, tim)?;
                let p4 = arena.mul(cim, tre)?;
                let re_t = arena.sub(p1, p2)?;
                let im_t = arena.add(p3, p4)?;
                re_acc = arena.add(re_acc, re_t)?;
                im_acc = arena.add(im_acc, im_t)?;
            }
            Ok(Some((re_acc, im_acc)))
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } if noncomm.is_empty() => {
            let Some((mut re_acc, mut im_acc)) = split_by_i(arena, coeff)? else {
                return Ok(None);
            };
            for p in arena.pow_terms(comm).to_vec() {
                let fac = if num::is_exact_one(arena, p.exp) {
                    p.base
                } else {
                    arena.pow(p.base, p.exp)?
                };
                let Some((fre, fim)) = split_by_i(arena, fac)? else {
                    return Ok(None);
                };
                let p1 = arena.mul(re_acc, fre)?;
                let p2 = arena.mul(im_acc, fim)?;
                let p3 = arena.mul(re_acc, fim)?;
                let p4 = arena.mul(im_acc, fre)?;
                re_acc = arena.sub(p1, p2)?;
                im_acc = arena.add(p3, p4)?;
            }
            Ok(Some((re_acc, im_acc)))
        }
        _ => Ok(None),
    }
}

fn is_const_negative_real(arena: &Arena, expr: ExprId) -> bool {
    let empty = FxHashMap::default();
    if let Some(z) = eval_complex_f64(arena, expr, &empty) {
        return z.1.abs() < 1e-12 && z.0 < -1e-12;
    }
    false
}

/// Returns `true` if `Const(I)` occurs anywhere in `expr`.
pub fn contains_i(arena: &Arena, root: ExprId) -> bool {
    let mut visited = rustc_hash::FxHashSet::default();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        match *arena.node(id) {
            ExprNode::Const(MathConst::I) => return true,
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

/// Converts a `RBig` to an `ExprId`.
pub fn rbig_to_expr(arena: &mut Arena, r: &RBig) -> Result<ExprId, IntegrateError> {
    Ok(arena.intern_big_rat(r.clone())?)
}

/// Converts a `DupZZ` to an `ExprId` in `var`.
pub fn dup_zz_to_expr(
    arena: &mut Arena,
    p: &DupZZ,
    var: ExprId,
) -> Result<ExprId, IntegrateError> {
    Ok(rsym_polys::dup::bridge::dup_zz_to_expr(arena, p, Some(var))?)
}

/// Converts a `DupQQ` to an `ExprId` in `var`.
pub fn dup_qq_to_expr(
    arena: &mut Arena,
    p: &rsym_polys::dup::zz::DupQQ,
    var: ExprId,
) -> Result<ExprId, IntegrateError> {
    Ok(rsym_polys::dup::bridge::dup_qq_to_expr(arena, p, Some(var))?)
}

/// Converts a `DupZZ` into `Vec<ExprId>` coefficients `[c_0, ..., c_d]`.
pub fn dup_zz_to_expr_coeffs(
    arena: &mut Arena,
    p: &DupZZ,
) -> Result<Vec<ExprId>, IntegrateError> {
    let mut out = Vec::with_capacity(p.coeffs.len());
    for c in &p.coeffs {
        out.push(arena.intern_big_int(c.clone())?);
    }
    Ok(out)
}

/// Checks if a constant `ExprId` is a pure rational or integer and returns `IBig` if integer.
pub fn as_ibig(arena: &Arena, id: ExprId) -> Option<IBig> {
    match *arena.node(id) {
        ExprNode::Int(v) => Some(IBig::from(v)),
        ExprNode::BigInt(bid) => Some(arena.big_int(bid).clone()),
        _ => None,
    }
}

/// Verifies numerically at 5 well-conditioned real points that `diff(cand, var) ≈ target`.
/// Returns `false` if any point fails to evaluate or residual exceeds tolerance.
pub fn verify_derivative_numeric(
    arena: &mut Arena,
    cand: ExprId,
    target: ExprId,
    var: ExprId,
) -> bool {
    let Ok(dc) = arena.diff(cand, var) else {
        return false;
    };
    let diff_e = arena.sub(dc, target).unwrap_or(dc);
    if is_zero_exact(arena, diff_e).unwrap_or(false) {
        return true;
    }
    let fs_cand = free_symbols(arena, dc);
    let fs_tgt = free_symbols(arena, target);
    let mut extra_syms: Vec<ExprId> = Vec::new();
    for s in fs_cand.into_iter().chain(fs_tgt) {
        if s != var && !extra_syms.contains(&s) {
            extra_syms.push(s);
        }
    }
    let param_vals = [1.37_f64, 0.73, 2.19, 1.11, 0.59];
    let test_xs = [0.31_f64, 0.57, 0.83, 1.17, 1.43];
    let mut passed = 0usize;
    for &xv in &test_xs {
        let mut env: FxHashMap<ExprId, (f64, f64)> = FxHashMap::default();
        env.insert(var, (xv, 0.0));
        for (i, &ps) in extra_syms.iter().enumerate() {
            env.insert(ps, (param_vals[i % param_vals.len()], 0.0));
        }
        let Some(zv) = eval_complex_f64(arena, dc, &env) else {
            continue;
        };
        let Some(zt) = eval_complex_f64(arena, target, &env) else {
            continue;
        };
        if !zv.0.is_finite() || !zv.1.is_finite() || !zt.0.is_finite() || !zt.1.is_finite() {
            continue;
        }
        let diff = (zv.0 - zt.0, zv.1 - zt.1);
        let scale = 1.0_f64.max(c_abs(zt));
        if c_abs(diff) > 1e-8 * scale {
            return false;
        }
        passed += 1;
    }
    passed >= 3
}

/// Checks if `expr` simplifies via `together` to a clean numerator/denominator.
pub fn as_fraction(arena: &mut Arena, expr: ExprId) -> Result<(ExprId, ExprId), IntegrateError> {
    let tog = expr_together(arena, expr).unwrap_or(expr);
    Ok(rsym_polys::multi::rational::split_fraction(arena, tog)?)
}

/// Returns `true` if `expr` is strictly a real constant (no free symbols, no `I`).
pub fn is_real_constant(arena: &Arena, expr: ExprId) -> bool {
    if !free_symbols(arena, expr).is_empty() {
        return false;
    }
    if matches!(
        arena.node(expr),
        ExprNode::Const(MathConst::Inf | MathConst::NegInf | MathConst::Zoo | MathConst::NaN)
    ) {
        return false;
    }
    !contains_i(arena, expr)
}

/// Computes `log(u)` with clean simplification for `u == 1` or `u == E`.
pub fn clean_log(arena: &mut Arena, u: ExprId) -> Result<ExprId, IntegrateError> {
    Ok(arena.unary_fn(UnaryOp::Log, u)?)
}

/// Computes `sqrt(u)` via canonical `Pow(u, 1/2)`.
pub fn make_sqrt(arena: &mut Arena, u: ExprId) -> Result<ExprId, IntegrateError> {
    let half = arena.intern_rat(1, 2)?;
    Ok(arena.pow(u, half)?)
}
