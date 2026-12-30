//! Exact polynomial root solver: linear, quadratic, Cardano cubic, Ferrari quartic,
//! and VCA real `CRootOf` fallback for irreducible degree `>= 5`.

use std::collections::BTreeMap;

use dashu_int::ops::{BitTest, SquareRoot};
use dashu_int::{IBig, UBig};
use rsym_core::{Arena, ExprId, ExprNode, MathConst, num};
use rsym_polys::dup::bridge::dup_zz_to_expr;
use rsym_polys::{expand, expr_cancel, expr_factor_list};
use rsym_simplify::{PowCombine, powsimp, radsimp};
use rustc_hash::FxHashMap;

use crate::error::SolverError;
use crate::eval::{const_expr_approx_eq, eval_complex_f64, free_symbols, is_definitely_real};
use crate::real_roots::isolate_real_roots_sqf;

/// Pulls out perfect-square integer factors and `-1 -> I` for exact integer/rational discriminants.
pub fn simplify_sqrt(arena: &mut Arena, disc: ExprId) -> Result<ExprId, SolverError> {
    let one = arena.intern_int(1)?;
    let extract_int_sqrt = |arena: &mut Arena, u: UBig| -> Result<(ExprId, ExprId), SolverError> {
        if u == UBig::ZERO {
            return Ok((arena.intern_int(0)?, one));
        }
        if u == UBig::ONE {
            return Ok((one, one));
        }
        let s = u.sqrt();
        if &s * &s == u {
            return Ok((arena.intern_big_int(IBig::from(s))?, one));
        }
        let mut out_sq = UBig::ONE;
        let mut rem = u;
        let mut p: u64 = 2;
        while p <= 10_000 {
            let p2 = UBig::from(p * p);
            if p2 > rem {
                break;
            }
            while (&rem % &p2) == UBig::ZERO {
                rem /= &p2;
                out_sq *= UBig::from(p);
            }
            p += if p == 2 { 1 } else { 2 };
        }
        let sq_id = arena.intern_big_int(IBig::from(out_sq))?;
        let rem_id = arena.intern_big_int(IBig::from(rem))?;
        Ok((sq_id, rem_id))
    };

    match *arena.node(disc) {
        ExprNode::Int(v) => {
            let neg = v < 0;
            let abs_u = UBig::from((v as i128).unsigned_abs());
            let (sq, rem) = extract_int_sqrt(arena, abs_u)?;
            let mut parts = vec![sq];
            if neg {
                parts.push(arena.intern_const(MathConst::I)?);
            }
            if !num::is_exact_one(arena, rem) {
                parts.push(arena.sqrt(rem)?);
            }
            Ok(arena.mul_many(&parts)?)
        }
        ExprNode::BigInt(bid) => {
            let b = arena.big_int(bid).clone();
            let neg = b < IBig::ZERO;
            let abs_u = if neg {
                UBig::try_from(-b).unwrap()
            } else {
                UBig::try_from(b).unwrap()
            };
            let (sq, rem) = extract_int_sqrt(arena, abs_u)?;
            let mut parts = vec![sq];
            if neg {
                parts.push(arena.intern_const(MathConst::I)?);
            }
            if !num::is_exact_one(arena, rem) {
                parts.push(arena.sqrt(rem)?);
            }
            Ok(arena.mul_many(&parts)?)
        }
        ExprNode::Rat { num: n, den: d } => {
            let neg = n < 0;
            let nu = UBig::from((n as i128).unsigned_abs());
            let du = UBig::from(d.get());
            let (sq, rem) = extract_int_sqrt(arena, nu * &du)?;
            let d_id = arena.intern_big_int(IBig::from(du))?;
            let coeff = arena.div(sq, d_id)?;
            let mut parts = vec![coeff];
            if neg {
                parts.push(arena.intern_const(MathConst::I)?);
            }
            if !num::is_exact_one(arena, rem) {
                parts.push(arena.sqrt(rem)?);
            }
            Ok(arena.mul_many(&parts)?)
        }
        ExprNode::BigRat(rid) => {
            let r = arena.big_rat(rid).clone();
            let (n, d) = r.into_parts();
            let neg = n < IBig::ZERO;
            let nu = if neg {
                UBig::try_from(-n).unwrap()
            } else {
                UBig::try_from(n).unwrap()
            };
            let (sq, rem) = extract_int_sqrt(arena, nu * &d)?;
            let d_id = arena.intern_big_int(IBig::from(d))?;
            let coeff = arena.div(sq, d_id)?;
            let mut parts = vec![coeff];
            if neg {
                parts.push(arena.intern_const(MathConst::I)?);
            }
            if !num::is_exact_one(arena, rem) {
                parts.push(arena.sqrt(rem)?);
            }
            Ok(arena.mul_many(&parts)?)
        }
        _ => {
            let ex = expand(arena, disc)?;
            if num::is_exact_zero(arena, ex) {
                return Ok(arena.intern_int(0)?);
            }
            // Also factor out `(-1)` when constant negative real (e.g. `-2*sqrt(6)`).
            if free_symbols(arena, ex).is_empty()
                && let Some(z) = eval_complex_f64(arena, ex, &FxHashMap::default())
                && z.1.abs() < 1e-12
                && z.0 < -1e-12
            {
                let i_unit = arena.intern_const(MathConst::I)?;
                let neg_ex = arena.neg(ex)?;
                let sr = arena.sqrt(neg_ex)?;
                return Ok(arena.mul(i_unit, sr)?);
            }
            // Pull out positive integer factor if `ex == k * something` where `k` has a square factor.
            Ok(arena.sqrt(ex)?)
        }
    }
}

/// Extracts exact cube root simplification for pure integers/rationals (real principal cube root for real numbers).
fn simplify_cbrt(arena: &mut Arena, val: ExprId) -> Result<ExprId, SolverError> {
    let third = arena.intern_rat(1, 3)?;
    let ex = clean_expr(arena, val)?;
    if num::is_exact_zero(arena, ex) {
        return Ok(arena.intern_int(0)?);
    }
    if num::is_exact_one(arena, ex) {
        return Ok(arena.intern_int(1)?);
    }
    if num::is_exact_neg_one(arena, ex) {
        return Ok(arena.intern_int(-1)?);
    }
    if let Some(v) = num::as_i64(arena, ex) {
        let neg = v < 0;
        let av = (v as i128).unsigned_abs();
        let c = integer_cbrt_exact(UBig::from(av));
        if let Some(root_u) = c {
            let r = arena.intern_big_int(IBig::from(root_u))?;
            return if neg { Ok(arena.neg(r)?) } else { Ok(r) };
        }
        let pos = arena.intern_big_int(IBig::from(av))?;
        let cr = arena.pow(pos, third)?;
        return if neg { Ok(arena.neg(cr)?) } else { Ok(cr) };
    }
    Ok(arena.pow(ex, third)?)
}

fn integer_cbrt_exact(u: UBig) -> Option<UBig> {
    if u <= UBig::ONE {
        return Some(u);
    }
    let mut lo = UBig::ONE;
    let mut hi = UBig::ONE << (u.bit_len().div_ceil(3) + 1);
    while lo <= hi {
        let mid = (&lo + &hi) >> 1;
        let m3 = &mid * &mid * &mid;
        if m3 == u {
            return Some(mid);
        } else if m3 < u {
            lo = mid + UBig::ONE;
        } else {
            if mid == UBig::ZERO {
                break;
            }
            hi = mid - UBig::ONE;
        }
    }
    None
}

/// Cleans a root expression via `expand` + `radsimp` + `expr_cancel`.
pub fn clean_expr(arena: &mut Arena, expr: ExprId) -> Result<ExprId, SolverError> {
    let mut cur = expand(arena, expr).unwrap_or(expr);
    if let Ok(r) = radsimp(arena, cur) {
        cur = r;
    }
    if let Ok(c) = expr_cancel(arena, cur) {
        cur = c;
    }
    if let Ok(p) = powsimp(arena, cur, PowCombine::Base, false) {
        cur = p;
    }
    Ok(cur)
}

/// Returns `true` if `expr` is provably zero (exact or numeric constant cancellation).
pub fn expr_is_zero(arena: &mut Arena, expr: ExprId) -> Result<bool, SolverError> {
    if num::is_exact_zero(arena, expr) {
        return Ok(true);
    }
    let ex = expand(arena, expr).unwrap_or(expr);
    if num::is_exact_zero(arena, ex) {
        return Ok(true);
    }
    if let Ok(c) = expr_cancel(arena, ex)
        && num::is_exact_zero(arena, c)
    {
        return Ok(true);
    }
    if let Ok(r) = radsimp(arena, ex)
        && num::is_exact_zero(arena, r)
    {
        return Ok(true);
    }
    Ok(false)
}

/// Extracts coefficients `[c_0, c_1, ..., c_d]` of `expr` as a polynomial in `var`.
/// Returns `Ok(None)` if `expr` is not a polynomial in `var` (e.g. negative/non-integer exponent or function of `var`).
pub fn try_poly_coeffs_in_var(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<Option<Vec<ExprId>>, SolverError> {
    let ex = expand(arena, expr).unwrap_or(expr);
    if num::is_exact_zero(arena, ex) {
        return Ok(Some(Vec::new()));
    }
    let zero = arena.intern_int(0)?;
    let one = arena.intern_int(1)?;
    let mut by_deg: BTreeMap<usize, Vec<ExprId>> = BTreeMap::new();

    let mut items = Vec::new();
    if let ExprNode::Add { coeff, terms } = *arena.node(ex) {
        if !num::is_exact_zero(arena, coeff) {
            items.push(coeff);
        }
        let slice = arena.add_terms(terms).to_vec();
        for t in slice {
            items.push(arena.mul(t.coeff, t.term)?);
        }
    } else {
        items.push(ex);
    }

    for item in items {
        if item == var {
            by_deg.entry(1).or_default().push(one);
            continue;
        }
        if !crate::eval::contains_var(arena, item, var) {
            by_deg.entry(0).or_default().push(item);
            continue;
        }
        if let ExprNode::Pow { base, exp } = *arena.node(item)
            && base == var
        {
            let Some(e) = num::as_i64(arena, exp) else {
                return Ok(None);
            };
            if e < 0 {
                return Ok(None);
            }
            by_deg.entry(e as usize).or_default().push(one);
            continue;
        }
        if let ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } = *arena.node(item)
            && noncomm.is_empty()
        {
            let pts = arena.pow_terms(comm).to_vec();
            let mut deg = 0usize;
            let mut rest = vec![coeff];
            for p in pts {
                if p.base == var {
                    let Some(e) = num::as_i64(arena, p.exp) else {
                        return Ok(None);
                    };
                    if e < 0 {
                        return Ok(None);
                    }
                    deg += e as usize;
                } else if crate::eval::contains_var(arena, p.base, var)
                    || crate::eval::contains_var(arena, p.exp, var)
                {
                    return Ok(None);
                } else {
                    rest.push(if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    });
                }
            }
            by_deg.entry(deg).or_default().push(arena.mul_many(&rest)?);
            continue;
        }
        return Ok(None);
    }

    let Some(&max_d) = by_deg.keys().next_back() else {
        return Ok(Some(Vec::new()));
    };
    let mut out = vec![zero; max_d + 1];
    for (d, ts) in by_deg {
        let s = arena.add_many(&ts)?;
        out[d] = clean_expr(arena, s)?;
    }
    while let Some(&c) = out.last() {
        if expr_is_zero(arena, c)? {
            out.pop();
        } else {
            break;
        }
    }
    Ok(Some(out))
}

fn push_root_merged(
    arena: &Arena,
    roots: &mut Vec<(ExprId, u32)>,
    r: ExprId,
    mult: u32,
) {
    if let Some((_, m)) = roots
        .iter_mut()
        .find(|(er, _)| *er == r || const_expr_approx_eq(arena, *er, r))
    {
        *m += mult;
    } else {
        roots.push((r, mult));
    }
}

/// Solves `c1 * x + c0 = 0`.
pub fn solve_linear(
    arena: &mut Arena,
    c1: ExprId,
    c0: ExprId,
) -> Result<Vec<(ExprId, u32)>, SolverError> {
    let neg_c0 = arena.neg(c0)?;
    let q = arena.div(neg_c0, c1)?;
    Ok(vec![(clean_expr(arena, q)?, 1)])
}

/// Solves `a * x^2 + b * x + c = 0` exactly.
pub fn solve_quadratic(
    arena: &mut Arena,
    a: ExprId,
    b: ExprId,
    c: ExprId,
) -> Result<Vec<(ExprId, u32)>, SolverError> {
    let two = arena.intern_int(2)?;
    let four = arena.intern_int(4)?;
    let b2 = arena.pow(b, two)?;
    let ac4 = arena.mul_many(&[four, a, c])?;
    let disc_raw = arena.sub(b2, ac4)?;
    let disc = clean_expr(arena, disc_raw)?;
    let two_a = arena.mul(two, a)?;
    let neg_b = arena.neg(b)?;
    if expr_is_zero(arena, disc)? {
        let q = arena.div(neg_b, two_a)?;
        let r = clean_expr(arena, q)?;
        return Ok(vec![(r, 2)]);
    }
    let s = simplify_sqrt(arena, disc)?;
    let n1 = arena.add(neg_b, s)?;
    let q1 = arena.div(n1, two_a)?;
    let r1 = clean_expr(arena, q1)?;
    let n2 = arena.sub(neg_b, s)?;
    let q2 = arena.div(n2, two_a)?;
    let r2 = clean_expr(arena, q2)?;
    let mut out = Vec::new();
    push_root_merged(arena, &mut out, r1, 1);
    push_root_merged(arena, &mut out, r2, 1);
    Ok(out)
}

/// Primitive cube roots of unity `omega = -1/2 + sqrt(3)*I/2`, `omega^2 = -1/2 - sqrt(3)*I/2`.
fn cube_roots_of_unity(arena: &mut Arena) -> Result<(ExprId, ExprId), SolverError> {
    let neg_half = arena.intern_rat(-1, 2)?;
    let half = arena.intern_rat(1, 2)?;
    let three = arena.intern_int(3)?;
    let s3 = arena.sqrt(three)?;
    let i_unit = arena.intern_const(MathConst::I)?;
    let im = arena.mul_many(&[half, s3, i_unit])?;
    let w1 = arena.add(neg_half, im)?;
    let w2 = arena.sub(neg_half, im)?;
    Ok((w1, w2))
}

/// Solves `a*x^3 + b*x^2 + c*x + d = 0` via exact Cardano formulas.
pub fn solve_cubic(
    arena: &mut Arena,
    a: ExprId,
    b: ExprId,
    c: ExprId,
    d: ExprId,
) -> Result<Vec<(ExprId, u32)>, SolverError> {
    let two = arena.intern_int(2)?;
    let three = arena.intern_int(3)?;
    let four = arena.intern_int(4)?;
    let nine = arena.intern_int(9)?;
    let tw7 = arena.intern_int(27)?;
    let neg_b = arena.neg(b)?;
    let three_a = arena.mul(three, a)?;
    let shift_raw = arena.div(neg_b, three_a)?;
    let shift = clean_expr(arena, shift_raw)?;

    // Depressed cubic y^3 + p*y + q = 0
    let a2 = arena.pow(a, two)?;
    let a3 = arena.pow(a, three)?;
    let b2 = arena.pow(b, two)?;
    let b3 = arena.pow(b, three)?;
    let ac3 = arena.mul_many(&[three, a, c])?;
    let p_num = arena.sub(ac3, b2)?;
    let p_den = arena.mul(three, a2)?;
    let p_raw = arena.div(p_num, p_den)?;
    let p = clean_expr(arena, p_raw)?;

    let q_t1 = arena.mul(two, b3)?;
    let q_t2 = arena.mul_many(&[nine, a, b, c])?;
    let q_t3 = arena.mul_many(&[tw7, a2, d])?;
    let q_12 = arena.sub(q_t1, q_t2)?;
    let q_num = arena.add(q_12, q_t3)?;
    let q_den = arena.mul(tw7, a3)?;
    let q_raw = arena.div(q_num, q_den)?;
    let q = clean_expr(arena, q_raw)?;

    let p_zero = expr_is_zero(arena, p)?;
    let q_zero = expr_is_zero(arena, q)?;
    let (w1, w2) = cube_roots_of_unity(arena)?;

    let mut out = Vec::new();
    if p_zero && q_zero {
        return Ok(vec![(shift, 3)]);
    }
    if p_zero {
        let neg_q = arena.neg(q)?;
        let u = if is_definitely_real(arena, neg_q) == Some(true)
            && eval_complex_f64(arena, neg_q, &FxHashMap::default()).is_some_and(|z| z.0 < 0.0)
        {
            let cr = simplify_cbrt(arena, q)?;
            arena.neg(cr)?
        } else {
            simplify_cbrt(arena, neg_q)?
        };
        let r0_raw = arena.add(u, shift)?;
        let r0 = clean_expr(arena, r0_raw)?;
        let w1u = arena.mul(w1, u)?;
        let r1_raw = arena.add(w1u, shift)?;
        let r1 = clean_expr(arena, r1_raw)?;
        let w2u = arena.mul(w2, u)?;
        let r2_raw = arena.add(w2u, shift)?;
        let r2 = clean_expr(arena, r2_raw)?;
        push_root_merged(arena, &mut out, r0, 1);
        push_root_merged(arena, &mut out, r1, 1);
        push_root_merged(arena, &mut out, r2, 1);
        return Ok(out);
    }

    // Discriminant D = q^2/4 + p^3/27
    let q2 = arena.pow(q, two)?;
    let q2_4 = arena.div(q2, four)?;
    let p3 = arena.pow(p, three)?;
    let p3_27 = arena.div(p3, tw7)?;
    let disc_raw = arena.add(q2_4, p3_27)?;
    let disc = clean_expr(arena, disc_raw)?;

    if expr_is_zero(arena, disc)? {
        // Double root: -3*q/(2*p) + shift; simple root: 3*q/p + shift.
        let neg3 = arena.intern_int(-3)?;
        let neg_3q = arena.mul(neg3, q)?;
        let two_p = arena.mul(two, p)?;
        let d_frac = arena.div(neg_3q, two_p)?;
        let d_raw = arena.add(d_frac, shift)?;
        let r_dbl = clean_expr(arena, d_raw)?;
        let pos_3q = arena.mul(three, q)?;
        let s_frac = arena.div(pos_3q, p)?;
        let s_raw = arena.add(s_frac, shift)?;
        let r_sgl = clean_expr(arena, s_raw)?;
        push_root_merged(arena, &mut out, r_dbl, 2);
        push_root_merged(arena, &mut out, r_sgl, 1);
        return Ok(out);
    }

    let neg_q = arena.neg(q)?;
    let nqh_raw = arena.div(neg_q, two)?;
    let neg_q_half = clean_expr(arena, nqh_raw)?;
    let qh_raw = arena.div(q, two)?;
    let q_half = clean_expr(arena, qh_raw)?;
    let u = if is_definitely_real(arena, disc) == Some(true)
        && is_definitely_real(arena, q) == Some(true)
        && let (Some(zd), Some(zq)) = (
            eval_complex_f64(arena, disc, &FxHashMap::default()),
            eval_complex_f64(arena, q, &FxHashMap::default()),
        )
    {
        if zd.0 > 0.0 {
            let sd = simplify_sqrt(arena, disc)?;
            if zq.0 > 0.0 {
                let in_raw = arena.add(q_half, sd)?;
                let inner = clean_expr(arena, in_raw)?;
                let cr = simplify_cbrt(arena, inner)?;
                arena.neg(cr)?
            } else {
                let in_raw = arena.add(neg_q_half, sd)?;
                let inner = clean_expr(arena, in_raw)?;
                simplify_cbrt(arena, inner)?
            }
        } else {
            // Casus irreducibilis (D < 0): 3 real roots via complex Cardano cube root.
            let sd = simplify_sqrt(arena, disc)?;
            let in_raw = arena.add(neg_q_half, sd)?;
            let inner = clean_expr(arena, in_raw)?;
            simplify_cbrt(arena, inner)?
        }
    } else {
        let sd = simplify_sqrt(arena, disc)?;
        let in_raw = arena.add(neg_q_half, sd)?;
        let inner = clean_expr(arena, in_raw)?;
        simplify_cbrt(arena, inner)?
    };

    let neg_p = arena.neg(p)?;
    let three_u = arena.mul(three, u)?;
    let neg_p_3u = arena.div(neg_p, three_u)?;
    let y0 = arena.add(u, neg_p_3u)?;
    let w1u = arena.mul(w1, u)?;
    let w2v = arena.mul(w2, neg_p_3u)?;
    let y1 = arena.add(w1u, w2v)?;
    let w2u = arena.mul(w2, u)?;
    let w1v = arena.mul(w1, neg_p_3u)?;
    let y2 = arena.add(w2u, w1v)?;
    for y in [y0, y1, y2] {
        let r_raw = arena.add(y, shift)?;
        let r = clean_expr(arena, r_raw)?;
        push_root_merged(arena, &mut out, r, 1);
    }
    Ok(out)
}

/// Solves `a*x^4 + b*x^3 + c*x^2 + d*x + e = 0` via biquadratic fast-path + exact Ferrari.
pub fn solve_quartic(
    arena: &mut Arena,
    a: ExprId,
    b: ExprId,
    c: ExprId,
    d: ExprId,
    e: ExprId,
) -> Result<Vec<(ExprId, u32)>, SolverError> {
    let zero = arena.intern_int(0)?;
    let one = arena.intern_int(1)?;
    let two = arena.intern_int(2)?;
    let three = arena.intern_int(3)?;
    let four = arena.intern_int(4)?;
    let neg_b = arena.neg(b)?;
    let four_a = arena.mul(four, a)?;
    let shift_raw = arena.div(neg_b, four_a)?;
    let shift = clean_expr(arena, shift_raw)?;

    // Depressed coefficients via Taylor shift x = y + shift.
    let y = arena.intern_symbol("__rsym_quartic_y__", rsym_core::AssumptionBits::default_symbol())?;
    let xs = arena.add(y, shift)?;
    let xs4 = arena.pow(xs, four)?;
    let xs3 = arena.pow(xs, three)?;
    let xs2 = arena.pow(xs, two)?;
    let t4 = arena.mul(a, xs4)?;
    let t3 = arena.mul(b, xs3)?;
    let t2 = arena.mul(c, xs2)?;
    let t1 = arena.mul(d, xs)?;
    let orig = arena.add_many(&[t4, t3, t2, t1, e])?;
    let ex = expand(arena, orig)?;
    let dc = try_poly_coeffs_in_var(arena, ex, y)?
        .ok_or_else(|| SolverError::InvalidArgument("quartic shift failed".into()))?;
    let raw_r = dc.first().copied().unwrap_or(zero);
    let raw_q = dc.get(1).copied().unwrap_or(zero);
    let raw_p = dc.get(2).copied().unwrap_or(zero);
    let r_div = arena.div(raw_r, a)?;
    let r = clean_expr(arena, r_div)?;
    let q_div = arena.div(raw_q, a)?;
    let q = clean_expr(arena, q_div)?;
    let p_div = arena.div(raw_p, a)?;
    let p = clean_expr(arena, p_div)?;

    let mut out = Vec::new();
    // Biquadratic fast path: y^4 + p*y^2 + r = 0
    if expr_is_zero(arena, q)? {
        let ts = solve_quadratic(arena, one, p, r)?;
        for (t, m) in ts {
            if expr_is_zero(arena, t)? {
                push_root_merged(arena, &mut out, shift, m * 2);
            } else {
                let st = simplify_sqrt(arena, t)?;
                let r1_raw = arena.add(st, shift)?;
                let r1 = clean_expr(arena, r1_raw)?;
                let r2_raw = arena.sub(shift, st)?;
                let r2 = clean_expr(arena, r2_raw)?;
                push_root_merged(arena, &mut out, r1, m);
                push_root_merged(arena, &mut out, r2, m);
            }
        }
        return Ok(out);
    }

    // General Ferrari resolvent cubic: u^3 + 2*p*u^2 + (p^2 - 4*r)*u - q^2 = 0
    let rc_b_raw = arena.mul(two, p)?;
    let rc_b = clean_expr(arena, rc_b_raw)?;
    let p2 = arena.pow(p, two)?;
    let r4 = arena.mul(four, r)?;
    let rc_c_raw = arena.sub(p2, r4)?;
    let rc_c = clean_expr(arena, rc_c_raw)?;
    let q2 = arena.pow(q, two)?;
    let rc_d_raw = arena.neg(q2)?;
    let rc_d = clean_expr(arena, rc_d_raw)?;

    // Try factoring resolvent cubic over QQ first for the cleanest possible root!
    let rc_var = arena.intern_symbol("__rsym_ferrari_u__", rsym_core::AssumptionBits::default_symbol())?;
    let u3 = arena.pow(rc_var, three)?;
    let u2 = arena.pow(rc_var, two)?;
    let bu2 = arena.mul(rc_b, u2)?;
    let cu = arena.mul(rc_c, rc_var)?;
    let rc_poly = arena.add_many(&[u3, bu2, cu, rc_d])?;
    let rc_roots = poly_roots_exact(arena, rc_poly, rc_var)
        .unwrap_or_else(|_| Vec::new());
    let mut cands: Vec<ExprId> = rc_roots
        .into_iter()
        .map(|(u, _)| u)
        .filter(|&u| !expr_is_zero(arena, u).unwrap_or(true))
        .collect();
    if cands.is_empty() {
        cands = solve_cubic(arena, one, rc_b, rc_c, rc_d)?
            .into_iter()
            .map(|(u, _)| u)
            .filter(|&u| !expr_is_zero(arena, u).unwrap_or(true))
            .collect();
    }
    // Prefer exact rational > real > simplest expression.
    cands.sort_by_key(|&u| {
        let is_rat = matches!(
            arena.node(u),
            ExprNode::Int(_) | ExprNode::Rat { .. } | ExprNode::BigInt(_) | ExprNode::BigRat(_)
        );
        let is_real = is_definitely_real(arena, u) == Some(true);
        let ops = rsym_simplify::count_ops(arena, u);
        (!is_rat, !is_real, ops)
    });
    let u0 = cands
        .first()
        .copied()
        .ok_or_else(|| SolverError::NotImplemented("Ferrari resolvent had no nonzero root".into()))?;

    let w = simplify_sqrt(arena, u0)?;
    let neg_w = arena.neg(w)?;
    let up = arena.add(u0, p)?;
    let half_up_raw = arena.div(up, two)?;
    let half_up = clean_expr(arena, half_up_raw)?;
    let two_w = arena.mul(two, w)?;
    let q_2w_raw = arena.div(q, two_w)?;
    let q_2w = clean_expr(arena, q_2w_raw)?;
    let c1_raw = arena.add(half_up, q_2w)?;
    let c1 = clean_expr(arena, c1_raw)?;
    let c2_raw = arena.sub(half_up, q_2w)?;
    let c2 = clean_expr(arena, c2_raw)?;

    for (b_q, c_q) in [(neg_w, c1), (w, c2)] {
        for (yr, m) in solve_quadratic(arena, one, b_q, c_q)? {
            let xr_raw = arena.add(yr, shift)?;
            let xr = clean_expr(arena, xr_raw)?;
            push_root_merged(arena, &mut out, xr, m);
        }
    }
    Ok(out)
}

/// Computes exact radical roots of polynomial `expr` in `var` (degrees 1..=4 per irreducible factor).
/// Irreducible factors of degree `>= 5` are omitted (matching `sp.roots`).
pub fn poly_roots(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<Vec<(ExprId, u32)>, SolverError> {
    poly_roots_inner(arena, expr, var, false)
}

/// Same as [`poly_roots`], but ALSO emits VCA real `CRootOf` roots for irreducible degree `>= 5`.
pub fn poly_roots_with_rootof(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<Vec<(ExprId, u32)>, SolverError> {
    poly_roots_inner(arena, expr, var, true)
}

fn poly_roots_exact(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<Vec<(ExprId, u32)>, SolverError> {
    poly_roots_inner(arena, expr, var, false)
}

fn poly_roots_inner(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    include_rootof: bool,
) -> Result<Vec<(ExprId, u32)>, SolverError> {
    let mut out: Vec<(ExprId, u32)> = Vec::new();
    // Try factoring over ZZ/QQ first (breaks high-degree polynomials into low-degree factors!).
    if let Ok((_, factors)) = expr_factor_list(arena, expr) {
        for (fac, mult) in factors {
            let Some(coeffs) = try_poly_coeffs_in_var(arena, fac, var)? else {
                continue;
            };
            let deg = coeffs.len().saturating_sub(1);
            let sub = solve_by_degree(arena, &coeffs, fac, var, include_rootof)?;
            for (r, rm) in sub {
                push_root_merged(arena, &mut out, r, rm * mult);
            }
            let _ = deg;
        }
        return Ok(out);
    }

    // Fallback: direct polynomial coefficients with arbitrary/symbolic/complex coefficients.
    let Some(coeffs) = try_poly_coeffs_in_var(arena, expr, var)? else {
        return Err(SolverError::InvalidArgument(
            "expression is not a polynomial in the target variable".into(),
        ));
    };
    solve_by_degree(arena, &coeffs, expr, var, include_rootof)
}

fn solve_by_degree(
    arena: &mut Arena,
    coeffs: &[ExprId],
    poly_expr: ExprId,
    var: ExprId,
    include_rootof: bool,
) -> Result<Vec<(ExprId, u32)>, SolverError> {
    let deg = coeffs.len().saturating_sub(1);
    match deg {
        0 => Ok(Vec::new()),
        1 => solve_linear(arena, coeffs[1], coeffs[0]),
        2 => solve_quadratic(arena, coeffs[2], coeffs[1], coeffs[0]),
        3 => solve_cubic(arena, coeffs[3], coeffs[2], coeffs[1], coeffs[0]),
        4 => solve_quartic(arena, coeffs[4], coeffs[3], coeffs[2], coeffs[1], coeffs[0]),
        _ => {
            if !include_rootof {
                return Ok(Vec::new());
            }
            let Ok((p_qq, _)) = rsym_polys::dup::bridge::expr_to_dup_qq(arena, poly_expr, Some(var))
            else {
                return Ok(Vec::new());
            };
            let (_, prim) = p_qq.num.primitive_part();
            let fac_e = dup_zz_to_expr(arena, &prim, Some(var))?;
            let ivs = isolate_real_roots_sqf(&prim);
            let mut out = Vec::with_capacity(ivs.len());
            for idx in 0..ivs.len() {
                out.push((arena.root_of(fac_e, var, idx as u32)?, 1));
            }
            Ok(out)
        }
    }
}
