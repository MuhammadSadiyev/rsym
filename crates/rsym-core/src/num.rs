//! Exact (`Int`, `Rat`, `BigInt`, `BigRat`) and IEEE-754 `Float64` numeric arithmetic.

use dashu_int::IBig;
use dashu_int::ops::UnsignedAbs;
use dashu_ratio::RBig;

use crate::arena::{Arena, gcd_u128};
use crate::error::ArenaError;
use crate::node::{ExprId, ExprNode, MathConst};

#[inline]
pub fn is_number(arena: &Arena, id: ExprId) -> bool {
    arena.meta(id).is_number()
}

#[inline]
pub fn is_exact_int(arena: &Arena, id: ExprId) -> bool {
    matches!(arena.node(id), ExprNode::Int(_) | ExprNode::BigInt(_))
}

#[inline]
pub fn is_exact_zero(arena: &Arena, id: ExprId) -> bool {
    matches!(arena.node(id), ExprNode::Int(0))
}

#[inline]
pub fn is_float(arena: &Arena, id: ExprId) -> bool {
    matches!(arena.node(id), ExprNode::Float64(_))
}

#[inline]
pub fn is_float_zero(arena: &Arena, id: ExprId) -> bool {
    matches!(arena.node(id), ExprNode::Float64(bits) if f64::from_bits(*bits) == 0.0)
}

#[inline]
pub fn is_any_zero(arena: &Arena, id: ExprId) -> bool {
    is_exact_zero(arena, id) || is_float_zero(arena, id)
}

#[inline]
pub fn is_exact_one(arena: &Arena, id: ExprId) -> bool {
    matches!(arena.node(id), ExprNode::Int(1))
}

#[inline]
pub fn is_exact_neg_one(arena: &Arena, id: ExprId) -> bool {
    matches!(arena.node(id), ExprNode::Int(-1))
}

#[inline]
pub fn as_i64(arena: &Arena, id: ExprId) -> Option<i64> {
    match *arena.node(id) {
        ExprNode::Int(v) => Some(v),
        _ => None,
    }
}

#[inline]
pub fn as_small_rat(arena: &Arena, id: ExprId) -> Option<(i64, u64)> {
    match *arena.node(id) {
        ExprNode::Rat { num, den } => Some((num, den.get())),
        _ => None,
    }
}

pub fn is_negative_num(arena: &Arena, id: ExprId) -> bool {
    match *arena.node(id) {
        ExprNode::Int(v) => v < 0,
        ExprNode::Rat { num, .. } => num < 0,
        ExprNode::BigInt(bid) => arena.big_int(bid) < &IBig::ZERO,
        ExprNode::BigRat(rid) => arena.big_rat(rid).numerator() < &IBig::ZERO,
        ExprNode::Float64(bits) => f64::from_bits(bits) < 0.0,
        _ => false,
    }
}

pub fn is_positive_num(arena: &Arena, id: ExprId) -> bool {
    match *arena.node(id) {
        ExprNode::Int(v) => v > 0,
        ExprNode::Rat { num, .. } => num > 0,
        ExprNode::BigInt(bid) => arena.big_int(bid) > &IBig::ZERO,
        ExprNode::BigRat(rid) => arena.big_rat(rid).numerator() > &IBig::ZERO,
        ExprNode::Float64(bits) => f64::from_bits(bits) > 0.0,
        _ => false,
    }
}

pub fn is_exact_real_num(arena: &Arena, id: ExprId) -> bool {
    matches!(
        arena.node(id),
        ExprNode::Int(_) | ExprNode::Rat { .. } | ExprNode::BigInt(_) | ExprNode::BigRat(_)
    )
}

pub fn to_f64(arena: &Arena, id: ExprId) -> f64 {
    match *arena.node(id) {
        ExprNode::Int(v) => v as f64,
        ExprNode::Rat { num, den } => (num as f64) / (den.get() as f64),
        ExprNode::Float64(bits) => f64::from_bits(bits),
        ExprNode::BigInt(bid) => arena.big_int(bid).to_string().parse::<f64>().unwrap_or(f64::INFINITY),
        ExprNode::BigRat(rid) => {
            let r = arena.big_rat(rid);
            let n = r.numerator().to_string().parse::<f64>().unwrap_or(f64::NAN);
            let d = r.denominator().to_string().parse::<f64>().unwrap_or(f64::NAN);
            n / d
        }
        ExprNode::Const(MathConst::Inf) => f64::INFINITY,
        ExprNode::Const(MathConst::NegInf) => f64::NEG_INFINITY,
        ExprNode::Const(MathConst::NaN) => f64::NAN,
        _ => unreachable!("to_f64 called on non-real node"),
    }
}

fn to_rbig(arena: &Arena, id: ExprId) -> RBig {
    match *arena.node(id) {
        ExprNode::Int(v) => RBig::from(v),
        ExprNode::Rat { num, den } => RBig::from_parts(IBig::from(num), den.get().into()),
        ExprNode::BigInt(bid) => RBig::from(arena.big_int(bid).clone()),
        ExprNode::BigRat(rid) => arena.big_rat(rid).clone(),
        _ => unreachable!("to_rbig called on non-exact node"),
    }
}

fn ibig_pow_u64(mut base: IBig, mut exp: u64) -> IBig {
    let mut acc = IBig::ONE;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc *= &base;
        }
        exp >>= 1;
        if exp > 0 {
            base = &base * &base;
        }
    }
    acc
}

fn rbig_pow_i64(base: RBig, exp: i64) -> RBig {
    if exp == 0 {
        return RBig::ONE;
    }
    let abs_exp = exp.unsigned_abs();
    let (n, d) = base.into_parts();
    let abs_d = IBig::from(d);
    if exp > 0 {
        let num = ibig_pow_u64(n, abs_exp);
        let den = ibig_pow_u64(abs_d, abs_exp);
        RBig::from_parts(num, den.try_into().expect("den > 0"))
    } else {
        // Flip sign if numerator was negative and exponent is odd so denominator stays positive.
        let (num, den) = if n < IBig::ZERO {
            let abs_n = -n;
            let num_mag = ibig_pow_u64(abs_d, abs_exp);
            let num_signed = if (abs_exp & 1) == 1 { -num_mag } else { num_mag };
            (num_signed, ibig_pow_u64(abs_n, abs_exp))
        } else {
            (ibig_pow_u64(abs_d, abs_exp), ibig_pow_u64(n, abs_exp))
        };
        RBig::from_parts(num, den.try_into().expect("den > 0"))
    }
}

pub fn num_neg(arena: &mut Arena, a: ExprId) -> Result<ExprId, ArenaError> {
    match *arena.node(a) {
        ExprNode::Int(v) => {
            if let Some(neg) = v.checked_neg() {
                arena.intern_int(neg)
            } else {
                arena.intern_big_int(-IBig::from(v))
            }
        }
        ExprNode::Rat { num, den } => {
            if let Some(neg) = num.checked_neg() {
                arena.intern_rat(neg, den.get() as i64)
            } else {
                let r = RBig::from_parts(-IBig::from(num), den.get().into());
                arena.intern_big_rat(r)
            }
        }
        ExprNode::BigInt(bid) => {
            let neg = -arena.big_int(bid).clone();
            arena.intern_big_int(neg)
        }
        ExprNode::BigRat(rid) => {
            let neg = -arena.big_rat(rid).clone();
            arena.intern_big_rat(neg)
        }
        ExprNode::Float64(bits) => arena.intern_float64(-f64::from_bits(bits)),
        _ => unreachable!("num_neg called on non-number"),
    }
}

pub fn num_inv(arena: &mut Arena, a: ExprId) -> Result<ExprId, ArenaError> {
    if is_any_zero(arena, a) {
        return arena.intern_const(MathConst::Zoo);
    }
    match *arena.node(a) {
        ExprNode::Int(v) => {
            if v == 1 || v == -1 {
                Ok(a)
            } else {
                arena.intern_rat(1, v)
            }
        }
        ExprNode::Rat { num, den } => {
            let d = den.get();
            if d <= i64::MAX as u64 {
                arena.intern_rat(d as i64, num)
            } else {
                let r = RBig::from_parts(IBig::from(d), IBig::from(num).unsigned_abs());
                let signed = if num < 0 { -r } else { r };
                arena.intern_big_rat(signed)
            }
        }
        ExprNode::BigInt(bid) => {
            let n = arena.big_int(bid).clone();
            let neg = n < IBig::ZERO;
            let r = RBig::from_parts(IBig::ONE, n.unsigned_abs());
            let signed = if neg { -r } else { r };
            arena.intern_big_rat(signed)
        }
        ExprNode::BigRat(rid) => {
            let r = arena.big_rat(rid).clone();
            let (n, d) = r.into_parts();
            let neg = n < IBig::ZERO;
            let inv = RBig::from_parts(IBig::from(d), n.unsigned_abs());
            let signed = if neg { -inv } else { inv };
            arena.intern_big_rat(signed)
        }
        ExprNode::Float64(bits) => arena.intern_float64(1.0 / f64::from_bits(bits)),
        _ => unreachable!("num_inv called on non-number"),
    }
}

pub fn num_add(arena: &mut Arena, a: ExprId, b: ExprId) -> Result<ExprId, ArenaError> {
    if is_exact_zero(arena, a) {
        return Ok(b);
    }
    if is_exact_zero(arena, b) {
        return Ok(a);
    }
    if is_float(arena, a) || is_float(arena, b) {
        return arena.intern_float64(to_f64(arena, a) + to_f64(arena, b));
    }

    match (*arena.node(a), *arena.node(b)) {
        (ExprNode::Int(x), ExprNode::Int(y)) => {
            if let Some(s) = x.checked_add(y) {
                arena.intern_int(s)
            } else {
                arena.intern_big_int(IBig::from(x) + IBig::from(y))
            }
        }
        (ExprNode::Rat { num: n1, den: d1 }, ExprNode::Rat { num: n2, den: d2 }) => {
            let d1 = d1.get() as i128;
            let d2 = d2.get() as i128;
            let g = gcd_u128(d1 as u128, d2 as u128) as i128;
            let t1 = (n1 as i128).checked_mul(d2 / g);
            let t2 = (n2 as i128).checked_mul(d1 / g);
            let den = (d1 / g).checked_mul(d2);
            if let (Some(t1), Some(t2), Some(den)) = (t1, t2, den)
                && let Some(num) = t1.checked_add(t2)
            {
                return intern_rat_i128(arena, num, den);
            }
            let sum = to_rbig(arena, a) + to_rbig(arena, b);
            arena.intern_big_rat(sum)
        }
        (ExprNode::Int(x), ExprNode::Rat { num, den })
        | (ExprNode::Rat { num, den }, ExprNode::Int(x)) => {
            let d = den.get() as i128;
            if let Some(prod) = (x as i128).checked_mul(d)
                && let Some(n) = prod.checked_add(num as i128)
            {
                return intern_rat_i128(arena, n, d);
            }
            let sum = to_rbig(arena, a) + to_rbig(arena, b);
            arena.intern_big_rat(sum)
        }
        _ => {
            let sum = to_rbig(arena, a) + to_rbig(arena, b);
            arena.intern_big_rat(sum)
        }
    }
}

/// Exact/Float multiplication matching SymPy 1.14:
/// - `0 * x -> Int(0)` and `0.0 * x -> Int(0)` (including `1.0 * 0 -> Int(0)`)
/// - `1.0 * 1 -> Float64(1.0)`
pub fn num_mul(arena: &mut Arena, a: ExprId, b: ExprId) -> Result<ExprId, ArenaError> {
    if is_any_zero(arena, a) || is_any_zero(arena, b) {
        return arena.intern_int(0);
    }
    if is_exact_one(arena, a) {
        return Ok(b);
    }
    if is_exact_one(arena, b) {
        return Ok(a);
    }
    if is_float(arena, a) || is_float(arena, b) {
        let prod = to_f64(arena, a) * to_f64(arena, b);
        if prod == 0.0 {
            return arena.intern_int(0);
        }
        return arena.intern_float64(prod);
    }

    match (*arena.node(a), *arena.node(b)) {
        (ExprNode::Int(x), ExprNode::Int(y)) => {
            if let Some(p) = x.checked_mul(y) {
                arena.intern_int(p)
            } else {
                arena.intern_big_int(IBig::from(x) * IBig::from(y))
            }
        }
        (ExprNode::Rat { num: n1, den: d1 }, ExprNode::Rat { num: n2, den: d2 }) => {
            let n1 = n1 as i128;
            let n2 = n2 as i128;
            let d1 = d1.get() as i128;
            let d2 = d2.get() as i128;
            let g1 = gcd_u128(n1.unsigned_abs(), d2 as u128) as i128;
            let g2 = gcd_u128(n2.unsigned_abs(), d1 as u128) as i128;
            let num = (n1 / g1).checked_mul(n2 / g2);
            let den = (d1 / g2).checked_mul(d2 / g1);
            if let (Some(num), Some(den)) = (num, den) {
                return intern_rat_i128(arena, num, den);
            }
            let prod = to_rbig(arena, a) * to_rbig(arena, b);
            arena.intern_big_rat(prod)
        }
        (ExprNode::Int(x), ExprNode::Rat { num, den })
        | (ExprNode::Rat { num, den }, ExprNode::Int(x)) => {
            let x = x as i128;
            let d = den.get() as i128;
            let g = gcd_u128(x.unsigned_abs(), d as u128) as i128;
            if let Some(n) = (x / g).checked_mul(num as i128) {
                return intern_rat_i128(arena, n, d / g);
            }
            let prod = to_rbig(arena, a) * to_rbig(arena, b);
            arena.intern_big_rat(prod)
        }
        _ => {
            let prod = to_rbig(arena, a) * to_rbig(arena, b);
            arena.intern_big_rat(prod)
        }
    }
}

fn intern_rat_i128(arena: &mut Arena, num: i128, den: i128) -> Result<ExprId, ArenaError> {
    if den == 0 {
        return Err(ArenaError::DivisionByZero);
    }
    if num == 0 {
        return arena.intern_int(0);
    }
    let (n, d) = if den < 0 { (-num, -den) } else { (num, den) };
    let g = gcd_u128(n.unsigned_abs(), d as u128) as i128;
    let n = n / g;
    let d = d / g;
    if d == 1 {
        if let Ok(small) = i64::try_from(n) {
            return arena.intern_int(small);
        }
        return arena.intern_big_int(IBig::from(n));
    }
    if let (Ok(sn), Ok(sd)) = (i64::try_from(n), i64::try_from(d)) {
        return arena.intern_rat(sn, sd);
    }
    arena.intern_big_rat(RBig::from_parts(IBig::from(n), (d as u128).into()))
}

/// Raises a numeric node to an exact `i64` exponent.
///
/// Returns `Ok(None)` if the exponent is too large to safely materialize exactly.
pub fn num_pow_int(arena: &mut Arena, base: ExprId, exp: i64) -> Result<Option<ExprId>, ArenaError> {
    if exp == 0 {
        return Ok(Some(arena.intern_int(1)?));
    }
    if exp == 1 {
        return Ok(Some(base));
    }
    if is_any_zero(arena, base) {
        return Ok(Some(if exp > 0 {
            arena.intern_int(0)?
        } else {
            arena.intern_const(MathConst::Zoo)?
        }));
    }
    if is_exact_one(arena, base) {
        return Ok(Some(base));
    }
    if is_exact_neg_one(arena, base) {
        return Ok(Some(if (exp & 1) == 0 {
            arena.intern_int(1)?
        } else {
            arena.intern_int(-1)?
        }));
    }
    if is_float(arena, base) {
        let b = to_f64(arena, base);
        let res = if exp >= i32::MIN as i64 && exp <= i32::MAX as i64 {
            b.powi(exp as i32)
        } else {
            b.powf(exp as f64)
        };
        return Ok(Some(arena.intern_float64(res)?));
    }

    // Avoid blowing up memory on absurd exact integer exponents (e.g. 2**1_000_000_000).
    const MAX_EXACT_EXP: u64 = 1024;
    if exp.unsigned_abs() > MAX_EXACT_EXP {
        return Ok(None);
    }

    let r = rbig_pow_i64(to_rbig(arena, base), exp);
    Ok(Some(arena.intern_big_rat(r)?))
}

/// Extracts the largest integer `k >= 1` such that `k^q` divides `n` (for small `n > 0`, `q >= 2`).
/// Returns `(k, rem)` where `n == k^q * rem`.
fn extract_perfect_root_factor(mut n: u128, q: u32) -> (u128, u128) {
    if n <= 1 {
        return (1, n);
    }
    let mut outside: u128 = 1;
    let mut inside: u128 = 1;
    let mut p: u128 = 2;
    let max_trial: u128 = 10_000;

    while p <= max_trial && p.saturating_mul(p) <= n {
        let mut count = 0u32;
        while n.is_multiple_of(p) {
            n /= p;
            count += 1;
        }
        if count > 0 {
            for _ in 0..(count / q) {
                outside *= p;
            }
            for _ in 0..(count % q) {
                inside *= p;
            }
        }
        p = if p == 2 { 3 } else { p + 2 };
    }
    if n > 1 {
        // Check if remaining `n` itself is an exact `q`-th power when small enough.
        if let Some(root) = integer_exact_root(n, q) {
            outside *= root;
        } else {
            inside *= n;
        }
    }
    (outside, inside)
}

fn integer_exact_root(n: u128, q: u32) -> Option<u128> {
    if n <= 1 {
        return Some(n);
    }
    let est = (n as f64).powf(1.0 / (q as f64)).round() as u128;
    for cand in est.saturating_sub(2)..=est.saturating_add(2) {
        if let Some(p) = cand.checked_pow(q)
            && p == n
        {
            return Some(cand);
        }
    }
    None
}

/// Raises a numeric node to an exact canonical rational exponent `p / q` (`q >= 2`, `gcd(|p|, q) == 1`).
///
/// Matches SymPy 1.14 principal branch conventions for numeric constants:
/// - `(-1)**(1/2) = I`, `(-1)**(3/2) = -I`, `(-1)**(-1/2) = -I`
/// - `(-4)**(1/2) = 2*I`, `(12)**(1/2) = 2*sqrt(3)`, `(2/3)**(1/2) = sqrt(6)/3`
/// - `(-8)**(1/3) = 2*(-1)**(1/3)`, `(8)**(1/3) = 2`
pub fn num_pow_rat(
    arena: &mut Arena,
    base: ExprId,
    p: i64,
    q: u64,
) -> Result<Option<ExprId>, ArenaError> {
    debug_assert!(q >= 2);
    if is_any_zero(arena, base) {
        return Ok(Some(if p > 0 {
            arena.intern_int(0)?
        } else {
            arena.intern_const(MathConst::Zoo)?
        }));
    }
    if is_exact_one(arena, base) {
        return Ok(Some(base));
    }

    if is_float(arena, base) {
        let b = to_f64(arena, base);
        let exp_f = (p as f64) / (q as f64);
        if b > 0.0 {
            return Ok(Some(arena.intern_float64(b.powf(exp_f))?));
        }
        if b < 0.0 && q == 2 {
            let mag = arena.intern_float64((-b).powf(exp_f))?;
            let unit = pow_neg_one_rat(arena, p, 2)?;
            return Ok(Some(arena.mul(mag, unit)?));
        }
        return Ok(None);
    }

    // Handle -1 directly using Euclidean division p = k*q + r (0 < r < q).
    if is_exact_neg_one(arena, base) {
        return Ok(Some(pow_neg_one_rat(arena, p, q)?));
    }

    if !is_exact_real_num(arena, base) {
        return Ok(None);
    }

    // Safe to split sign on a pure exact numeric constant.
    if is_negative_num(arena, base) {
        let pos_base = num_neg(arena, base)?;
        let sign_part = pow_neg_one_rat(arena, p, q)?;
        let exp_id = arena.intern_rat(p, q as i64)?;
        let mag_part = match num_pow_pos_rat(arena, pos_base, p, q)? {
            Some(v) => v,
            None => arena.intern_pow_raw(pos_base, exp_id)?,
        };
        return Ok(Some(arena.mul(sign_part, mag_part)?));
    }

    num_pow_pos_rat(arena, base, p, q)
}

fn pow_neg_one_rat(arena: &mut Arena, p: i64, q: u64) -> Result<ExprId, ArenaError> {
    let qi = q as i128;
    let pi = p as i128;
    let k = pi.div_euclid(qi);
    let r = pi.rem_euclid(qi) as i64;
    let sign = if k.rem_euclid(2) == 0 { 1_i64 } else { -1_i64 };
    let sign_id = arena.intern_int(sign)?;
    let root = if q == 2 && r == 1 {
        arena.intern_const(MathConst::I)?
    } else {
        let neg_one = arena.intern_int(-1)?;
        let rem_exp = arena.intern_rat(r, q as i64)?;
        arena.intern_pow_raw(neg_one, rem_exp)?
    };
    if sign == 1 {
        Ok(root)
    } else {
        arena.mul(sign_id, root)
    }
}

fn num_pow_pos_rat(
    arena: &mut Arena,
    base: ExprId,
    p: i64,
    q: u64,
) -> Result<Option<ExprId>, ArenaError> {
    // Only simplify small positive exact integers/rationals to avoid overflow / huge factoring.
    let (a, b): (u128, u128) = match *arena.node(base) {
        ExprNode::Int(v) if v > 0 => (v as u128, 1),
        ExprNode::Rat { num, den } if num > 0 => (num as u128, den.get() as u128),
        _ => return Ok(None),
    };
    if q > 8 || a > 1_000_000 || b > 1_000_000 {
        return Ok(None);
    }
    let qi = q as i128;
    let pi = p as i128;
    let k = pi.div_euclid(qi);
    let r = pi.rem_euclid(qi) as u32;
    let qu = q as u32;

    if k.unsigned_abs() > 64 {
        return Ok(None);
    }

    // (a/b)^(p/q) = (a/b)^k * (a^r * b^(q-r))^(1/q) / b
    let pow_k = match num_pow_int(arena, base, k as i64)? {
        Some(v) => v,
        None => return Ok(None),
    };
    if r == 0 {
        return Ok(Some(pow_k));
    }

    let ar = a.checked_pow(r);
    let bqr = b.checked_pow(qu - r);
    let Some(ar) = ar else { return Ok(None) };
    let Some(bqr) = bqr else { return Ok(None) };
    let Some(radicand) = ar.checked_mul(bqr) else {
        return Ok(None);
    };

    let (outside, inside) = extract_perfect_root_factor(radicand, qu);
    let rat_factor = intern_rat_i128(arena, outside as i128, b as i128)?;
    let coeff = num_mul(arena, pow_k, rat_factor)?;
    if inside == 1 {
        return Ok(Some(coeff));
    }

    // Canonicalize `inside^(1/q)` — only emit when we actually simplified something
    // (or keep `b^(r/q)` form when `base` is an integer and `outside == 1` to match SymPy!).
    if b == 1 && outside == 1 && r > 1 {
        // E.g. 2**(3/2) would have outside=2; 2**(2/3) stays 2**(2/3) rather than 4**(1/3).
        let exp_id = arena.intern_rat(r as i64, q as i64)?;
        let inside_id = arena.intern_int(a as i64)?;
        let pow_id = arena.intern_pow_raw(inside_id, exp_id)?;
        if is_exact_one(arena, pow_k) {
            return Ok(Some(pow_id));
        }
        return arena.mul(pow_k, pow_id).map(Some);
    }

    let exp_id = arena.intern_rat(1, q as i64)?;
    let inside_id = if let Ok(s) = i64::try_from(inside) {
        arena.intern_int(s)?
    } else {
        arena.intern_big_int(IBig::from(inside))?
    };
    let root_id = arena.intern_pow_raw(inside_id, exp_id)?;
    if is_exact_one(arena, coeff) {
        return Ok(Some(root_id));
    }
    arena.mul(coeff, root_id).map(Some)
}
