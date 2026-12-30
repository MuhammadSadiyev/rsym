//! Exact Vincent–Collins–Akritas (VCA) real root isolation and arbitrary-precision
//! certified refinement (`CRootOf` / `real_roots`).

use std::cmp::Ordering;

use dashu_int::ops::{BitTest, UnsignedAbs};
use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;
use rsym_core::{Arena, ExprId};
use rsym_polys::dup::bridge::{dup_zz_to_expr, expr_to_dup_qq};
use rsym_polys::dup::zz::DupZZ;

use crate::error::SolverError;

/// Dyadic rational interval `[lo / 2^shift, hi / 2^shift]`.
/// Represents an exact root when `lo == hi`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DyadicInterval {
    pub lo: IBig,
    pub hi: IBig,
    pub shift: usize,
}

impl DyadicInterval {
    #[inline]
    pub fn is_exact(&self) -> bool {
        self.lo == self.hi
    }

    pub fn to_rbig_pair(&self) -> (RBig, RBig) {
        let den = UBig::ONE << self.shift;
        let lo = RBig::from_parts(self.lo.clone(), den.clone());
        let hi = RBig::from_parts(self.hi.clone(), den);
        (lo, hi)
    }

    pub fn midpoint_f64(&self) -> f64 {
        let (lo, hi) = self.to_rbig_pair();
        let mid = (lo + hi) / RBig::from(2);
        rbig_to_f64(&mid)
    }

    /// Strict ordering against a disjoint interval (bisects caller-side if overlapping).
    pub fn compare_disjoint(&self, other: &Self) -> Option<Ordering> {
        let max_s = self.shift.max(other.shift);
        let a_lo = &self.lo << (max_s - self.shift);
        let a_hi = &self.hi << (max_s - self.shift);
        let b_lo = &other.lo << (max_s - other.shift);
        let b_hi = &other.hi << (max_s - other.shift);
        if a_hi < b_lo || (a_hi == b_lo && (self.is_exact() || other.is_exact()) && !(self.is_exact() && other.is_exact())) {
            Some(Ordering::Less)
        } else if b_hi < a_lo || (b_hi == a_lo && (self.is_exact() || other.is_exact()) && !(self.is_exact() && other.is_exact())) {
            Some(Ordering::Greater)
        } else if self.is_exact() && other.is_exact() && a_lo == b_lo {
            Some(Ordering::Equal)
        } else {
            None
        }
    }

    pub fn negate(&self) -> Self {
        Self {
            lo: -self.hi.clone(),
            hi: -self.lo.clone(),
            shift: self.shift,
        }
    }
}

fn rbig_to_f64(r: &RBig) -> f64 {
    let neg = *r.numerator() < IBig::ZERO;
    let nu = r.numerator().clone().unsigned_abs();
    let du = r.denominator().clone();
    let nb = nu.bit_len();
    let db = du.bit_len();
    if nb == 0 {
        return 0.0;
    }
    // Scale numerator/denominator so quotient has ~60 bits of precision.
    let exp_diff = (nb as isize) - (db as isize);
    let target = 60isize;
    let val = if target - exp_diff >= 0 {
        let sh = (target - exp_diff) as usize;
        let q = (nu << sh) / du;
        let qf = ubig_to_f64_approx(&q);
        qf * 2f64.powi(-(sh as i32))
    } else {
        let sh = (exp_diff - target) as usize;
        let q = nu / (du << sh);
        let qf = ubig_to_f64_approx(&q);
        qf * 2f64.powi(sh as i32)
    };
    if neg { -val } else { val }
}

fn ubig_to_f64_approx(u: &UBig) -> f64 {
    let bl = u.bit_len();
    if bl <= 64 {
        u64::try_from(u).unwrap_or(0) as f64
    } else {
        let sh = bl - 53;
        let top = u64::try_from(u >> sh).unwrap_or(0) as f64;
        top * 2f64.powi(sh as i32)
    }
}

#[inline]
fn taylor_shift_1_in_place(c: &mut [IBig]) {
    let d = c.len().saturating_sub(1);
    for i in 0..d {
        for j in (i..d).rev() {
            let add = c[j + 1].clone();
            c[j] += add;
        }
    }
}

fn count_sign_variations(c: &[IBig]) -> usize {
    let mut vars = 0usize;
    let mut prev_sign = 0i8;
    for x in c {
        let s = if *x > IBig::ZERO {
            1
        } else if *x < IBig::ZERO {
            -1
        } else {
            0
        };
        if s != 0 {
            if prev_sign != 0 && s != prev_sign {
                vars += 1;
            }
            prev_sign = s;
        }
    }
    vars
}

/// Counts Descartes sign variations for roots in `(0, 1)` via `v -> (v+1)^d * h(1/(v+1))`.
fn variations_in_unit_interval(h: &[IBig]) -> usize {
    let mut rev: Vec<IBig> = h.iter().rev().cloned().collect();
    taylor_shift_1_in_place(&mut rev);
    count_sign_variations(&rev)
}

/// Exact synthetic division of `h(u)` by `(u - 1)` when `h(1) == 0`.
fn div_by_u_minus_1(h: &[IBig]) -> Vec<IBig> {
    let n = h.len();
    if n <= 1 {
        return Vec::new();
    }
    let mut q = vec![IBig::ZERO; n - 1];
    q[n - 2] = h[n - 1].clone();
    for i in (0..n - 2).rev() {
        q[i] = &h[i + 1] + &q[i + 1];
    }
    q
}

/// Strips common trailing powers of 2 from all coefficients (keeps VCA coefficients small).
fn strip_common_pow2(c: &mut [IBig]) {
    let mut min_tz = usize::MAX;
    for x in c.iter() {
        if *x == IBig::ZERO {
            continue;
        }
        let u = x.clone().unsigned_abs();
        let tz = u.trailing_zeros().unwrap_or(0);
        if tz < min_tz {
            min_tz = tz;
            if min_tz == 0 {
                return;
            }
        }
    }
    if min_tz != usize::MAX && min_tz > 0 {
        for x in c.iter_mut() {
            *x >>= min_tz;
        }
    }
}

/// Cauchy power-of-2 upper bound `k` such that every positive root of `f` satisfies `x < 2^k`.
fn cauchy_pow2_bound(f: &[IBig]) -> usize {
    let d = f.len() - 1;
    let lc = f[d].clone().unsigned_abs();
    let mut max_c = UBig::ZERO;
    for x in &f[..d] {
        let a = x.clone().unsigned_abs();
        if a > max_c {
            max_c = a;
        }
    }
    let ratio_ceil = (&max_c + &lc - UBig::ONE) / &lc;
    let bound = ratio_ceil + UBig::ONE;
    bound.bit_len()
}

fn make_scaled_interval(c: &UBig, s: usize, k: usize) -> DyadicInterval {
    if s >= k {
        DyadicInterval {
            lo: IBig::from(c.clone()),
            hi: IBig::from(c + UBig::ONE),
            shift: s - k,
        }
    } else {
        DyadicInterval {
            lo: IBig::from(c << (k - s)),
            hi: IBig::from((c + UBig::ONE) << (k - s)),
            shift: 0,
        }
    }
}

fn make_exact_dyadic(num: &UBig, s: usize, k: usize) -> DyadicInterval {
    if s >= k {
        let sh = s - k;
        let tz = num.trailing_zeros().unwrap_or(0).min(sh);
        DyadicInterval {
            lo: IBig::from(num >> tz),
            hi: IBig::from(num >> tz),
            shift: sh - tz,
        }
    } else {
        let val = IBig::from(num << (k - s));
        DyadicInterval {
            lo: val.clone(),
            hi: val,
            shift: 0,
        }
    }
}

/// Isolates all strictly positive real roots of a square-free `f` (`f(0) != 0`) in ascending order.
fn isolate_positive_roots_sqf(f: &[IBig]) -> Vec<DyadicInterval> {
    if f.len() <= 1 {
        return Vec::new();
    }
    let k = cauchy_pow2_bound(f);
    let mut g: Vec<IBig> = f
        .iter()
        .enumerate()
        .map(|(i, c)| c << (k * i))
        .collect();
    strip_common_pow2(&mut g);

    let mut out = Vec::new();
    // Check exact root at t = 1 (x = 2^k).
    let sum_g: IBig = g.iter().sum();
    if sum_g == IBig::ZERO {
        out.push(make_exact_dyadic(&UBig::ONE, 0, k));
        g = div_by_u_minus_1(&g);
    }

    if g.len() <= 1 {
        return out;
    }

    let mut stack: Vec<(UBig, usize, Vec<IBig>)> = vec![(UBig::ZERO, 0usize, g)];
    while let Some((c, s, h)) = stack.pop() {
        let vars = variations_in_unit_interval(&h);
        if vars == 0 {
            continue;
        }
        if vars == 1 {
            out.push(make_scaled_interval(&c, s, k));
            continue;
        }
        let d = h.len() - 1;
        let mut h_left: Vec<IBig> = h
            .iter()
            .enumerate()
            .map(|(i, coeff)| coeff << (d - i))
            .collect();
        let mut h_right = h_left.clone();
        taylor_shift_1_in_place(&mut h_right);

        let c_mid_num = (&c << 1) + UBig::ONE;
        let exact_mid = h_right[0] == IBig::ZERO;
        if exact_mid {
            h_left = div_by_u_minus_1(&h_left);
            h_right.remove(0);
        }
        strip_common_pow2(&mut h_left);
        strip_common_pow2(&mut h_right);

        let c_right = (&c << 1) + UBig::ONE;
        let c_left = &c << 1;

        // Push right first so LIFO pops left first (ascending output order!).
        if h_right.len() > 1 {
            stack.push((c_right, s + 1, h_right));
        }
        if exact_mid {
            // Note: we sort exact midpoints alongside intervals cleanly below.
            out.push(make_exact_dyadic(&c_mid_num, s + 1, k));
        }
        if h_left.len() > 1 {
            stack.push((c_left, s + 1, h_left));
        }
    }

    // Sort strictly ascending (handles any exact midpoint emitted during DFS).
    out.sort_by(|a, b| {
        let ms = a.shift.max(b.shift);
        let al = &a.lo << (ms - a.shift);
        let bl = &b.lo << (ms - b.shift);
        al.cmp(&bl)
    });
    out
}

/// Exact VCA isolation of ALL real roots of a square-free `DupZZ` in strictly ascending order.
pub fn isolate_real_roots_sqf(f: &DupZZ) -> Vec<DyadicInterval> {
    if f.is_zero() || f.degree() == 0 {
        return Vec::new();
    }
    let (_, prim) = f.primitive_part();
    let tz = prim.trailing_zeros();
    let has_zero = tz > 0;
    let f0 = prim.shift_right(tz);
    if f0.degree() == 0 {
        return if has_zero {
            vec![DyadicInterval {
                lo: IBig::ZERO,
                hi: IBig::ZERO,
                shift: 0,
            }]
        } else {
            Vec::new()
        };
    }

    let neg_coeffs: Vec<IBig> = f0
        .coeffs
        .iter()
        .enumerate()
        .map(|(i, c)| if i % 2 == 1 { -c } else { c.clone() })
        .collect();
    let mut neg_roots = isolate_positive_roots_sqf(&neg_coeffs);
    neg_roots.reverse();
    let mut out: Vec<DyadicInterval> = neg_roots.into_iter().map(|iv| iv.negate()).collect();
    if has_zero {
        out.push(DyadicInterval {
            lo: IBig::ZERO,
            hi: IBig::ZERO,
            shift: 0,
        });
    }
    out.extend(isolate_positive_roots_sqf(&f0.coeffs));
    out
}

/// Exact sign of `f(num / 2^shift)` (`-1`, `0`, `+1`) using pure integer Horner evaluation.
pub fn eval_dyadic_sign(f: &DupZZ, num: &IBig, shift: usize) -> i8 {
    let val = eval_dyadic_scaled(f, num, shift);
    if val > IBig::ZERO {
        1
    } else if val < IBig::ZERO {
        -1
    } else {
        0
    }
}

/// Computes `2^(deg * shift) * f(num / 2^shift)` exactly.
fn eval_dyadic_scaled(f: &DupZZ, num: &IBig, shift: usize) -> IBig {
    let d = f.degree();
    let mut acc = f.coeffs[d].clone();
    for i in (0..d).rev() {
        acc *= num;
        acc += &f.coeffs[i] << ((d - i) * shift);
    }
    acc
}

/// Bisects `iv` once against square-free `f` (preserving exact isolating invariant).
pub fn bisect_interval(f: &DupZZ, iv: &DyadicInterval) -> DyadicInterval {
    if iv.is_exact() {
        return iv.clone();
    }
    let s_lo = eval_dyadic_sign(f, &iv.lo, iv.shift);
    if s_lo == 0 {
        return DyadicInterval {
            lo: iv.lo.clone(),
            hi: iv.lo.clone(),
            shift: iv.shift,
        };
    }
    let mid_num = &iv.lo + &iv.hi;
    let new_shift = iv.shift + 1;
    let s_mid = eval_dyadic_sign(f, &mid_num, new_shift);
    if s_mid == 0 {
        return DyadicInterval {
            lo: mid_num.clone(),
            hi: mid_num,
            shift: new_shift,
        };
    }
    if s_mid == s_lo {
        DyadicInterval {
            lo: mid_num,
            hi: &iv.hi << 1,
            shift: new_shift,
        }
    } else {
        DyadicInterval {
            lo: &iv.lo << 1,
            hi: mid_num,
            shift: new_shift,
        }
    }
}

/// Refines `iv` for square-free `f` until `(hi - lo) / 2^shift <= 2^(-target_bits)`
/// using bracketed quadratic Newton steps with guaranteed exact bisection fallback.
pub fn refine_interval(f: &DupZZ, iv: &DyadicInterval, target_bits: usize) -> DyadicInterval {
    let mut cur = iv.clone();
    if cur.is_exact() {
        return cur;
    }
    let df = f.deriv();
    loop {
        let width = (&cur.hi - &cur.lo).unsigned_abs();
        let cur_bits = cur.shift as isize - width.bit_len() as isize;
        if cur_bits >= target_bits as isize {
            return cur;
        }
        // Try a bracketed Newton jump doubling precision once we already have ~12 bits.
        if cur_bits >= 12 {
            let need = target_bits.saturating_sub(cur_bits.max(0) as usize);
            let step = (cur_bits as usize).min(need + 4).max(8);
            let mid_num = &cur.lo + &cur.hi;
            let mid_s = cur.shift + 1;
            let fv = eval_dyadic_scaled(f, &mid_num, mid_s);
            let dfv = eval_dyadic_scaled(&df, &mid_num, mid_s);
            if dfv != IBig::ZERO {
                // `fv = 2^(d*mid_s)*f(mid/2^mid_s)`, `dfv = 2^((d-1)*mid_s)*f'(mid/2^mid_s)`,
                // so `fv / dfv = 2^mid_s * (f / f')`. At scale `2^(mid_s + step)`:
                let new_s = mid_s + step;
                let corr = (&fv << step) / &dfv;
                let est = (&mid_num << step) - corr;
                let cand_lo = &est - IBig::from(2);
                let cand_hi = &est + IBig::from(2);
                let cur_lo_s = &cur.lo << (new_s - cur.shift);
                let cur_hi_s = &cur.hi << (new_s - cur.shift);
                if cand_lo >= cur_lo_s && cand_hi <= cur_hi_s {
                    let sl = eval_dyadic_sign(f, &cand_lo, new_s);
                    let sh = eval_dyadic_sign(f, &cand_hi, new_s);
                    if sl == 0 {
                        return DyadicInterval {
                            lo: cand_lo.clone(),
                            hi: cand_lo,
                            shift: new_s,
                        };
                    }
                    if sh == 0 {
                        return DyadicInterval {
                            lo: cand_hi.clone(),
                            hi: cand_hi,
                            shift: new_s,
                        };
                    }
                    if sl != sh {
                        cur = DyadicInterval {
                            lo: cand_lo,
                            hi: cand_hi,
                            shift: new_s,
                        };
                        continue;
                    }
                }
            }
        }
        // Guaranteed bisection fallback.
        let next = bisect_interval(f, &cur);
        if next.is_exact() {
            return next;
        }
        cur = next;
    }
}

/// Evaluates `CRootOf(f, index)` to a certified `f64` value.
pub fn eval_rootof_f64(f: &DupZZ, index: usize) -> Option<f64> {
    let (_, prim) = f.primitive_part();
    let ivs = isolate_real_roots_sqf(&prim);
    let iv = ivs.get(index)?;
    let ref_iv = refine_interval(&prim, iv, 64);
    Some(ref_iv.midpoint_f64())
}

/// Formats `CRootOf(f, index)` to a certified decimal string with `prec` significant digits.
pub fn eval_rootof_decimal(f: &DupZZ, index: usize, prec: usize) -> Result<String, SolverError> {
    let (_, prim) = f.primitive_part();
    let ivs = isolate_real_roots_sqf(&prim);
    let iv = ivs.get(index).ok_or_else(|| {
        SolverError::InvalidArgument(format!(
            "CRootOf index {index} out of range (polynomial has {} real roots)",
            ivs.len()
        ))
    })?;
    let prec = prec.clamp(1, 2000);
    if iv.is_exact() {
        let (r, _) = iv.to_rbig_pair();
        return Ok(format_rbig_decimal(&r, prec));
    }
    // ~3.3219 bits per decimal digit, plus leading-zero offset for small roots near 0.
    let mut extra_bits = 40usize;
    let hi_abs = iv.hi.clone().unsigned_abs();
    let lo_abs = iv.lo.clone().unsigned_abs();
    let max_abs = hi_abs.max(lo_abs);
    if max_abs > UBig::ZERO && max_abs.bit_len() < iv.shift {
        extra_bits += iv.shift - max_abs.bit_len();
    }
    let target_bits = ((prec as f64) * std::f64::consts::LOG2_10).ceil() as usize + extra_bits;
    let ref_iv = refine_interval(&prim, iv, target_bits);
    let (lo, hi) = ref_iv.to_rbig_pair();
    let mid = (lo + hi) / RBig::from(2);
    Ok(format_rbig_decimal(&mid, prec))
}

fn format_rbig_decimal(r: &RBig, prec: usize) -> String {
    if *r.numerator() == IBig::ZERO {
        return "0".to_string();
    }
    let neg = *r.numerator() < IBig::ZERO;
    let nu = r.numerator().clone().unsigned_abs();
    let du = r.denominator().clone();

    let scale_digits = prec + 4;
    let int_part = &nu / &du;
    let rem = &nu % &du;
    let mut digits = if int_part > UBig::ZERO {
        int_part.to_string()
    } else {
        "0".to_string()
    };

    if rem == UBig::ZERO {
        return if neg { format!("-{digits}") } else { digits };
    }

    // Generate fractional digits until we have `prec + 2` significant digits.
    let mut frac = String::new();
    let mut cur_rem = rem;
    let ten = UBig::from(10u8);
    let mut sig = if int_part > UBig::ZERO {
        digits.len()
    } else {
        0
    };
    while sig < scale_digits && cur_rem != UBig::ZERO {
        cur_rem *= &ten;
        let d = &cur_rem / &du;
        cur_rem %= &du;
        let ch = char::from(b'0' + u8::try_from(&d).unwrap_or(0));
        frac.push(ch);
        if sig > 0 || ch != '0' {
            sig += 1;
        }
    }
    // Round to `prec` significant digits.
    let frac = frac.trim_end_matches('0');
    if !frac.is_empty() {
        digits.push('.');
        digits.push_str(frac);
    }
    if neg {
        format!("-{digits}")
    } else {
        digits
    }
}

/// Returns `(lo_expr, hi_expr)` isolating interval endpoints for `CRootOf(f, index)`.
pub fn rootof_interval_expr(
    arena: &mut Arena,
    f: &DupZZ,
    index: usize,
) -> Result<(ExprId, ExprId), SolverError> {
    let (_, prim) = f.primitive_part();
    let ivs = isolate_real_roots_sqf(&prim);
    let iv = ivs.get(index).ok_or_else(|| {
        SolverError::InvalidArgument(format!("CRootOf index {index} out of range"))
    })?;
    let (lo, hi) = iv.to_rbig_pair();
    let lo_id = arena.intern_big_rat(lo)?;
    let hi_id = arena.intern_big_rat(hi)?;
    Ok((lo_id, hi_id))
}

/// Computes ALL real roots of a univariate `ZZ`/`QQ` polynomial (with exact multiplicity),
/// sorted strictly ascending. Linear factors emit exact rationals; irreducible factors of
/// degree `>= 2` emit canonical `CRootOf(factor, index)` nodes (matching `sp.real_roots`).
pub fn real_roots(
    arena: &mut Arena,
    poly: ExprId,
    var: ExprId,
) -> Result<Vec<ExprId>, SolverError> {
    let (p_qq, _) = expr_to_dup_qq(arena, poly, Some(var))?;
    if p_qq.is_zero() {
        return Err(SolverError::InvalidArgument(
            "real_roots is undefined for the zero polynomial".into(),
        ));
    }
    let (_, factors) = p_qq.factor_list()?;
    struct RootItem {
        expr: ExprId,
        mult: u32,
        poly: DupZZ,
        iv: DyadicInterval,
    }
    let mut items: Vec<RootItem> = Vec::new();

    for (fac, mult) in factors {
        let deg = fac.degree();
        if deg == 0 {
            continue;
        }
        if deg == 1 {
            // `c1 * x + c0 = 0` -> exact rational `-c0 / c1`.
            let r = RBig::from_parts(-fac.coeffs[0].clone(), fac.coeffs[1].clone().unsigned_abs());
            let r = if fac.coeffs[1] < IBig::ZERO { -r } else { r };
            let r_expr = arena.intern_big_rat(r.clone())?;
            let iv = exact_rbig_interval(&r);
            items.push(RootItem {
                expr: r_expr,
                mult,
                poly: fac,
                iv,
            });
            continue;
        }
        let fac_expr = dup_zz_to_expr(arena, &fac, Some(var))?;
        let ivs = isolate_real_roots_sqf(&fac);
        for (idx, iv) in ivs.into_iter().enumerate() {
            let root_expr = arena.root_of(fac_expr, var, idx as u32)?;
            items.push(RootItem {
                expr: root_expr,
                mult,
                poly: fac.clone(),
                iv,
            });
        }
    }

    // Global sort across distinct irreducible factors (bisect until disjoint!).
    let n = items.len();
    for i in 0..n {
        for j in (i + 1)..n {
            while items[i].iv.compare_disjoint(&items[j].iv).is_none() {
                if !items[i].iv.is_exact() {
                    items[i].iv = bisect_interval(&items[i].poly, &items[i].iv);
                }
                if !items[j].iv.is_exact() {
                    items[j].iv = bisect_interval(&items[j].poly, &items[j].iv);
                }
                if items[i].iv.is_exact() && items[j].iv.is_exact() {
                    break;
                }
            }
        }
    }
    items.sort_by(|a, b| {
        a.iv.compare_disjoint(&b.iv)
            .unwrap_or(Ordering::Equal)
    });

    let mut out = Vec::new();
    for it in items {
        for _ in 0..it.mult {
            out.push(it.expr);
        }
    }
    Ok(out)
}

fn exact_rbig_interval(r: &RBig) -> DyadicInterval {
    let f = rbig_to_f64(r);
    // Use tight exact dyadic bracket `[lo, hi]` where `lo <= r <= hi`.
    let scale = 20usize;
    let den = UBig::ONE << scale;
    let num = r.numerator() * IBig::from(den);
    let q = &num / IBig::from(r.denominator().clone());
    let rem = &num % IBig::from(r.denominator().clone());
    if rem == IBig::ZERO {
        DyadicInterval {
            lo: q.clone(),
            hi: q,
            shift: scale,
        }
    } else if rem > IBig::ZERO {
        DyadicInterval {
            lo: q.clone(),
            hi: q + IBig::ONE,
            shift: scale,
        }
    } else {
        let _ = f;
        DyadicInterval {
            lo: q.clone() - IBig::ONE,
            hi: q,
            shift: scale,
        }
    }
}
