//! Formal truncated Laurent–Puiseux–Logarithmic series ring with $O(N^2)$ recurrences.
//!
//! Never expands via repeated symbolic differentiation! All elementary functions use
//! direct truncated power-series recurrences over exact `ExprId` coefficients (with
//! fast numeric paths bypassing `expand`/`cancel` on bare numbers).

use std::cmp::Ordering;

use dashu_int::IBig;
use dashu_ratio::RBig;
use rsym_core::{Arena, AssumptionBits, ExprId, ExprNode, MathConst, TriBool, UnaryOp, num};
use rustc_hash::FxHashMap;

use crate::error::CalculusError;
use crate::sign::{depends_on, determine_sign, expr_is_zero_exact, expr_simplify_coeff};

/// Safety budget preventing runaway cancellation or series blow-up.
#[derive(Copy, Clone, Debug)]
pub struct SeriesBudget {
    pub max_order: usize,
}

impl Default for SeriesBudget {
    fn default() -> Self {
        Self { max_order: 128 }
    }
}

/// Truncated formal series:
/// `sum_{k=0}^{L-1} coeffs[k] * t^((start_num + k) / step_den) [+ O(t^((start_num + L) / step_den))]`.
#[derive(Clone, Debug)]
pub struct FormalSeries {
    pub start_num: i64,
    pub step_den: u32,
    pub coeffs: Vec<ExprId>,
    pub exact: bool,
}

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[inline]
fn lcm_u32(a: u32, b: u32) -> Result<u32, CalculusError> {
    let g = gcd_u64(a as u64, b as u64);
    let l = (a as u64 / g)
        .checked_mul(b as u64)
        .ok_or_else(|| CalculusError::InvalidArgument("Puiseux step denominator overflow".into()))?;
    u32::try_from(l)
        .map_err(|_| CalculusError::InvalidArgument("Puiseux step denominator overflow".into()))
}

#[inline]
fn fast_add(arena: &mut Arena, a: ExprId, b: ExprId) -> Result<ExprId, CalculusError> {
    if num::is_any_zero(arena, a) {
        return Ok(b);
    }
    if num::is_any_zero(arena, b) {
        return Ok(a);
    }
    if num::is_number(arena, a) && num::is_number(arena, b) {
        return Ok(num::num_add(arena, a, b)?);
    }
    Ok(arena.add(a, b)?)
}

#[inline]
fn fast_sub(arena: &mut Arena, a: ExprId, b: ExprId) -> Result<ExprId, CalculusError> {
    if num::is_any_zero(arena, b) {
        return Ok(a);
    }
    if num::is_any_zero(arena, a) {
        return fast_neg(arena, b);
    }
    if num::is_number(arena, a) && num::is_number(arena, b) {
        let nb = num::num_neg(arena, b)?;
        return Ok(num::num_add(arena, a, nb)?);
    }
    Ok(arena.sub(a, b)?)
}

#[inline]
fn fast_neg(arena: &mut Arena, a: ExprId) -> Result<ExprId, CalculusError> {
    if num::is_any_zero(arena, a) {
        return Ok(a);
    }
    if num::is_number(arena, a) {
        return Ok(num::num_neg(arena, a)?);
    }
    Ok(arena.neg(a)?)
}

#[inline]
fn fast_mul(arena: &mut Arena, a: ExprId, b: ExprId) -> Result<ExprId, CalculusError> {
    if num::is_any_zero(arena, a) || num::is_any_zero(arena, b) {
        return Ok(arena.intern_int(0)?);
    }
    if num::is_exact_one(arena, a) {
        return Ok(b);
    }
    if num::is_exact_one(arena, b) {
        return Ok(a);
    }
    if num::is_number(arena, a) && num::is_number(arena, b) {
        return Ok(num::num_mul(arena, a, b)?);
    }
    Ok(arena.mul(a, b)?)
}

#[inline]
fn fast_div_i64(arena: &mut Arena, a: ExprId, d: i64) -> Result<ExprId, CalculusError> {
    if num::is_any_zero(arena, a) || d == 1 {
        return Ok(a);
    }
    let inv_d = arena.intern_rat(1, d)?;
    fast_mul(arena, a, inv_d)
}

#[inline]
fn fast_mul_i64(arena: &mut Arena, a: ExprId, k: i64) -> Result<ExprId, CalculusError> {
    if num::is_any_zero(arena, a) || k == 0 {
        return Ok(arena.intern_int(0)?);
    }
    if k == 1 {
        return Ok(a);
    }
    let kid = arena.intern_int(k)?;
    fast_mul(arena, a, kid)
}

#[inline]
fn fast_div(arena: &mut Arena, a: ExprId, b: ExprId) -> Result<ExprId, CalculusError> {
    if num::is_any_zero(arena, a) {
        return Ok(a);
    }
    if num::is_exact_one(arena, b) {
        return Ok(a);
    }
    if num::is_number(arena, a) && num::is_number(arena, b) {
        let inv_b = num::num_inv(arena, b)?;
        return Ok(num::num_mul(arena, a, inv_b)?);
    }
    Ok(arena.div(a, b)?)
}

fn rat_to_expr(arena: &mut Arena, num: i64, den: u32) -> Result<ExprId, CalculusError> {
    Ok(arena.intern_rat(num, den as i64)?)
}

fn rbig_from_parts_i64(num: i64, den: u32) -> RBig {
    RBig::from_parts(IBig::from(num), (den as u64).into())
}

impl FormalSeries {
    pub fn zero() -> Self {
        Self {
            start_num: 0,
            step_den: 1,
            coeffs: Vec::new(),
            exact: true,
        }
    }

    pub fn zero_with_order(trunc_num: i64, step_den: u32) -> Self {
        Self {
            start_num: trunc_num,
            step_den,
            coeffs: Vec::new(),
            exact: false,
        }
    }

    pub fn constant(arena: &Arena, c: ExprId) -> Self {
        if num::is_any_zero(arena, c) {
            Self::zero()
        } else {
            Self {
                start_num: 0,
                step_den: 1,
                coeffs: vec![c],
                exact: true,
            }
        }
    }

    pub fn var(arena: &mut Arena) -> Result<Self, CalculusError> {
        Ok(Self {
            start_num: 1,
            step_den: 1,
            coeffs: vec![arena.intern_int(1)?],
            exact: true,
        })
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.exact && self.coeffs.is_empty()
    }

    #[inline]
    pub fn trunc_num(&self) -> i64 {
        self.start_num + self.coeffs.len() as i64
    }

    #[inline]
    pub fn trunc_f64(&self) -> f64 {
        self.trunc_num() as f64 / self.step_den as f64
    }

    #[inline]
    pub fn val_f64(&self) -> f64 {
        self.start_num as f64 / self.step_den as f64
    }

    pub fn has_leading(&self) -> bool {
        !self.coeffs.is_empty()
    }

    pub fn leading_coeff(&self) -> Option<ExprId> {
        self.coeffs.first().copied()
    }

    pub fn leading_exp(&self) -> RBig {
        rbig_from_parts_i64(self.start_num, self.step_den)
    }

    /// Upsamples `self` so its step denominator equals `new_den` (must be a multiple of `self.step_den`).
    pub fn refine_step(&self, arena: &mut Arena, new_den: u32) -> Result<Self, CalculusError> {
        if self.step_den == new_den {
            return Ok(self.clone());
        }
        let mult = (new_den / self.step_den) as usize;
        if self.coeffs.is_empty() {
            return Ok(Self {
                start_num: self.start_num * mult as i64,
                step_den: new_den,
                coeffs: Vec::new(),
                exact: self.exact,
            });
        }
        let zero = arena.intern_int(0)?;
        let out_len = (self.coeffs.len() - 1) * mult + 1;
        let mut coeffs = vec![zero; out_len];
        for (i, &c) in self.coeffs.iter().enumerate() {
            coeffs[i * mult] = c;
        }
        // If truncated, keep the exact same truncation point `trunc_num * mult`.
        if !self.exact {
            coeffs.resize(self.coeffs.len() * mult, zero);
        }
        Ok(Self {
            start_num: self.start_num * mult as i64,
            step_den: new_den,
            coeffs,
            exact: self.exact,
        })
    }

    /// Removes exact/symbolically-zero leading coefficients (advancing `start_num`).
    pub fn trim_leading(&mut self, arena: &mut Arena) -> Result<(), CalculusError> {
        let mut skip = 0usize;
        while skip < self.coeffs.len() {
            let c = self.coeffs[skip];
            if num::is_any_zero(arena, c) {
                skip += 1;
                continue;
            }
            if num::is_number(arena, c) {
                break;
            }
            let simplified = expr_simplify_coeff(arena, c)?;
            if expr_is_zero_exact(arena, simplified)? {
                skip += 1;
            } else {
                self.coeffs[skip] = simplified;
                break;
            }
        }
        if skip > 0 {
            self.coeffs.drain(0..skip);
            self.start_num += skip as i64;
        }
        if self.exact {
            while self.coeffs.last().is_some_and(|&c| num::is_any_zero(arena, c)) {
                self.coeffs.pop();
            }
            if self.coeffs.is_empty() {
                self.start_num = 0;
                self.step_den = 1;
            }
        }
        Ok(())
    }

    /// Truncates series so all retained terms have exponent strictly less than `max_num / step_den`.
    pub fn truncate_at(&mut self, max_num: i64) {
        if self.exact && self.trunc_num() <= max_num {
            return;
        }
        if self.start_num >= max_num {
            self.coeffs.clear();
            self.start_num = max_num;
            self.exact = false;
            return;
        }
        let keep = (max_num - self.start_num) as usize;
        if keep < self.coeffs.len() {
            self.coeffs.truncate(keep);
            self.exact = false;
        }
    }

    /// Returns the coefficient of `t^0` (0 if out of range).
    pub fn const_term(&self, arena: &mut Arena) -> Result<ExprId, CalculusError> {
        if self.start_num > 0 {
            return Ok(arena.intern_int(0)?);
        }
        let idx = (-self.start_num) as usize;
        Ok(self.coeffs.get(idx).copied().unwrap_or(arena.intern_int(0)?))
    }

    pub fn neg(&self, arena: &mut Arena) -> Result<Self, CalculusError> {
        let mut coeffs = Vec::with_capacity(self.coeffs.len());
        for &c in &self.coeffs {
            coeffs.push(fast_neg(arena, c)?);
        }
        Ok(Self {
            start_num: self.start_num,
            step_den: self.step_den,
            coeffs,
            exact: self.exact,
        })
    }

    pub fn scale(&self, arena: &mut Arena, s: ExprId) -> Result<Self, CalculusError> {
        if num::is_any_zero(arena, s) {
            return Ok(Self::zero());
        }
        if num::is_exact_one(arena, s) {
            return Ok(self.clone());
        }
        let mut coeffs = Vec::with_capacity(self.coeffs.len());
        for &c in &self.coeffs {
            coeffs.push(fast_mul(arena, c, s)?);
        }
        let mut out = Self {
            start_num: self.start_num,
            step_den: self.step_den,
            coeffs,
            exact: self.exact,
        };
        out.trim_leading(arena)?;
        Ok(out)
    }

    pub fn add(&self, arena: &mut Arena, other: &Self) -> Result<Self, CalculusError> {
        if self.is_zero() {
            return Ok(other.clone());
        }
        if other.is_zero() {
            return Ok(self.clone());
        }
        let den = lcm_u32(self.step_den, other.step_den)?;
        let a = self.refine_step(arena, den)?;
        let b = other.refine_step(arena, den)?;

        let exact = a.exact && b.exact;
        let start = a.start_num.min(b.start_num);
        let end = match (a.exact, b.exact) {
            (true, true) => a.trunc_num().max(b.trunc_num()),
            (false, true) => a.trunc_num(),
            (true, false) => b.trunc_num(),
            (false, false) => a.trunc_num().min(b.trunc_num()),
        };
        if end <= start {
            return Ok(Self::zero_with_order(end, den));
        }
        let len = (end - start) as usize;
        let zero = arena.intern_int(0)?;
        let mut coeffs = vec![zero; len];
        for (i, &c) in a.coeffs.iter().enumerate() {
            let exp = a.start_num + i as i64;
            if exp < end && !num::is_any_zero(arena, c) {
                coeffs[(exp - start) as usize] = c;
            }
        }
        for (i, &c) in b.coeffs.iter().enumerate() {
            let exp = b.start_num + i as i64;
            if exp < end && !num::is_any_zero(arena, c) {
                let idx = (exp - start) as usize;
                coeffs[idx] = fast_add(arena, coeffs[idx], c)?;
            }
        }
        let mut out = Self {
            start_num: start,
            step_den: den,
            coeffs,
            exact,
        };
        out.trim_leading(arena)?;
        Ok(out)
    }

    pub fn sub(&self, arena: &mut Arena, other: &Self) -> Result<Self, CalculusError> {
        let neg_b = other.neg(arena)?;
        self.add(arena, &neg_b)
    }

    pub fn mul(&self, arena: &mut Arena, other: &Self) -> Result<Self, CalculusError> {
        if self.is_zero() || other.is_zero() {
            return Ok(Self::zero());
        }
        if !self.has_leading() || !other.has_leading() {
            let den = lcm_u32(self.step_den, other.step_den)?;
            let a = self.refine_step(arena, den)?;
            let b = other.refine_step(arena, den)?;
            let trunc = (a.start_num + b.trunc_num()).min(b.start_num + a.trunc_num());
            return Ok(Self::zero_with_order(trunc, den));
        }
        let den = lcm_u32(self.step_den, other.step_den)?;
        let a = self.refine_step(arena, den)?;
        let b = other.refine_step(arena, den)?;

        let start = a.start_num + b.start_num;
        let exact = a.exact && b.exact;
        let out_len = match (a.exact, b.exact) {
            (true, true) => a.coeffs.len() + b.coeffs.len() - 1,
            (false, true) => a.coeffs.len(),
            (true, false) => b.coeffs.len(),
            (false, false) => a.coeffs.len().min(b.coeffs.len()),
        };
        let zero = arena.intern_int(0)?;
        let mut coeffs = vec![zero; out_len];
        for (i, &ai) in a.coeffs.iter().enumerate() {
            if i >= out_len || num::is_any_zero(arena, ai) {
                continue;
            }
            let max_j = b.coeffs.len().min(out_len - i);
            for j in 0..max_j {
                let bj = b.coeffs[j];
                if num::is_any_zero(arena, bj) {
                    continue;
                }
                let prod = fast_mul(arena, ai, bj)?;
                coeffs[i + j] = fast_add(arena, coeffs[i + j], prod)?;
            }
        }
        let mut out = Self {
            start_num: start,
            step_den: den,
            coeffs,
            exact,
        };
        out.trim_leading(arena)?;
        Ok(out)
    }

    /// Computes `1 / self` in `O(N^2)`.
    pub fn inv(&self, arena: &mut Arena, rel_len: usize) -> Result<Self, CalculusError> {
        let mut f = self.clone();
        f.trim_leading(arena)?;
        if f.is_zero() {
            return Err(CalculusError::PoleError("division by zero series".into()));
        }
        let Some(lead) = f.leading_coeff() else {
            return Err(CalculusError::BudgetExceeded {
                kind: "series_order_loss_in_inv",
                limit: rel_len,
            });
        };
        let one = arena.intern_int(1)?;
        let inv_lead = fast_div(arena, one, lead)?;
        let start = -f.start_num;
        let den = f.step_den;

        // Exact monomial `c * t^v` -> `c^{-1} * t^{-v}` (exact!).
        if f.exact && f.coeffs.len() == 1 {
            return Ok(Self {
                start_num: start,
                step_den: den,
                coeffs: vec![inv_lead],
                exact: true,
            });
        }

        let m = if f.exact { rel_len.max(1) } else { f.coeffs.len() };
        let zero = arena.intern_int(0)?;
        let mut u = vec![zero; m];
        for (slot, &fc) in u.iter_mut().zip(f.coeffs.iter()).take(m).skip(1) {
            if !num::is_any_zero(arena, fc) {
                *slot = fast_mul(arena, fc, inv_lead)?;
            }
        }

        let mut r = vec![zero; m];
        r[0] = arena.intern_int(1)?;
        for k in 1..m {
            let mut acc = zero;
            for j in 1..=k {
                let uj = u[j];
                if num::is_any_zero(arena, uj) {
                    continue;
                }
                let rkj = r[k - j];
                if num::is_any_zero(arena, rkj) {
                    continue;
                }
                let prod = fast_mul(arena, uj, rkj)?;
                acc = fast_add(arena, acc, prod)?;
            }
            if !num::is_any_zero(arena, acc) {
                r[k] = fast_neg(arena, acc)?;
            }
        }
        for slot in &mut r {
            if !num::is_any_zero(arena, *slot) {
                *slot = fast_mul(arena, *slot, inv_lead)?;
            }
        }
        Ok(Self {
            start_num: start,
            step_den: den,
            coeffs: r,
            exact: false,
        })
    }

    /// Raises `self` to a constant exact integer exponent `k` via binary exponentiation.
    pub fn pow_int(&self, arena: &mut Arena, k: i64, rel_len: usize) -> Result<Self, CalculusError> {
        if k == 0 {
            let one = arena.intern_int(1)?;
            return Ok(Self::constant(arena, one));
        }
        let (mut base, mut e) = if k < 0 {
            (self.inv(arena, rel_len)?, (-k) as u64)
        } else {
            (self.clone(), k as u64)
        };
        let one = arena.intern_int(1)?;
        let mut acc = Self::constant(arena, one);
        while e > 0 {
            if (e & 1) != 0 {
                acc = acc.mul(arena, &base)?;
            }
            e >>= 1;
            if e > 0 {
                base = base.mul(arena, &base)?;
            }
        }
        Ok(acc)
    }

    /// Raises `self` to a constant rational or symbolic exponent `alpha` using the
    /// $O(N^2)$ binomial recurrence `m P_m = sum_{k=1}^m ((alpha + 1) k - m) u_k P_{m-k}`.
    pub fn pow_const(
        &self,
        arena: &mut Arena,
        alpha: ExprId,
        log_sym: ExprId,
        rel_len: usize,
    ) -> Result<Self, CalculusError> {
        if let Some(k) = num::as_i64(arena, alpha) {
            return self.pow_int(arena, k, rel_len);
        }
        let mut f = self.clone();
        f.trim_leading(arena)?;
        if f.is_zero() {
            if determine_sign(arena, alpha)? == Some(1) {
                return Ok(Self::zero());
            }
            return Err(CalculusError::PoleError("0 raised to non-positive power".into()));
        }
        let Some(lead) = f.leading_coeff() else {
            return Err(CalculusError::BudgetExceeded {
                kind: "series_order_loss_in_pow",
                limit: rel_len,
            });
        };

        let (out_start, out_den) = if let Some((p, q)) = num::as_small_rat(arena, alpha) {
            let num_v = (f.start_num as i128) * (p as i128);
            let den_v = (f.step_den as u64) * q;
            let g = gcd_u64(num_v.unsigned_abs() as u64, den_v);
            let rn = i64::try_from(num_v / g as i128).map_err(|_| {
                CalculusError::InvalidArgument("Puiseux exponent numerator overflow".into())
            })?;
            let rd = u32::try_from(den_v / g).map_err(|_| {
                CalculusError::InvalidArgument("Puiseux exponent denominator overflow".into())
            })?;
            (rn, rd)
        } else if f.start_num == 0 {
            (0, f.step_den)
        } else {
            // Non-rational exponent with non-zero valuation: `exp(alpha * log(f))`.
            let lf = f.log(arena, log_sym, rel_len)?;
            let prod = lf.scale(arena, alpha)?;
            return prod.exp(arena, log_sym, rel_len);
        };

        let lead_pow = arena.pow(lead, alpha)?;
        if f.exact && f.coeffs.len() == 1 {
            return Ok(Self {
                start_num: out_start,
                step_den: out_den,
                coeffs: vec![lead_pow],
                exact: true,
            });
        }

        // Compute `(1 + u)^alpha` in `f`'s relative step!
        let m = if f.exact { rel_len.max(1) } else { f.coeffs.len() };
        let one = arena.intern_int(1)?;
        let inv_lead = fast_div(arena, one, lead)?;
        let zero = arena.intern_int(0)?;
        let mut u = vec![zero; m];
        for (slot, &fc) in u.iter_mut().zip(f.coeffs.iter()).take(m).skip(1) {
            if !num::is_any_zero(arena, fc) {
                *slot = fast_mul(arena, fc, inv_lead)?;
            }
        }
        let one = arena.intern_int(1)?;
        let alpha_p1 = fast_add(arena, alpha, one)?;
        let mut p_coeffs = vec![zero; m];
        p_coeffs[0] = one;
        for k in 1..m {
            let mut acc = zero;
            for j in 1..=k {
                let uj = u[j];
                let pkj = p_coeffs[k - j];
                if num::is_any_zero(arena, uj) || num::is_any_zero(arena, pkj) {
                    continue;
                }
                let t1 = fast_mul_i64(arena, alpha_p1, j as i64)?;
                let ki = arena.intern_int(k as i64)?;
                let coef = fast_sub(arena, t1, ki)?;
                let prod = fast_mul(arena, uj, pkj)?;
                let term = fast_mul(arena, coef, prod)?;
                acc = fast_add(arena, acc, term)?;
            }
            if !num::is_any_zero(arena, acc) {
                p_coeffs[k] = fast_div_i64(arena, acc, k as i64)?;
            }
        }
        for slot in &mut p_coeffs {
            if !num::is_any_zero(arena, *slot) {
                *slot = fast_mul(arena, *slot, lead_pow)?;
            }
        }

        // Map relative step `f.step_den` onto `out_den` if Puiseux fraction changed.
        let target_den = lcm_u32(out_den, f.step_den)?;
        let scale_f = (target_den / f.step_den) as usize;
        let scale_s = target_den / out_den;
        let mut out = if scale_f == 1 {
            Self {
                start_num: out_start * scale_s as i64,
                step_den: target_den,
                coeffs: p_coeffs,
                exact: false,
            }
        } else {
            let mut coeffs = vec![zero; p_coeffs.len() * scale_f];
            for (i, c) in p_coeffs.into_iter().enumerate() {
                coeffs[i * scale_f] = c;
            }
            Self {
                start_num: out_start * scale_s as i64,
                step_den: target_den,
                coeffs,
                exact: false,
            }
        };
        out.trim_leading(arena)?;
        Ok(out)
    }

    /// Computes `exp(self)` in `O(N^2)`. Extracts linear rational `log_sym` constant term
    /// as a valuation shift `exp(q * log(t)) = t^q` (handling `x**x`, Gruntz rewrites, etc.).
    pub fn exp(
        &self,
        arena: &mut Arena,
        log_sym: ExprId,
        rel_len: usize,
    ) -> Result<Self, CalculusError> {
        let mut f = self.clone();
        f.trim_leading(arena)?;
        if f.is_zero() {
            let one = arena.intern_int(1)?;
            return Ok(Self::constant(arena, one));
        }
        if f.start_num < 0 {
            return Err(CalculusError::PoleError(
                "essential singularity in exp(series with negative valuation)".into(),
            ));
        }

        let c0 = f.const_term(arena)?;
        let (log_q, c_rem) = split_linear_log_coeff(arena, c0, log_sym)?;
        let exp_rem = arena.exp(c_rem)?;

        // Extract valuation shift from `q * log_sym` if exact rational.
        let (shift_num, shift_den) = match log_q {
            None => (0i64, 1u32),
            Some((p, q)) => (p, q),
        };

        let den = lcm_u32(f.step_den, shift_den)?;
        let f_ref = f.refine_step(arena, den)?;
        let shift = shift_num * (den / shift_den) as i64;

        // Strictly positive tail `g` (zero at index 0 = t^0).
        let zero = arena.intern_int(0)?;
        let one = arena.intern_int(1)?;
        let m = if f_ref.exact {
            let tail_len = if f_ref.start_num > 0 {
                f_ref.start_num as usize + f_ref.coeffs.len()
            } else {
                f_ref.coeffs.len()
            };
            if tail_len <= 1 {
                return Ok(Self {
                    start_num: shift,
                    step_den: den,
                    coeffs: vec![exp_rem],
                    exact: true,
                });
            }
            rel_len.max(1)
        } else {
            f_ref.trunc_num().max(1) as usize
        };

        let mut g = vec![zero; m];
        for (i, &c) in f_ref.coeffs.iter().enumerate() {
            let deg = f_ref.start_num + i as i64;
            if deg > 0 && (deg as usize) < m && !num::is_any_zero(arena, c) {
                g[deg as usize] = c;
            }
        }
        if g.iter().all(|&c| num::is_any_zero(arena, c)) && f_ref.exact {
            return Ok(Self {
                start_num: shift,
                step_den: den,
                coeffs: vec![exp_rem],
                exact: true,
            });
        }

        let mut e = vec![zero; m];
        e[0] = one;
        for k in 1..m {
            let mut acc = zero;
            for j in 1..=k {
                let gj = g[j];
                let ekj = e[k - j];
                if num::is_any_zero(arena, gj) || num::is_any_zero(arena, ekj) {
                    continue;
                }
                let jg = fast_mul_i64(arena, gj, j as i64)?;
                let prod = fast_mul(arena, jg, ekj)?;
                acc = fast_add(arena, acc, prod)?;
            }
            if !num::is_any_zero(arena, acc) {
                e[k] = fast_div_i64(arena, acc, k as i64)?;
            }
        }
        if !num::is_exact_one(arena, exp_rem) {
            for slot in &mut e {
                if !num::is_any_zero(arena, *slot) {
                    *slot = fast_mul(arena, *slot, exp_rem)?;
                }
            }
        }
        let mut out = Self {
            start_num: shift,
            step_den: den,
            coeffs: e,
            exact: false,
        };
        out.trim_leading(arena)?;
        Ok(out)
    }

    /// Computes `log(self)` in `O(N^2)`, recording `v * log_sym + log(lead)` at `t^0`.
    pub fn log(
        &self,
        arena: &mut Arena,
        log_sym: ExprId,
        rel_len: usize,
    ) -> Result<Self, CalculusError> {
        let mut f = self.clone();
        f.trim_leading(arena)?;
        if f.is_zero() {
            return Err(CalculusError::PoleError("log(0)".into()));
        }
        let Some(lead) = f.leading_coeff() else {
            return Err(CalculusError::BudgetExceeded {
                kind: "series_order_loss_in_log",
                limit: rel_len,
            });
        };
        let log_lead = arena.log(lead)?;
        let c0 = if f.start_num == 0 {
            log_lead
        } else {
            let v_expr = rat_to_expr(arena, f.start_num, f.step_den)?;
            let vlog = arena.mul(v_expr, log_sym)?;
            fast_add(arena, vlog, log_lead)?
        };

        if f.exact && f.coeffs.len() == 1 {
            return Ok(Self::constant(arena, c0));
        }

        let m = if f.exact { rel_len.max(1) } else { f.coeffs.len() };
        let one = arena.intern_int(1)?;
        let inv_lead = fast_div(arena, one, lead)?;
        let zero = arena.intern_int(0)?;
        let mut u = vec![zero; m];
        for (slot, &fc) in u.iter_mut().zip(f.coeffs.iter()).take(m).skip(1) {
            if !num::is_any_zero(arena, fc) {
                *slot = fast_mul(arena, fc, inv_lead)?;
            }
        }
        let mut q = vec![zero; m];
        q[0] = c0;
        for k in 1..m {
            let mut acc = zero;
            for j in 1..k {
                let uj = u[j];
                let qkj = q[k - j];
                if num::is_any_zero(arena, uj) || num::is_any_zero(arena, qkj) {
                    continue;
                }
                let wt = (k - j) as i64;
                let prod = fast_mul(arena, uj, qkj)?;
                let term = fast_mul_i64(arena, prod, wt)?;
                acc = fast_add(arena, acc, term)?;
            }
            let sub = fast_div_i64(arena, acc, k as i64)?;
            q[k] = fast_sub(arena, u[k], sub)?;
        }
        let mut out = Self {
            start_num: 0,
            step_den: f.step_den,
            coeffs: q,
            exact: false,
        };
        out.trim_leading(arena)?;
        Ok(out)
    }

    /// Computes `(sin(self), cos(self))` simultaneously via coupled `O(N^2)` recurrence.
    pub fn sin_cos(
        &self,
        arena: &mut Arena,
        rel_len: usize,
    ) -> Result<(Self, Self), CalculusError> {
        let mut f = self.clone();
        f.trim_leading(arena)?;
        if f.is_zero() {
            let one = arena.intern_int(1)?;
            return Ok((Self::zero(), Self::constant(arena, one)));
        }
        if f.start_num < 0 {
            return Err(CalculusError::PoleError(
                "essential singularity in sin/cos".into(),
            ));
        }

        let c0 = f.const_term(arena)?;
        let den = f.step_den;
        let zero = arena.intern_int(0)?;
        let one = arena.intern_int(1)?;
        let m = if f.exact {
            let tail = f.start_num.max(0) as usize + f.coeffs.len();
            if tail <= 1 {
                let s0 = arena.sin(c0)?;
                let cc0 = arena.cos(c0)?;
                return Ok((Self::constant(arena, s0), Self::constant(arena, cc0)));
            }
            rel_len.max(1)
        } else {
            f.trunc_num().max(1) as usize
        };

        let mut g = vec![zero; m];
        for (i, &c) in f.coeffs.iter().enumerate() {
            let deg = f.start_num + i as i64;
            if deg > 0 && (deg as usize) < m && !num::is_any_zero(arena, c) {
                g[deg as usize] = c;
            }
        }

        let mut s = vec![zero; m];
        let mut c = vec![zero; m];
        c[0] = one;
        for k in 1..m {
            let mut acc_s = zero;
            let mut acc_c = zero;
            for j in 1..=k {
                let gj = g[j];
                if num::is_any_zero(arena, gj) {
                    continue;
                }
                let jg = fast_mul_i64(arena, gj, j as i64)?;
                let ckj = c[k - j];
                if !num::is_any_zero(arena, ckj) {
                    let prod = fast_mul(arena, jg, ckj)?;
                    acc_s = fast_add(arena, acc_s, prod)?;
                }
                let skj = s[k - j];
                if !num::is_any_zero(arena, skj) {
                    let prod = fast_mul(arena, jg, skj)?;
                    acc_c = fast_add(arena, acc_c, prod)?;
                }
            }
            if !num::is_any_zero(arena, acc_s) {
                s[k] = fast_div_i64(arena, acc_s, k as i64)?;
            }
            if !num::is_any_zero(arena, acc_c) {
                let d = fast_div_i64(arena, acc_c, k as i64)?;
                c[k] = fast_neg(arena, d)?;
            }
        }

        let mut ss = Self {
            start_num: 0,
            step_den: den,
            coeffs: s,
            exact: false,
        };
        let mut cs = Self {
            start_num: 0,
            step_den: den,
            coeffs: c,
            exact: false,
        };
        if !num::is_any_zero(arena, c0) {
            let sc0 = arena.sin(c0)?;
            let cc0 = arena.cos(c0)?;
            let t1 = cs.scale(arena, sc0)?;
            let t2 = ss.scale(arena, cc0)?;
            let sin_out = t1.add(arena, &t2)?;
            let t3 = cs.scale(arena, cc0)?;
            let t4 = ss.scale(arena, sc0)?;
            let cos_out = t3.sub(arena, &t4)?;
            return Ok((sin_out, cos_out));
        }
        ss.trim_leading(arena)?;
        cs.trim_leading(arena)?;
        Ok((ss, cs))
    }

    /// Computes `(sinh(self), cosh(self))` simultaneously via coupled `O(N^2)` recurrence.
    pub fn sinh_cosh(
        &self,
        arena: &mut Arena,
        rel_len: usize,
    ) -> Result<(Self, Self), CalculusError> {
        let mut f = self.clone();
        f.trim_leading(arena)?;
        if f.is_zero() {
            let one = arena.intern_int(1)?;
            return Ok((Self::zero(), Self::constant(arena, one)));
        }
        if f.start_num < 0 {
            return Err(CalculusError::PoleError(
                "essential singularity in sinh/cosh".into(),
            ));
        }
        let c0 = f.const_term(arena)?;
        let den = f.step_den;
        let zero = arena.intern_int(0)?;
        let one = arena.intern_int(1)?;
        let m = if f.exact {
            let tail = f.start_num.max(0) as usize + f.coeffs.len();
            if tail <= 1 {
                let s0 = arena.sinh(c0)?;
                let cc0 = arena.cosh(c0)?;
                return Ok((Self::constant(arena, s0), Self::constant(arena, cc0)));
            }
            rel_len.max(1)
        } else {
            f.trunc_num().max(1) as usize
        };

        let mut g = vec![zero; m];
        for (i, &c) in f.coeffs.iter().enumerate() {
            let deg = f.start_num + i as i64;
            if deg > 0 && (deg as usize) < m && !num::is_any_zero(arena, c) {
                g[deg as usize] = c;
            }
        }
        let mut sh = vec![zero; m];
        let mut ch = vec![zero; m];
        ch[0] = one;
        for k in 1..m {
            let mut acc_s = zero;
            let mut acc_c = zero;
            for j in 1..=k {
                let gj = g[j];
                if num::is_any_zero(arena, gj) {
                    continue;
                }
                let jg = fast_mul_i64(arena, gj, j as i64)?;
                let ckj = ch[k - j];
                if !num::is_any_zero(arena, ckj) {
                    let prod = fast_mul(arena, jg, ckj)?;
                    acc_s = fast_add(arena, acc_s, prod)?;
                }
                let skj = sh[k - j];
                if !num::is_any_zero(arena, skj) {
                    let prod = fast_mul(arena, jg, skj)?;
                    acc_c = fast_add(arena, acc_c, prod)?;
                }
            }
            if !num::is_any_zero(arena, acc_s) {
                sh[k] = fast_div_i64(arena, acc_s, k as i64)?;
            }
            if !num::is_any_zero(arena, acc_c) {
                ch[k] = fast_div_i64(arena, acc_c, k as i64)?;
            }
        }
        let mut shs = Self {
            start_num: 0,
            step_den: den,
            coeffs: sh,
            exact: false,
        };
        let mut chs = Self {
            start_num: 0,
            step_den: den,
            coeffs: ch,
            exact: false,
        };
        if !num::is_any_zero(arena, c0) {
            let sc0 = arena.sinh(c0)?;
            let cc0 = arena.cosh(c0)?;
            let t1 = chs.scale(arena, sc0)?;
            let t2 = shs.scale(arena, cc0)?;
            let sh_out = t1.add(arena, &t2)?;
            let t3 = chs.scale(arena, cc0)?;
            let t4 = shs.scale(arena, sc0)?;
            let ch_out = t3.add(arena, &t4)?;
            return Ok((sh_out, ch_out));
        }
        shs.trim_leading(arena)?;
        chs.trim_leading(arena)?;
        Ok((shs, chs))
    }

    /// Differentiates `self` term-by-term with respect to `t` (`(start_num + k)/d`).
    pub fn deriv(&self, arena: &mut Arena) -> Result<Self, CalculusError> {
        if self.is_zero() {
            return Ok(Self::zero());
        }
        let mut coeffs = Vec::with_capacity(self.coeffs.len());
        let mut start = self.start_num - self.step_den as i64;
        for (i, &c) in self.coeffs.iter().enumerate() {
            let num_e = self.start_num + i as i64;
            let e_rat = rat_to_expr(arena, num_e, self.step_den)?;
            coeffs.push(fast_mul(arena, c, e_rat)?);
        }
        // Drop leading zero when differentiating constant term `t^0`.
        if self.start_num == 0 && !coeffs.is_empty() {
            coeffs.remove(0);
            start += 1;
        }
        let mut out = Self {
            start_num: start,
            step_den: self.step_den,
            coeffs,
            exact: self.exact,
        };
        out.trim_leading(arena)?;
        Ok(out)
    }

    /// Integrates `self` term-by-term with constant of integration `c0` (assuming no `t^{-1}` term).
    pub fn integrate(&self, arena: &mut Arena, c0: ExprId) -> Result<Self, CalculusError> {
        let den = self.step_den;
        let zero = arena.intern_int(0)?;
        let out_start = (self.start_num + den as i64).min(0);
        let out_end = (self.trunc_num() + den as i64).max(1);
        let len = (out_end - out_start) as usize;
        let mut coeffs = vec![zero; len];
        if out_start <= 0 && 0 < out_end {
            coeffs[(-out_start) as usize] = c0;
        }
        for (i, &c) in self.coeffs.iter().enumerate() {
            if num::is_any_zero(arena, c) {
                continue;
            }
            let new_num = self.start_num + i as i64 + den as i64;
            if new_num == 0 {
                return Err(CalculusError::NotImplemented(
                    "logarithmic term encountered in series integration".into(),
                ));
            }
            let inv_e = arena.intern_rat(den as i64, new_num)?;
            coeffs[(new_num - out_start) as usize] = fast_mul(arena, c, inv_e)?;
        }
        let mut out = Self {
            start_num: out_start,
            step_den: den,
            coeffs,
            exact: self.exact,
        };
        out.trim_leading(arena)?;
        Ok(out)
    }

    /// Converts back to canonical `ExprId`, appending `O(...)` iff `!self.exact`.
    pub fn to_expr(
        &self,
        arena: &mut Arena,
        t_expr: ExprId,
        log_sym: ExprId,
        log_expr: ExprId,
        var_point: Option<(ExprId, ExprId)>,
        include_order: bool,
    ) -> Result<ExprId, CalculusError> {
        let mut map = FxHashMap::default();
        map.insert(log_sym, log_expr);

        let mut terms = Vec::with_capacity(self.coeffs.len() + 1);
        let mut max_log_deg = 0usize;
        for (i, &c_raw) in self.coeffs.iter().enumerate() {
            if num::is_any_zero(arena, c_raw) {
                continue;
            }
            let exp_num = self.start_num + i as i64;
            let ld = log_degree(arena, c_raw, log_sym);
            if exp_num > 0 && ld > max_log_deg {
                max_log_deg = ld;
            }
            let c = arena.xreplace(c_raw, &map)?;
            if num::is_any_zero(arena, c) {
                continue;
            }
            if exp_num == 0 {
                terms.push(c);
            } else {
                let e_id = rat_to_expr(arena, exp_num, self.step_den)?;
                let p = arena.pow(t_expr, e_id)?;
                terms.push(arena.mul(c, p)?);
            }
        }

        if include_order && !self.exact {
            let trunc_e = rat_to_expr(arena, self.trunc_num(), self.step_den)?;
            let t_pow = arena.pow(t_expr, trunc_e)?;
            let o_arg = if max_log_deg > 0 {
                let ld_id = arena.intern_int((max_log_deg + 1) as i64)?;
                let l_pow = arena.pow(log_expr, ld_id)?;
                arena.mul(t_pow, l_pow)?
            } else {
                t_pow
            };
            terms.push(arena.order(o_arg, var_point)?);
        }

        if terms.is_empty() {
            Ok(arena.intern_int(0)?)
        } else {
            Ok(arena.add_many(&terms)?)
        }
    }
}

/// Computes maximum polynomial degree of `log_sym` in `id`.
fn log_degree(arena: &Arena, id: ExprId, log_sym: ExprId) -> usize {
    if id == log_sym {
        return 1;
    }
    match *arena.node(id) {
        ExprNode::Pow { base, exp } if base == log_sym => {
            num::as_i64(arena, exp).unwrap_or(0).max(0) as usize
        }
        ExprNode::Add { coeff, terms } => {
            let mut m = log_degree(arena, coeff, log_sym);
            for t in arena.add_terms(terms) {
                m = m.max(log_degree(arena, t.term, log_sym));
            }
            m
        }
        ExprNode::Mul { comm, .. } => {
            let mut sum = 0usize;
            for p in arena.pow_terms(comm) {
                if p.base == log_sym {
                    sum += num::as_i64(arena, p.exp).unwrap_or(0).max(0) as usize;
                }
            }
            sum
        }
        _ => 0,
    }
}

/// Splits `expr` into `(Some((p, q)), rest)` if `expr = (p/q) * log_sym + rest` (exact rational `p/q`).
fn split_linear_log_coeff(
    arena: &mut Arena,
    expr: ExprId,
    log_sym: ExprId,
) -> Result<(Option<(i64, u32)>, ExprId), CalculusError> {
    if !depends_on(arena, expr, log_sym) {
        return Ok((None, expr));
    }
    if expr == log_sym {
        return Ok((Some((1, 1)), arena.intern_int(0)?));
    }
    if let ExprNode::Mul {
        coeff,
        comm,
        noncomm,
    } = *arena.node(expr)
        && noncomm.is_empty()
        && comm.len == 1
    {
        let p = arena.pow_terms(comm)[0];
        if p.base == log_sym && num::is_exact_one(arena, p.exp) {
            if let Some(k) = num::as_i64(arena, coeff) {
                return Ok((Some((k, 1)), arena.intern_int(0)?));
            }
            if let Some((n, d)) = num::as_small_rat(arena, coeff)
                && let Ok(d32) = u32::try_from(d)
            {
                return Ok((Some((n, d32)), arena.intern_int(0)?));
            }
        }
    }
    if let ExprNode::Add { coeff, terms } = *arena.node(expr) {
        let ts = arena.add_terms(terms).to_vec();
        let mut q_found: Option<(i64, u32)> = None;
        let mut rest = Vec::new();
        if !num::is_any_zero(arena, coeff) {
            rest.push(coeff);
        }
        for t in ts {
            if t.term == log_sym && q_found.is_none() {
                if let Some(k) = num::as_i64(arena, t.coeff) {
                    q_found = Some((k, 1));
                    continue;
                }
                if let Some((n, d)) = num::as_small_rat(arena, t.coeff)
                    && let Ok(d32) = u32::try_from(d)
                {
                    q_found = Some((n, d32));
                    continue;
                }
            }
            rest.push(arena.mul(t.coeff, t.term)?);
        }
        let rem = if rest.is_empty() {
            arena.intern_int(0)?
        } else {
            arena.add_many(&rest)?
        };
        return Ok((q_found, rem));
    }
    Ok((None, expr))
}

/// Evaluates `expr` as a `FormalSeries` in positive variable `t_var -> 0+` with precision
/// at least `O(t_var^target_order)`. Uses adaptive internal order bumping on cancellation!
pub fn eval_series(
    arena: &mut Arena,
    expr: ExprId,
    t_var: ExprId,
    log_sym: ExprId,
    target_order: usize,
    budget: SeriesBudget,
) -> Result<FormalSeries, CalculusError> {
    let mut work_order = target_order.max(1);
    loop {
        if work_order > budget.max_order {
            return Err(CalculusError::BudgetExceeded {
                kind: "series_max_order",
                limit: budget.max_order,
            });
        }
        match eval_series_at(arena, expr, t_var, log_sym, work_order) {
            Ok(mut s) => {
                if s.exact || s.trunc_f64() + 1e-12 >= target_order as f64 {
                    let cap = (target_order as i64) * (s.step_den as i64);
                    s.truncate_at(cap);
                    return Ok(s);
                }
                work_order = (work_order * 2).min(budget.max_order + 1);
            }
            Err(CalculusError::BudgetExceeded { .. }) => {
                if work_order >= budget.max_order {
                    return Err(CalculusError::BudgetExceeded {
                        kind: "series_max_order",
                        limit: budget.max_order,
                    });
                }
                work_order = (work_order * 2).min(budget.max_order);
            }
            Err(e) => return Err(e),
        }
    }
}

fn eval_series_at(
    arena: &mut Arena,
    expr: ExprId,
    t_var: ExprId,
    log_sym: ExprId,
    order: usize,
) -> Result<FormalSeries, CalculusError> {
    if expr == t_var {
        return FormalSeries::var(arena);
    }
    if !depends_on(arena, expr, t_var) {
        return Ok(FormalSeries::constant(arena, expr));
    }

    match *arena.node(expr) {
        ExprNode::Add { coeff, terms } => {
            let mut acc = FormalSeries::constant(arena, coeff);
            let ts = arena.add_terms(terms).to_vec();
            for t in ts {
                let s = eval_series_at(arena, t.term, t_var, log_sym, order)?;
                let scaled = s.scale(arena, t.coeff)?;
                acc = acc.add(arena, &scaled)?;
            }
            Ok(acc)
        }
        ExprNode::Mul {
            coeff,
            comm,
            noncomm,
        } => {
            if !noncomm.is_empty() {
                return Err(CalculusError::NotImplemented(
                    "non-commutative series not implemented".into(),
                ));
            }
            let pts = arena.pow_terms(comm).to_vec();
            // Estimate minimum valuation to avoid losing precision to negative powers.
            let mut acc = FormalSeries::constant(arena, coeff);
            let mut factors = Vec::with_capacity(pts.len());
            for p in pts {
                let f = if num::is_exact_one(arena, p.exp) {
                    p.base
                } else {
                    arena.pow(p.base, p.exp)?
                };
                factors.push(eval_series_at(arena, f, t_var, log_sym, order)?);
            }
            let mut neg_val_sum = 0.0f64;
            for f in &factors {
                if f.has_leading() && f.val_f64() < 0.0 {
                    neg_val_sum += -f.val_f64();
                }
            }
            if neg_val_sum > 0.0 {
                let bumped = order + neg_val_sum.ceil() as usize + 2;
                let pts2 = arena.pow_terms(comm).to_vec();
                factors.clear();
                for p in pts2 {
                    let f = if num::is_exact_one(arena, p.exp) {
                        p.base
                    } else {
                        arena.pow(p.base, p.exp)?
                    };
                    factors.push(eval_series_at(arena, f, t_var, log_sym, bumped)?);
                }
            }
            for f in &factors {
                acc = acc.mul(arena, f)?;
            }
            Ok(acc)
        }
        ExprNode::Pow { base, exp } => {
            let exp_dep = depends_on(arena, exp, t_var);
            let base_dep = depends_on(arena, base, t_var);
            if !exp_dep {
                let bs = eval_series_at(arena, base, t_var, log_sym, order)?;
                let mut f = bs;
                f.trim_leading(arena)?;
                if !f.has_leading() && !f.is_zero() {
                    return Err(CalculusError::BudgetExceeded {
                        kind: "series_order_loss",
                        limit: order,
                    });
                }
                let needed_rel = order.saturating_add(4);
                let mut out = f.pow_const(arena, exp, log_sym, needed_rel)?;
                if !out.exact && out.trunc_f64() < order as f64 && !out.is_zero() {
                    let extra = (order as f64 - out.trunc_f64()).ceil().max(1.0) as usize + 2;
                    let bs2 = eval_series_at(arena, base, t_var, log_sym, order + extra)?;
                    out = bs2.pow_const(arena, exp, log_sym, order + extra)?;
                }
                return Ok(out);
            }
            if !base_dep {
                // `c**g(t) = exp(g(t) * log(c))`
                let es = eval_series_at(arena, exp, t_var, log_sym, order)?;
                let lc = arena.log(base)?;
                let scaled = es.scale(arena, lc)?;
                return scaled.exp(arena, log_sym, order + 2);
            }
            // General `f(t)**g(t) = exp(g(t) * log(f(t)))`
            let bs = eval_series_at(arena, base, t_var, log_sym, order + 2)?;
            let ls = bs.log(arena, log_sym, order + 2)?;
            let es = eval_series_at(arena, exp, t_var, log_sym, order + 2)?;
            let prod = es.mul(arena, &ls)?;
            prod.exp(arena, log_sym, order + 2)
        }
        ExprNode::UnaryFn { op, arg } => {
            if arg == t_var && op == UnaryOp::Log {
                return Ok(FormalSeries::constant(arena, log_sym));
            }
            let s = eval_series_at(arena, arg, t_var, log_sym, order)?;
            match op {
                UnaryOp::Exp => s.exp(arena, log_sym, order + 2),
                UnaryOp::Log => s.log(arena, log_sym, order + 2),
                UnaryOp::Sin => Ok(s.sin_cos(arena, order + 2)?.0),
                UnaryOp::Cos => Ok(s.sin_cos(arena, order + 2)?.1),
                UnaryOp::Tan => {
                    let (sn, cs) = s.sin_cos(arena, order + 2)?;
                    let inv_c = cs.inv(arena, order + 2)?;
                    sn.mul(arena, &inv_c)
                }
                UnaryOp::Sinh => Ok(s.sinh_cosh(arena, order + 2)?.0),
                UnaryOp::Cosh => Ok(s.sinh_cosh(arena, order + 2)?.1),
                UnaryOp::Tanh => {
                    let (sh, ch) = s.sinh_cosh(arena, order + 2)?;
                    let inv_ch = ch.inv(arena, order + 2)?;
                    sh.mul(arena, &inv_ch)
                }
                UnaryOp::Atan => eval_atan_series(arena, &s, order),
                UnaryOp::Asin => eval_asin_series(arena, &s, log_sym, order),
                UnaryOp::Acos => {
                    let a = eval_asin_series(arena, &s, log_sym, order)?;
                    let half = arena.intern_rat(1, 2)?;
                    let pi = arena.intern_const(MathConst::Pi)?;
                    let pi2 = arena.mul(half, pi)?;
                    FormalSeries::constant(arena, pi2).sub(arena, &a)
                }
                UnaryOp::Abs => {
                    let mut f = s;
                    f.trim_leading(arena)?;
                    if f.is_zero() {
                        return Ok(f);
                    }
                    let Some(lead) = f.leading_coeff() else {
                        return Err(CalculusError::BudgetExceeded {
                            kind: "series_order_loss_in_abs",
                            limit: order,
                        });
                    };
                    match determine_sign(arena, lead)? {
                        Some(1) | Some(0) => Ok(f),
                        Some(-1) => f.neg(arena),
                        None => Err(CalculusError::IndeterminateSign(format!(
                            "cannot determine sign of '{}' in Abs series",
                            arena.display_expr(lead)
                        ))),
                        _ => unreachable!(),
                    }
                }
                UnaryOp::Sign => {
                    let mut f = s;
                    f.trim_leading(arena)?;
                    if f.is_zero() {
                        return Ok(f);
                    }
                    let Some(lead) = f.leading_coeff() else {
                        return Err(CalculusError::BudgetExceeded {
                            kind: "series_order_loss_in_sign",
                            limit: order,
                        });
                    };
                    match determine_sign(arena, lead)? {
                        Some(sv) => {
                            let si = arena.intern_int(sv as i64)?;
                            Ok(FormalSeries::constant(arena, si))
                        }
                        None => Err(CalculusError::IndeterminateSign(format!(
                            "cannot determine sign of '{}' in sign series",
                            arena.display_expr(lead)
                        ))),
                    }
                }
            }
        }
        _ => Err(CalculusError::NotImplemented(format!(
            "series expansion not implemented for '{}'",
            arena.display_expr(expr)
        ))),
    }
}

fn eval_atan_series(
    arena: &mut Arena,
    s: &FormalSeries,
    order: usize,
) -> Result<FormalSeries, CalculusError> {
    let mut f = s.clone();
    f.trim_leading(arena)?;
    if f.is_zero() {
        return Ok(FormalSeries::zero());
    }
    if f.start_num < 0 {
        let Some(lead) = f.leading_coeff() else {
            return Err(CalculusError::BudgetExceeded {
                kind: "series_order_loss_in_atan",
                limit: order,
            });
        };
        let sg = determine_sign(arena, lead)?.ok_or_else(|| {
            CalculusError::IndeterminateSign("cannot determine sign in atan pole series".into())
        })?;
        let half = arena.intern_rat(sg as i64, 2)?;
        let pi = arena.intern_const(MathConst::Pi)?;
        let shift = arena.mul(half, pi)?;
        let inv_f = f.inv(arena, order + 2)?;
        let tail = eval_atan_series(arena, &inv_f, order)?;
        return FormalSeries::constant(arena, shift).sub(arena, &tail);
    }
    let c0 = f.const_term(arena)?;
    let atan_c0 = arena.atan(c0)?;
    let df = f.deriv(arena)?;
    if df.is_zero() {
        return Ok(FormalSeries::constant(arena, atan_c0));
    }
    let one_id = arena.intern_int(1)?;
    let one = FormalSeries::constant(arena, one_id);
    let f2 = f.mul(arena, &f)?;
    let den = one.add(arena, &f2)?;
    let inv_den = den.inv(arena, order + 2)?;
    let integrand = df.mul(arena, &inv_den)?;
    integrand.integrate(arena, atan_c0)
}

fn eval_asin_series(
    arena: &mut Arena,
    s: &FormalSeries,
    log_sym: ExprId,
    order: usize,
) -> Result<FormalSeries, CalculusError> {
    let mut f = s.clone();
    f.trim_leading(arena)?;
    if f.is_zero() {
        return Ok(FormalSeries::zero());
    }
    if f.start_num < 0 {
        return Err(CalculusError::PoleError(
            "singularity in asin(series with negative valuation)".into(),
        ));
    }
    let c0 = f.const_term(arena)?;
    let asin_c0 = arena.asin(c0)?;
    let df = f.deriv(arena)?;
    if df.is_zero() {
        return Ok(FormalSeries::constant(arena, asin_c0));
    }
    let one_id = arena.intern_int(1)?;
    let one = FormalSeries::constant(arena, one_id);
    let f2 = f.mul(arena, &f)?;
    let inside = one.sub(arena, &f2)?;
    if inside.is_zero() {
        return Ok(FormalSeries::constant(arena, asin_c0));
    }
    let neg_half = arena.intern_rat(-1, 2)?;
    let factor = inside.pow_const(arena, neg_half, log_sym, order + 2)?;
    let integrand = df.mul(arena, &factor)?;
    integrand.integrate(arena, asin_c0)
}

/// Adaptively finds the exact leading term `(coeff, exponent)` of `expr` as `t_var -> 0+`.
/// Doubles truncation order `6 -> 12 -> 24 -> 48 -> ... -> budget.max_order` on cancellation.
pub fn leadterm_series(
    arena: &mut Arena,
    expr: ExprId,
    t_var: ExprId,
    log_sym: ExprId,
    budget: SeriesBudget,
) -> Result<(ExprId, RBig), CalculusError> {
    if num::is_any_zero(arena, expr) {
        return Ok((arena.intern_int(0)?, RBig::ZERO));
    }
    if !depends_on(arena, expr, t_var) {
        return Ok((expr, RBig::ZERO));
    }

    let mut order = 6usize.min(budget.max_order.max(1));
    loop {
        match eval_series_at(arena, expr, t_var, log_sym, order) {
            Ok(mut s) => {
                s.trim_leading(arena)?;
                if s.is_zero() {
                    return Ok((arena.intern_int(0)?, RBig::ZERO));
                }
                if let Some(lead) = s.leading_coeff() {
                    let simp = expr_simplify_coeff(arena, lead)?;
                    if !expr_is_zero_exact(arena, simp)? {
                        return Ok((simp, s.leading_exp()));
                    }
                }
            }
            Err(CalculusError::BudgetExceeded { .. }) => {}
            Err(e) => return Err(e),
        }
        if order >= budget.max_order {
            if expr_is_zero_exact(arena, expr)? {
                return Ok((arena.intern_int(0)?, RBig::ZERO));
            }
            return Err(CalculusError::BudgetExceeded {
                kind: "leadterm_max_order",
                limit: budget.max_order,
            });
        }
        order = (order * 2).min(budget.max_order);
    }
}

/// Computes the SymPy-compatible formal series expansion of `expr` around `x0` up to `O((x-x0)^n)`.
pub fn series(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    x0: ExprId,
    n: usize,
    dir: &str,
    budget: SeriesBudget,
) -> Result<ExprId, CalculusError> {
    if !matches!(arena.node(var), ExprNode::Symbol(_)) {
        return Err(CalculusError::InvalidArgument(
            "series variable must be a Symbol".into(),
        ));
    }
    if dir != "+" && dir != "-" {
        return Err(CalculusError::InvalidArgument(format!(
            "series direction must be '+' or '-', got '{dir}'"
        )));
    }

    let pos_bits = AssumptionBits::default_symbol()
        .with_real(TriBool::True)
        .with_positive(TriBool::True)
        .with_finite(TriBool::True)
        .with_closure();
    let t_sym = arena.intern_symbol("__rsym_series_t__", pos_bits)?;
    let log_sym = arena.intern_symbol(
        "__rsym_series_logt__",
        AssumptionBits::default_symbol()
            .with_real(TriBool::True)
            .with_finite(TriBool::True)
            .with_closure(),
    )?;

    let (sub_expr, t_back, log_back, var_point) = match *arena.node(x0) {
        ExprNode::Const(MathConst::Inf) => {
            let neg_one = arena.intern_int(-1)?;
            let inv_t = arena.pow(t_sym, neg_one)?;
            let inv_x = arena.pow(var, neg_one)?;
            let lx = arena.log(inv_x)?;
            (inv_t, inv_x, lx, Some((var, x0)))
        }
        ExprNode::Const(MathConst::NegInf) => {
            let neg_one = arena.intern_int(-1)?;
            let inv_t = arena.pow(t_sym, neg_one)?;
            let neg_inv_t = arena.neg(inv_t)?;
            let inv_x = arena.pow(var, neg_one)?;
            let neg_inv_x = arena.neg(inv_x)?;
            let lx = arena.log(neg_inv_x)?;
            (neg_inv_t, neg_inv_x, lx, Some((var, x0)))
        }
        _ => {
            if num::is_any_zero(arena, x0) {
                if dir == "+" {
                    let lx = arena.log(var)?;
                    (t_sym, var, lx, None)
                } else {
                    let neg_t = arena.neg(t_sym)?;
                    let neg_x = arena.neg(var)?;
                    let lx = arena.log(neg_x)?;
                    (neg_t, neg_x, lx, None)
                }
            } else if dir == "+" {
                let shifted = arena.add(x0, t_sym)?;
                let back = arena.sub(var, x0)?;
                let lx = arena.log(back)?;
                (shifted, back, lx, Some((var, x0)))
            } else {
                let shifted = arena.sub(x0, t_sym)?;
                let back = arena.sub(x0, var)?;
                let lx = arena.log(back)?;
                (shifted, back, lx, Some((var, x0)))
            }
        }
    };

    let mut map = FxHashMap::default();
    map.insert(var, sub_expr);
    let shifted_expr = arena.xreplace(expr, &map)?;

    let mut s = eval_series(arena, shifted_expr, t_sym, log_sym, n, budget)?;
    s.trim_leading(arena)?;

    // For finite non-zero center with `dir == "-"`, SymPy formats Order as `O((x - x0)**n, (x, x0))`.
    let res = s.to_expr(arena, t_back, log_sym, log_back, var_point, true)?;
    let _ = Ordering::Equal;
    Ok(res)
}

/// Returns `(lead_coeff, lead_exp)` of `expr` as `var -> 0+`.
pub fn leadterm(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
) -> Result<(ExprId, ExprId), CalculusError> {
    let pos_bits = AssumptionBits::default_symbol()
        .with_real(TriBool::True)
        .with_positive(TriBool::True)
        .with_finite(TriBool::True)
        .with_closure();
    let t_sym = arena.intern_symbol("__rsym_lt_t__", pos_bits)?;
    let log_sym = arena.intern_symbol(
        "__rsym_lt_logt__",
        AssumptionBits::default_symbol()
            .with_real(TriBool::True)
            .with_finite(TriBool::True)
            .with_closure(),
    )?;
    let mut map = FxHashMap::default();
    map.insert(var, t_sym);
    let shifted = arena.xreplace(expr, &map)?;
    let (c, e) = leadterm_series(arena, shifted, t_sym, log_sym, SeriesBudget::default())?;
    let mut back = FxHashMap::default();
    back.insert(log_sym, arena.log(var)?);
    let c_out = arena.xreplace(c, &back)?;
    let (en, ed) = e.into_parts();
    let en_id = arena.intern_big_int(en)?;
    let ed_id = arena.intern_big_int(IBig::from(ed))?;
    let e_out = arena.div(en_id, ed_id)?;
    Ok((c_out, e_out))
}
