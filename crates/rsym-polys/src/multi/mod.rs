//! Multivariate polynomial engine (Phase 2B):
//! - Variable-projection helpers on `PolyZZ`/`PolyQQ`
//! - Heuristic GCD (`gcd_heu`) + Brown modular multivariate GCD
//! - Multivariate `sqf_list`
//! - Wang multivariate factorization with quadratic Hensel lifting
//! - Rational ops: `lcm`, `cancel`, `together`, `apart`, transcendental generators

pub mod factor;
pub mod gcd;
pub mod rational;

pub use rational::{
    expr_apart, expr_cancel, expr_factor, expr_factor_list, expr_gcd, expr_lcm, expr_sqf_list,
    expr_together,
};

use dashu_int::ops::UnsignedAbs;
use dashu_int::{IBig, UBig};

use crate::dup::zz::{DupZZ, gcd_ubig, ibig_mod_u64, pos_mod, sym_mod};
use crate::monomial::{MonomialOrder, MonomialStorage};
use crate::poly_zz::{CoeffStorageZZ, PolyZZ};

/// Converts `PolyZZ` to an unpacked `Vec<(Vec<u32>, IBig)>` term list.
pub fn poly_zz_to_terms(p: &PolyZZ) -> Vec<(Vec<u32>, IBig)> {
    let mut out = Vec::with_capacity(p.len());
    let mut exps = vec![0u32; p.nvars];
    for i in 0..p.len() {
        p.monoms.unpack_into(i, p.nvars, p.order, &mut exps);
        let c = p.coeffs.get_ibig(i);
        if c != IBig::ZERO {
            out.push((exps.clone(), c));
        }
    }
    out
}

impl PolyZZ {
    /// Returns `(signed_content, primitive_part)` with strictly positive LC in monomial order.
    pub fn content_pos_lc(&self) -> (IBig, PolyZZ) {
        if self.is_zero() {
            return (IBig::ZERO, PolyZZ::zero(self.nvars, self.order));
        }
        let mut c = IBig::from(self.content());
        let lc = self.coeffs.get_ibig(0);
        if lc < IBig::ZERO {
            c = -c;
        }
        if c == IBig::ONE {
            return (c, self.clone());
        }
        let prim = match &self.coeffs {
            CoeffStorageZZ::Small(v) => {
                if let Ok(cs) = i64::try_from(&c) {
                    PolyZZ {
                        nvars: self.nvars,
                        order: self.order,
                        monoms: self.monoms.clone(),
                        coeffs: CoeffStorageZZ::Small(v.iter().map(|&x| x / cs).collect()),
                    }
                } else {
                    PolyZZ {
                        nvars: self.nvars,
                        order: self.order,
                        monoms: self.monoms.clone(),
                        coeffs: CoeffStorageZZ::Big(v.iter().map(|&x| IBig::from(x) / &c).collect()),
                    }
                }
            }
            CoeffStorageZZ::Big(v) => {
                let q: Vec<IBig> = v.iter().map(|x| x / &c).collect();
                let coeffs = if q.iter().all(|x| i64::try_from(x).is_ok()) {
                    CoeffStorageZZ::Small(q.iter().map(|x| i64::try_from(x).unwrap()).collect())
                } else {
                    CoeffStorageZZ::Big(q)
                };
                PolyZZ {
                    nvars: self.nvars,
                    order: self.order,
                    monoms: self.monoms.clone(),
                    coeffs,
                }
            }
        };
        (c, prim)
    }

    pub fn make_pos_lc(&self) -> PolyZZ {
        if self.is_zero() || self.coeffs.get_ibig(0) > IBig::ZERO {
            self.clone()
        } else {
            self.neg()
        }
    }

    pub fn lc_ibig(&self) -> IBig {
        if self.is_zero() {
            IBig::ZERO
        } else {
            self.coeffs.get_ibig(0)
        }
    }

    pub fn max_norm(&self) -> UBig {
        let mut best = UBig::ZERO;
        match &self.coeffs {
            CoeffStorageZZ::Small(v) => {
                for &c in v {
                    let a = (c as i128).unsigned_abs();
                    let u = UBig::from(a);
                    if u > best {
                        best = u;
                    }
                }
            }
            CoeffStorageZZ::Big(v) => {
                for c in v {
                    let a = c.clone().unsigned_abs();
                    if a > best {
                        best = a;
                    }
                }
            }
        }
        best
    }

    pub fn degree_in(&self, var: usize) -> u32 {
        let mut best = 0u32;
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            if exps[var] > best {
                best = exps[var];
            }
        }
        best
    }

    pub fn min_degree_in(&self, var: usize) -> u32 {
        if self.is_zero() {
            return 0;
        }
        let mut best = u32::MAX;
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            if exps[var] < best {
                best = exps[var];
            }
        }
        best
    }

    pub fn active_vars(&self) -> Vec<usize> {
        let mut degs = vec![0u32; self.nvars];
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            for (v, &e) in exps.iter().enumerate() {
                if e > degs[v] {
                    degs[v] = e;
                }
            }
        }
        degs.into_iter()
            .enumerate()
            .filter_map(|(v, d)| (d > 0).then_some(v))
            .collect()
    }

    pub fn total_degree_except(&self, main_var: usize) -> u32 {
        let mut best = 0u32;
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            let mut sum = 0u32;
            for (v, &e) in exps.iter().enumerate() {
                if v != main_var {
                    sum = sum.saturating_add(e);
                }
            }
            if sum > best {
                best = sum;
            }
        }
        best
    }

    pub fn total_degree(&self) -> u32 {
        let mut best = 0u32;
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            let sum: u32 = exps.iter().sum();
            if sum > best {
                best = sum;
            }
        }
        best
    }

    /// Converts a univariate `PolyZZ` (only `var` active) to a dense `DupZZ`.
    pub fn to_dup_zz(&self, var: usize) -> DupZZ {
        if self.is_zero() {
            return DupZZ::zero();
        }
        let d = self.degree_in(var) as usize;
        let mut cs = vec![IBig::ZERO; d + 1];
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            cs[exps[var] as usize] += self.coeffs.get_ibig(i);
        }
        DupZZ::from_ibig_vec(cs)
    }

    /// Embeds a dense `DupZZ` into `nvars` variables at position `var`.
    pub fn from_dup_zz(p: &DupZZ, nvars: usize, var: usize, order: MonomialOrder) -> PolyZZ {
        let mut terms = Vec::new();
        for (deg, c) in p.coeffs.iter().enumerate() {
            if c != &IBig::ZERO {
                let mut exps = vec![0u32; nvars];
                exps[var] = deg as u32;
                terms.push((exps, c.clone()));
            }
        }
        PolyZZ::from_terms(nvars, order, terms)
    }

    /// Represents `self` as a univariate polynomial in `var` whose coefficients are `PolyZZ`
    /// in the remaining variables (keeping `nvars` intact with `deg_var == 0`).
    pub fn to_univariate(&self, var: usize) -> Vec<PolyZZ> {
        if self.is_zero() {
            return Vec::new();
        }
        let d = self.degree_in(var) as usize;
        let mut buckets: Vec<Vec<(Vec<u32>, IBig)>> = vec![Vec::new(); d + 1];
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            let k = exps[var] as usize;
            exps[var] = 0;
            buckets[k].push((exps.clone(), self.coeffs.get_ibig(i)));
        }
        buckets
            .into_iter()
            .map(|b| PolyZZ::from_terms(self.nvars, self.order, b))
            .collect()
    }

    /// Reassembles a polynomial from univariate coefficients (each constant in `var`).
    pub fn from_univariate(coeffs: &[PolyZZ], var: usize, nvars: usize, order: MonomialOrder) -> PolyZZ {
        let mut terms = Vec::new();
        let mut exps = vec![0u32; nvars];
        for (k, cp) in coeffs.iter().enumerate() {
            for i in 0..cp.len() {
                cp.monoms.unpack_into(i, nvars, cp.order, &mut exps);
                exps[var] = k as u32;
                terms.push((exps.clone(), cp.coeffs.get_ibig(i)));
            }
        }
        PolyZZ::from_terms(nvars, order, terms)
    }

    /// Leading coefficient of `self` viewed as a univariate polynomial in `var`.
    pub fn lc_in(&self, var: usize) -> PolyZZ {
        if self.is_zero() {
            return PolyZZ::zero(self.nvars, self.order);
        }
        let d = self.degree_in(var);
        let mut terms = Vec::new();
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            if exps[var] == d {
                exps[var] = 0;
                terms.push((exps.clone(), self.coeffs.get_ibig(i)));
            }
        }
        PolyZZ::from_terms(self.nvars, self.order, terms)
    }

    pub fn deriv_in(&self, var: usize) -> PolyZZ {
        let mut terms = Vec::new();
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            let e = exps[var];
            if e > 0 {
                exps[var] = e - 1;
                terms.push((exps.clone(), self.coeffs.get_ibig(i) * IBig::from(e)));
            }
        }
        PolyZZ::from_terms(self.nvars, self.order, terms)
    }

    /// Evaluates variable `var` at integer `val`, keeping `nvars` intact.
    pub fn eval_var_ibig(&self, var: usize, val: &IBig) -> PolyZZ {
        if self.is_zero() {
            return self.clone();
        }
        let d = self.degree_in(var) as usize;
        let mut powers = Vec::with_capacity(d + 1);
        powers.push(IBig::ONE);
        for _ in 0..d {
            let next = powers.last().unwrap() * val;
            powers.push(next);
        }
        let mut terms = Vec::with_capacity(self.len());
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            let e = exps[var] as usize;
            exps[var] = 0;
            let c = self.coeffs.get_ibig(i) * &powers[e];
            if c != IBig::ZERO {
                terms.push((exps.clone(), c));
            }
        }
        PolyZZ::from_terms(self.nvars, self.order, terms)
    }

    /// Shifts variable `var`: replaces `x_var -> x_var + a` (use `-a` to unshift).
    pub fn shift_var(&self, var: usize, a: &IBig) -> PolyZZ {
        if self.is_zero() || a == &IBig::ZERO {
            return self.clone();
        }
        let deg = self.degree_in(var) as usize;
        if deg == 0 {
            return self.clone();
        }
        // Horner expansion in `x_var`: sum_{k=0}^deg c_k (x_var + a)^k
        let coeffs = self.to_univariate(var);
        let shift_lin = PolyZZ::from_terms(
            self.nvars,
            self.order,
            vec![
                (unit_exp(self.nvars, var, 1), IBig::ONE),
                (vec![0u32; self.nvars], a.clone()),
            ],
        );
        let mut acc = PolyZZ::zero(self.nvars, self.order);
        for c in coeffs.into_iter().rev() {
            acc = acc.mul(&shift_lin).add(&c);
        }
        acc
    }

    /// Zero-sort streaming pass applying optional non-main degree truncation and optional
    /// modular reduction (`[0, m)` or `(-m/2, m/2]`). Preserves packing and term order directly.
    fn filter_trunc_pos_mod(
        &self,
        main_var: usize,
        max_deg: Option<u32>,
        modulus: Option<&UBig>,
        symmetric: bool,
    ) -> PolyZZ {
        if self.is_zero() {
            return PolyZZ::zero(self.nvars, self.order);
        }
        let kind = self.monoms.kind();
        let mut monoms = MonomialStorage::empty(kind, self.nvars);
        let mut exps = if max_deg.is_some() {
            vec![0u32; self.nvars]
        } else {
            Vec::new()
        };

        let keep_term = |i: usize, exps: &mut [u32]| -> bool {
            let Some(md) = max_deg else {
                return true;
            };
            self.monoms.unpack_into(i, self.nvars, self.order, exps);
            let mut sum = 0u32;
            for (v, &e) in exps.iter().enumerate() {
                if v != main_var {
                    sum = sum.saturating_add(e);
                    if sum > md {
                        return false;
                    }
                }
            }
            true
        };

        // Fast i64 path when modulus fits in i64 (zero IBig allocation!).
        if let Some(m) = modulus
            && let Ok(m_i64) = i64::try_from(m)
            && m_i64 > 0
        {
            let m_u64 = m_i64 as u64;
            let half = m_i64 >> 1;
            let mut out_c: Vec<i64> = Vec::with_capacity(self.len());
            match &self.coeffs {
                CoeffStorageZZ::Small(v) => {
                    for (i, &raw) in v.iter().enumerate() {
                        if !keep_term(i, &mut exps) {
                            continue;
                        }
                        let mut r = raw.rem_euclid(m_i64);
                        if symmetric && r > half {
                            r -= m_i64;
                        }
                        if r != 0 {
                            monoms.push_from(&self.monoms, i);
                            out_c.push(r);
                        }
                    }
                }
                CoeffStorageZZ::Big(v) => {
                    for (i, raw) in v.iter().enumerate() {
                        if !keep_term(i, &mut exps) {
                            continue;
                        }
                        let mut r = ibig_mod_u64(raw, m_u64) as i64;
                        if symmetric && r > half {
                            r -= m_i64;
                        }
                        if r != 0 {
                            monoms.push_from(&self.monoms, i);
                            out_c.push(r);
                        }
                    }
                }
            }
            if out_c.is_empty() {
                return PolyZZ::zero(self.nvars, self.order);
            }
            return PolyZZ {
                nvars: self.nvars,
                order: self.order,
                monoms,
                coeffs: CoeffStorageZZ::Small(out_c),
            };
        }

        // No modulus: pure truncation pass preserving CoeffStorageZZ kind.
        let Some(m) = modulus else {
            let coeffs = match &self.coeffs {
                CoeffStorageZZ::Small(v) => {
                    let mut out_c = Vec::with_capacity(v.len());
                    for (i, &raw) in v.iter().enumerate() {
                        if raw != 0 && keep_term(i, &mut exps) {
                            monoms.push_from(&self.monoms, i);
                            out_c.push(raw);
                        }
                    }
                    if out_c.is_empty() {
                        return PolyZZ::zero(self.nvars, self.order);
                    }
                    CoeffStorageZZ::Small(out_c)
                }
                CoeffStorageZZ::Big(v) => {
                    let mut out_c = Vec::with_capacity(v.len());
                    for (i, raw) in v.iter().enumerate() {
                        if raw != &IBig::ZERO && keep_term(i, &mut exps) {
                            monoms.push_from(&self.monoms, i);
                            out_c.push(raw.clone());
                        }
                    }
                    if out_c.is_empty() {
                        return PolyZZ::zero(self.nvars, self.order);
                    }
                    CoeffStorageZZ::Big(out_c)
                }
            };
            return PolyZZ {
                nvars: self.nvars,
                order: self.order,
                monoms,
                coeffs,
            };
        };

        // General UBig modulus path (single linear pass, zero sorting).
        let mut out_big: Vec<IBig> = Vec::with_capacity(self.len());
        let mut all_small = true;
        for i in 0..self.len() {
            if !keep_term(i, &mut exps) {
                continue;
            }
            let raw = self.coeffs.get_ibig(i);
            let r = if symmetric {
                sym_mod(&raw, m)
            } else {
                pos_mod(&raw, m)
            };
            if r != IBig::ZERO {
                all_small &= i64::try_from(&r).is_ok();
                monoms.push_from(&self.monoms, i);
                out_big.push(r);
            }
        }
        if out_big.is_empty() {
            return PolyZZ::zero(self.nvars, self.order);
        }
        let coeffs = if all_small {
            CoeffStorageZZ::Small(
                out_big
                    .into_iter()
                    .map(|c| i64::try_from(c).unwrap())
                    .collect(),
            )
        } else {
            CoeffStorageZZ::Big(out_big)
        };
        PolyZZ {
            nvars: self.nvars,
            order: self.order,
            monoms,
            coeffs,
        }
    }

    /// Drops terms whose total degree in all variables except `main_var` exceeds `max_deg`.
    pub fn truncate_non_main(&self, main_var: usize, max_deg: u32) -> PolyZZ {
        self.filter_trunc_pos_mod(main_var, Some(max_deg), None, false)
    }

    /// Reduces all coefficients into `[0, m)`.
    pub fn pos_mod(&self, m: &UBig) -> PolyZZ {
        self.filter_trunc_pos_mod(0, None, Some(m), false)
    }

    /// Reduces all coefficients into `(-m/2, m/2]`.
    pub fn sym_mod(&self, m: &UBig) -> PolyZZ {
        self.filter_trunc_pos_mod(0, None, Some(m), true)
    }

    /// Multiplies `self * other` modulo `(m, <y_other>^{max_deg + 1})`.
    pub fn mul_mod_trunc(&self, other: &PolyZZ, main_var: usize, m: &UBig, max_deg: u32) -> PolyZZ {
        let ta = self.truncate_non_main(main_var, max_deg);
        let tb = other.truncate_non_main(main_var, max_deg);
        if ta.is_zero() || tb.is_zero() {
            return PolyZZ::zero(self.nvars, self.order);
        }
        ta.mul(&tb)
            .filter_trunc_pos_mod(main_var, Some(max_deg), Some(m), false)
    }

    /// Drops `var` from exponent vectors (requires `deg(var) == 0`).
    pub fn drop_var(&self, var: usize) -> PolyZZ {
        let mut terms = Vec::new();
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            let mut next = Vec::with_capacity(self.nvars - 1);
            for (v, &e) in exps.iter().enumerate() {
                if v != var {
                    next.push(e);
                }
            }
            terms.push((next, self.coeffs.get_ibig(i)));
        }
        PolyZZ::from_terms(self.nvars - 1, self.order, terms)
    }

    /// Remaps variables using `keep_indices` (projecting down to `keep_indices.len()` vars).
    pub fn project_vars(&self, keep_indices: &[usize]) -> PolyZZ {
        let mut terms = Vec::new();
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            let next: Vec<u32> = keep_indices.iter().map(|&v| exps[v]).collect();
            terms.push((next, self.coeffs.get_ibig(i)));
        }
        PolyZZ::from_terms(keep_indices.len(), self.order, terms)
    }

    /// Lifts a polynomial over `keep_indices` back into `full_nvars`.
    pub fn embed_vars(&self, keep_indices: &[usize], full_nvars: usize, order: MonomialOrder) -> PolyZZ {
        let mut terms = Vec::new();
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            let mut full = vec![0u32; full_nvars];
            for (j, &dst) in keep_indices.iter().enumerate() {
                full[dst] = exps[j];
            }
            terms.push((full, self.coeffs.get_ibig(i)));
        }
        PolyZZ::from_terms(full_nvars, order, terms)
    }

    /// Shifts a single term by dividing out `prod x_v^{mins[v]}`.
    pub fn strip_monomial(&self, mins: &[u32]) -> PolyZZ {
        if mins.iter().all(|&m| m == 0) {
            return self.clone();
        }
        let mut terms = Vec::with_capacity(self.len());
        let mut exps = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut exps);
            for (e, &m) in exps.iter_mut().zip(mins.iter()) {
                *e -= m;
            }
            terms.push((exps.clone(), self.coeffs.get_ibig(i)));
        }
        PolyZZ::from_terms(self.nvars, self.order, terms)
    }
}

pub fn unit_exp(nvars: usize, var: usize, deg: u32) -> Vec<u32> {
    let mut e = vec![0u32; nvars];
    e[var] = deg;
    e
}

/// Computes `lcm(a, b)` for `UBig` values (`0` if either is `0`).
pub fn lcm_ubig(a: &UBig, b: &UBig) -> UBig {
    if a == &UBig::ZERO || b == &UBig::ZERO {
        return UBig::ZERO;
    }
    let g = gcd_ubig(a.clone(), b.clone());
    (a / g) * b
}
