//! Sparse multivariate polynomials over `ZZ` with `i64` fast-path + automatic `IBig`
//! promotion, bit-packed monomials, Johnson-heap multiplication, and heap division.

use std::cmp::Ordering;

use dashu_int::{IBig, UBig};

use crate::error::PolyError;
use crate::monomial::{
    GUARD_U64_8, GUARD_U64_16, GUARD_U128_8, GUARD_U128_16, MonomialOrder, MonomialStorage,
    PackingKind, choose_packing, cmp_flat, cmp_u64_8, cmp_u64_16, cmp_u128_8, cmp_u128_16,
    common_packing, div_exact_u64_8, div_exact_u64_16, div_exact_u128_8, div_exact_u128_16,
    grevlex_xor_u64_8, grevlex_xor_u64_16, grevlex_xor_u128_8, grevlex_xor_u128_16,
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CoeffStorageZZ {
    Small(Vec<i64>),
    Big(Vec<IBig>),
}

impl CoeffStorageZZ {
    pub fn kind(&self) -> &'static str {
        match self {
            CoeffStorageZZ::Small(_) => "i64",
            CoeffStorageZZ::Big(_) => "IBig",
        }
    }

    pub fn len(&self) -> usize {
        match self {
            CoeffStorageZZ::Small(v) => v.len(),
            CoeffStorageZZ::Big(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get_ibig(&self, idx: usize) -> IBig {
        match self {
            CoeffStorageZZ::Small(v) => IBig::from(v[idx]),
            CoeffStorageZZ::Big(v) => v[idx].clone(),
        }
    }

    pub fn to_big_vec(&self) -> Vec<IBig> {
        match self {
            CoeffStorageZZ::Small(v) => v.iter().map(|&c| IBig::from(c)).collect(),
            CoeffStorageZZ::Big(v) => v.clone(),
        }
    }

    pub fn promote_to_big(&mut self) {
        if let CoeffStorageZZ::Small(v) = self {
            let big = v.iter().map(|&c| IBig::from(c)).collect();
            *self = CoeffStorageZZ::Big(big);
        }
    }
}

/// Sparse multivariate polynomial over $\mathbb{Z}$, stored in strictly descending monomial order.
#[derive(Clone, Debug)]
pub struct PolyZZ {
    pub nvars: usize,
    pub order: MonomialOrder,
    pub monoms: MonomialStorage,
    pub coeffs: CoeffStorageZZ,
}

impl PartialEq for PolyZZ {
    fn eq(&self, other: &Self) -> bool {
        if self.nvars != other.nvars || self.order != other.order || self.len() != other.len() {
            return false;
        }
        let coeffs_eq = match (&self.coeffs, &other.coeffs) {
            (CoeffStorageZZ::Small(a), CoeffStorageZZ::Small(b)) => a == b,
            (CoeffStorageZZ::Big(a), CoeffStorageZZ::Big(b)) => a == b,
            _ => (0..self.len()).all(|i| self.coeffs.get_ibig(i) == other.coeffs.get_ibig(i)),
        };
        if !coeffs_eq {
            return false;
        }
        if self.monoms.kind() == other.monoms.kind() {
            return self.monoms == other.monoms;
        }
        let mut ea = vec![0u32; self.nvars];
        let mut eb = vec![0u32; self.nvars];
        for i in 0..self.len() {
            self.monoms.unpack_into(i, self.nvars, self.order, &mut ea);
            other.monoms.unpack_into(i, self.nvars, self.order, &mut eb);
            if ea != eb {
                return false;
            }
        }
        true
    }
}

impl Eq for PolyZZ {}

#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn gcd_ubig(mut a: UBig, mut b: UBig) -> UBig {
    while b != UBig::ZERO {
        let r = a % &b;
        a = b;
        b = r;
    }
    a
}

impl PolyZZ {
    pub fn zero(nvars: usize, order: MonomialOrder) -> Self {
        let kind = choose_packing(nvars, order, 0);
        Self {
            nvars,
            order,
            monoms: MonomialStorage::empty(kind, nvars),
            coeffs: CoeffStorageZZ::Small(Vec::new()),
        }
    }

    pub fn one(nvars: usize, order: MonomialOrder) -> Self {
        Self::from_i64(nvars, order, 1)
    }

    pub fn from_i64(nvars: usize, order: MonomialOrder, value: i64) -> Self {
        if value == 0 {
            return Self::zero(nvars, order);
        }
        let kind = choose_packing(nvars, order, 0);
        let mut monoms = MonomialStorage::empty(kind, nvars);
        let zeros = vec![0u32; nvars];
        monoms.push_exps(&zeros, order);
        Self {
            nvars,
            order,
            monoms,
            coeffs: CoeffStorageZZ::Small(vec![value]),
        }
    }

    pub fn from_ibig(nvars: usize, order: MonomialOrder, value: IBig) -> Self {
        if value == IBig::ZERO {
            return Self::zero(nvars, order);
        }
        if let Ok(small) = i64::try_from(&value) {
            return Self::from_i64(nvars, order, small);
        }
        let kind = choose_packing(nvars, order, 0);
        let mut monoms = MonomialStorage::empty(kind, nvars);
        let zeros = vec![0u32; nvars];
        monoms.push_exps(&zeros, order);
        Self {
            nvars,
            order,
            monoms,
            coeffs: CoeffStorageZZ::Big(vec![value]),
        }
    }

    pub fn from_var(nvars: usize, order: MonomialOrder, var_idx: usize) -> Self {
        assert!(var_idx < nvars);
        let kind = choose_packing(nvars, order, 1);
        let mut monoms = MonomialStorage::empty(kind, nvars);
        let mut exps = vec![0u32; nvars];
        exps[var_idx] = 1;
        monoms.push_exps(&exps, order);
        Self {
            nvars,
            order,
            monoms,
            coeffs: CoeffStorageZZ::Small(vec![1]),
        }
    }

    /// Constructs a canonical `PolyZZ` from unsorted `(exponents, coeff)` pairs,
    /// combining duplicate monomials and dropping zeros.
    pub fn from_terms(nvars: usize, order: MonomialOrder, terms: Vec<(Vec<u32>, IBig)>) -> Self {
        let mut max_deg = 0u64;
        for (e, c) in &terms {
            if c != &IBig::ZERO {
                let d: u64 = e.iter().map(|&x| x as u64).sum();
                if d > max_deg {
                    max_deg = d;
                }
            }
        }
        let kind = choose_packing(nvars, order, max_deg);
        let mut filtered: Vec<(Vec<u32>, IBig)> = terms
            .into_iter()
            .filter(|(_, c)| c != &IBig::ZERO)
            .collect();
        if filtered.is_empty() {
            return Self::zero(nvars, order);
        }
        filtered.sort_unstable_by(|a, b| cmp_flat(&b.0, &a.0, order));

        let mut monoms = MonomialStorage::empty(kind, nvars);
        let mut big_coeffs: Vec<IBig> = Vec::with_capacity(filtered.len());
        let mut all_small = true;
        let mut i = 0;
        while i < filtered.len() {
            let mut acc = filtered[i].1.clone();
            let mut j = i + 1;
            while j < filtered.len() && filtered[j].0 == filtered[i].0 {
                acc += &filtered[j].1;
                j += 1;
            }
            if acc != IBig::ZERO {
                all_small &= i64::try_from(&acc).is_ok();
                monoms.push_exps(&filtered[i].0, order);
                big_coeffs.push(acc);
            }
            i = j;
        }
        if big_coeffs.is_empty() {
            return Self::zero(nvars, order);
        }
        let coeffs = if all_small {
            CoeffStorageZZ::Small(big_coeffs.iter().map(|c| i64::try_from(c).unwrap()).collect())
        } else {
            CoeffStorageZZ::Big(big_coeffs)
        };
        Self {
            nvars,
            order,
            monoms,
            coeffs,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.coeffs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.coeffs.is_empty()
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.coeffs.is_empty()
    }

    pub fn is_constant(&self) -> bool {
        self.is_empty() || (self.len() == 1 && self.monoms.is_zero_monom(0, self.nvars, self.order))
    }

    pub fn storage_kind(&self) -> &'static str {
        self.monoms.kind().as_str()
    }

    pub fn coeff_kind(&self) -> &'static str {
        self.coeffs.kind()
    }

    pub fn content(&self) -> UBig {
        if self.is_zero() {
            return UBig::ZERO;
        }
        match &self.coeffs {
            CoeffStorageZZ::Small(v) => {
                let mut g: u128 = 0;
                for &c in v {
                    g = gcd_u128(g, (c as i128).unsigned_abs());
                    if g == 1 {
                        return UBig::ONE;
                    }
                }
                UBig::from(g)
            }
            CoeffStorageZZ::Big(v) => {
                use dashu_int::ops::UnsignedAbs;
                let mut g = (&v[0]).unsigned_abs();
                for c in &v[1..] {
                    if g == UBig::ONE {
                        return UBig::ONE;
                    }
                    g = gcd_ubig(g, c.unsigned_abs());
                }
                g
            }
        }
    }

    pub fn div_exact_scalar(&self, d: &UBig) -> Self {
        if self.is_zero() || d == &UBig::ONE {
            return self.clone();
        }
        match &self.coeffs {
            CoeffStorageZZ::Small(v) => {
                if let Ok(ds) = i64::try_from(d) {
                    Self {
                        nvars: self.nvars,
                        order: self.order,
                        monoms: self.monoms.clone(),
                        coeffs: CoeffStorageZZ::Small(v.iter().map(|&c| c / ds).collect()),
                    }
                } else {
                    self.clone()
                }
            }
            CoeffStorageZZ::Big(v) => {
                let di = IBig::from(d.clone());
                let q: Vec<IBig> = v.iter().map(|c| c / &di).collect();
                let all_small = q.iter().all(|c| i64::try_from(c).is_ok());
                let coeffs = if all_small {
                    CoeffStorageZZ::Small(q.iter().map(|c| i64::try_from(c).unwrap()).collect())
                } else {
                    CoeffStorageZZ::Big(q)
                };
                Self {
                    nvars: self.nvars,
                    order: self.order,
                    monoms: self.monoms.clone(),
                    coeffs,
                }
            }
        }
    }

    pub fn neg(&self) -> Self {
        if self.is_zero() {
            return self.clone();
        }
        let coeffs = match &self.coeffs {
            CoeffStorageZZ::Small(v) => {
                if v.contains(&i64::MIN) {
                    CoeffStorageZZ::Big(v.iter().map(|&c| -IBig::from(c)).collect())
                } else {
                    CoeffStorageZZ::Small(v.iter().map(|&c| -c).collect())
                }
            }
            CoeffStorageZZ::Big(v) => CoeffStorageZZ::Big(v.iter().map(|c| -c).collect()),
        };
        Self {
            nvars: self.nvars,
            order: self.order,
            monoms: self.monoms.clone(),
            coeffs,
        }
    }

    pub fn scale_ibig(&self, s: &IBig) -> Self {
        if self.is_zero() || s == &IBig::ZERO {
            return Self::zero(self.nvars, self.order);
        }
        if s == &IBig::ONE {
            return self.clone();
        }
        if let (CoeffStorageZZ::Small(v), Ok(ss)) = (&self.coeffs, i64::try_from(s)) {
            let mut out = Vec::with_capacity(v.len());
            let mut overflow = false;
            for &c in v {
                if let Some(p) = c.checked_mul(ss) {
                    out.push(p);
                } else {
                    overflow = true;
                    break;
                }
            }
            if !overflow {
                return Self {
                    nvars: self.nvars,
                    order: self.order,
                    monoms: self.monoms.clone(),
                    coeffs: CoeffStorageZZ::Small(out),
                };
            }
        }
        let big = self.coeffs.to_big_vec().into_iter().map(|c| c * s).collect();
        Self {
            nvars: self.nvars,
            order: self.order,
            monoms: self.monoms.clone(),
            coeffs: CoeffStorageZZ::Big(big),
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        self.add_sub_checked(other, false, None)
            .expect("unbounded add cannot exceed budget")
    }

    pub fn add_checked(&self, other: &Self, max_terms: Option<usize>) -> Result<Self, PolyError> {
        self.add_sub_checked(other, false, max_terms)
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add_sub_checked(other, true, None)
            .expect("unbounded sub cannot exceed budget")
    }

    pub fn sub_checked(&self, other: &Self, max_terms: Option<usize>) -> Result<Self, PolyError> {
        self.add_sub_checked(other, true, max_terms)
    }

    fn add_sub_checked(
        &self,
        other: &Self,
        is_sub: bool,
        max_terms: Option<usize>,
    ) -> Result<Self, PolyError> {
        debug_assert_eq!(self.nvars, other.nvars);
        debug_assert_eq!(self.order, other.order);
        let limit = max_terms.unwrap_or(usize::MAX);
        if self.is_zero() {
            return Ok(if is_sub { other.neg() } else { other.clone() });
        }
        if other.is_zero() {
            return Ok(self.clone());
        }
        let max_d = self
            .monoms
            .max_total_deg(self.nvars, self.order)
            .max(other.monoms.max_total_deg(self.nvars, self.order));
        let kind = common_packing(
            self.nvars,
            self.order,
            max_d,
            self.monoms.kind(),
            other.monoms.kind(),
        );
        let am = if self.monoms.kind() == kind {
            std::borrow::Cow::Borrowed(&self.monoms)
        } else {
            std::borrow::Cow::Owned(self.monoms.convert_to(kind, self.nvars, self.order))
        };
        let bm = if other.monoms.kind() == kind {
            std::borrow::Cow::Borrowed(&other.monoms)
        } else {
            std::borrow::Cow::Owned(other.monoms.convert_to(kind, self.nvars, self.order))
        };

        let mut out_m = MonomialStorage::empty(kind, self.nvars);
        let (mut i, mut j) = (0usize, 0usize);
        let (na, nb) = (self.len(), other.len());

        // Fast i64 merge loop with seamless promotion to IBig on overflow.
        if let (CoeffStorageZZ::Small(ac), CoeffStorageZZ::Small(bc)) = (&self.coeffs, &other.coeffs)
        {
            let mut out_c: Vec<i64> = Vec::with_capacity(na + nb);
            let mut overflow = false;
            while i < na && j < nb {
                match cmp_storage(&am, i, &bm, j, self.nvars, self.order) {
                    Ordering::Greater => {
                        push_monom_from(&mut out_m, &am, i, self.nvars);
                        out_c.push(ac[i]);
                        i += 1;
                    }
                    Ordering::Less => {
                        let c = if is_sub { bc[j].checked_neg() } else { Some(bc[j]) };
                        let Some(c) = c else {
                            overflow = true;
                            break;
                        };
                        push_monom_from(&mut out_m, &bm, j, self.nvars);
                        out_c.push(c);
                        j += 1;
                    }
                    Ordering::Equal => {
                        let sum = if is_sub {
                            ac[i].checked_sub(bc[j])
                        } else {
                            ac[i].checked_add(bc[j])
                        };
                        let Some(sum) = sum else {
                            overflow = true;
                            break;
                        };
                        if sum != 0 {
                            if out_c.len() >= limit {
                                return Err(PolyError::BudgetExceeded { limit });
                            }
                            push_monom_from(&mut out_m, &am, i, self.nvars);
                            out_c.push(sum);
                        }
                        i += 1;
                        j += 1;
                    }
                }
            }
            if !overflow {
                while i < na {
                    if out_c.len() >= limit {
                        return Err(PolyError::BudgetExceeded { limit });
                    }
                    push_monom_from(&mut out_m, &am, i, self.nvars);
                    out_c.push(ac[i]);
                    i += 1;
                }
                while j < nb {
                    let c = if is_sub { bc[j].checked_neg() } else { Some(bc[j]) };
                    let Some(c) = c else {
                        overflow = true;
                        break;
                    };
                    if out_c.len() >= limit {
                        return Err(PolyError::BudgetExceeded { limit });
                    }
                    push_monom_from(&mut out_m, &bm, j, self.nvars);
                    out_c.push(c);
                    j += 1;
                }
            }
            if !overflow {
                return Ok(Self {
                    nvars: self.nvars,
                    order: self.order,
                    monoms: out_m,
                    coeffs: CoeffStorageZZ::Small(out_c),
                });
            }
        }

        // BigInt fallback (also handles i64 overflow seamlessly).
        let ac = self.coeffs.to_big_vec();
        let bc = other.coeffs.to_big_vec();
        let mut out_m = MonomialStorage::empty(kind, self.nvars);
        let mut out_c: Vec<IBig> = Vec::with_capacity((na + nb).min(limit));
        let (mut i, mut j) = (0usize, 0usize);
        while i < na && j < nb {
            match cmp_storage(&am, i, &bm, j, self.nvars, self.order) {
                Ordering::Greater => {
                    if out_c.len() >= limit {
                        return Err(PolyError::BudgetExceeded { limit });
                    }
                    push_monom_from(&mut out_m, &am, i, self.nvars);
                    out_c.push(ac[i].clone());
                    i += 1;
                }
                Ordering::Less => {
                    if out_c.len() >= limit {
                        return Err(PolyError::BudgetExceeded { limit });
                    }
                    push_monom_from(&mut out_m, &bm, j, self.nvars);
                    out_c.push(if is_sub { -bc[j].clone() } else { bc[j].clone() });
                    j += 1;
                }
                Ordering::Equal => {
                    let sum = if is_sub { &ac[i] - &bc[j] } else { &ac[i] + &bc[j] };
                    if sum != IBig::ZERO {
                        if out_c.len() >= limit {
                            return Err(PolyError::BudgetExceeded { limit });
                        }
                        push_monom_from(&mut out_m, &am, i, self.nvars);
                        out_c.push(sum);
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        while i < na {
            if out_c.len() >= limit {
                return Err(PolyError::BudgetExceeded { limit });
            }
            push_monom_from(&mut out_m, &am, i, self.nvars);
            out_c.push(ac[i].clone());
            i += 1;
        }
        while j < nb {
            if out_c.len() >= limit {
                return Err(PolyError::BudgetExceeded { limit });
            }
            push_monom_from(&mut out_m, &bm, j, self.nvars);
            out_c.push(if is_sub { -bc[j].clone() } else { bc[j].clone() });
            j += 1;
        }
        Ok(Self {
            nvars: self.nvars,
            order: self.order,
            monoms: out_m,
            coeffs: CoeffStorageZZ::Big(out_c),
        })
    }

    pub fn mul(&self, other: &Self) -> Self {
        self.mul_checked(other, None)
            .expect("unbounded mul cannot exceed budget")
    }

    pub fn mul_checked(&self, other: &Self, max_terms: Option<usize>) -> Result<Self, PolyError> {
        debug_assert_eq!(self.nvars, other.nvars);
        debug_assert_eq!(self.order, other.order);
        if self.is_zero() || other.is_zero() {
            return Ok(Self::zero(self.nvars, self.order));
        }
        let deg_a = self.monoms.max_total_deg(self.nvars, self.order);
        let deg_b = other.monoms.max_total_deg(self.nvars, self.order);
        let max_deg = deg_a.saturating_add(deg_b);
        let kind = common_packing(
            self.nvars,
            self.order,
            max_deg,
            self.monoms.kind(),
            other.monoms.kind(),
        );
        self.mul_with_packing_checked(other, kind, max_terms)
    }

    fn mul_with_packing_checked(
        &self,
        other: &Self,
        kind: PackingKind,
        max_terms: Option<usize>,
    ) -> Result<Self, PolyError> {
        let limit = max_terms.unwrap_or(usize::MAX);
        let am = if self.monoms.kind() == kind {
            std::borrow::Cow::Borrowed(&self.monoms)
        } else {
            std::borrow::Cow::Owned(self.monoms.convert_to(kind, self.nvars, self.order))
        };
        let bm = if other.monoms.kind() == kind {
            std::borrow::Cow::Borrowed(&other.monoms)
        } else {
            std::borrow::Cow::Owned(other.monoms.convert_to(kind, self.nvars, self.order))
        };

        // Ensure `a` is the smaller operand so Johnson heap size is `O(min(|f|, |g|))`.
        let (a_m, a_c, b_m, b_c) = if self.len() <= other.len() {
            (am.as_ref(), &self.coeffs, bm.as_ref(), &other.coeffs)
        } else {
            (bm.as_ref(), &other.coeffs, am.as_ref(), &self.coeffs)
        };

        match (a_c, b_c) {
            (CoeffStorageZZ::Small(ac), CoeffStorageZZ::Small(bc)) => {
                match mul_heap_small(a_m, ac, b_m, bc, self.nvars, self.order, limit) {
                    MulOutcome::Ok((out_m, out_c)) => {
                        return Ok(Self {
                            nvars: self.nvars,
                            order: self.order,
                            monoms: out_m,
                            coeffs: CoeffStorageZZ::Small(out_c),
                        });
                    }
                    MulOutcome::BudgetExceeded(lim) => {
                        return Err(PolyError::BudgetExceeded { limit: lim });
                    }
                    MulOutcome::Overflow => {}
                }
                let ab = ac.iter().map(|&c| IBig::from(c)).collect::<Vec<_>>();
                let bb = bc.iter().map(|&c| IBig::from(c)).collect::<Vec<_>>();
                let (out_m, out_c) =
                    mul_heap_big(a_m, &ab, b_m, &bb, self.nvars, self.order, limit)?;
                Ok(Self {
                    nvars: self.nvars,
                    order: self.order,
                    monoms: out_m,
                    coeffs: CoeffStorageZZ::Big(out_c),
                })
            }
            _ => {
                let ab = a_c.to_big_vec();
                let bb = b_c.to_big_vec();
                let (out_m, out_c) =
                    mul_heap_big(a_m, &ab, b_m, &bb, self.nvars, self.order, limit)?;
                Ok(Self {
                    nvars: self.nvars,
                    order: self.order,
                    monoms: out_m,
                    coeffs: CoeffStorageZZ::Big(out_c),
                })
            }
        }
    }

    pub fn pow(&self, exp: u32) -> Self {
        self.pow_checked(exp, None)
            .expect("unbounded pow cannot exceed budget")
    }

    pub fn pow_checked(&self, exp: u32, max_terms: Option<usize>) -> Result<Self, PolyError> {
        if exp == 0 {
            return Ok(Self::one(self.nvars, self.order));
        }
        if exp == 1 || self.is_zero() {
            return Ok(self.clone());
        }
        let deg = self.monoms.max_total_deg(self.nvars, self.order);
        let max_deg = deg.saturating_mul(exp as u64);
        let kind = if self.monoms.kind() == PackingKind::Flat {
            PackingKind::Flat
        } else {
            choose_packing(self.nvars, self.order, max_deg)
        };

        // Monomial fast-path: `(c * m)^exp = c^exp * m^exp`.
        if self.len() == 1 {
            let mut exps = vec![0u32; self.nvars];
            self.monoms.unpack_into(0, self.nvars, self.order, &mut exps);
            for e in &mut exps {
                *e = e.saturating_mul(exp);
            }
            let mut out_m = MonomialStorage::empty(kind, self.nvars);
            out_m.push_exps(&exps, self.order);
            let c = self.coeffs.get_ibig(0);
            let cp = ibig_pow_u32(c, exp);
            let coeffs = if let Ok(s) = i64::try_from(&cp) {
                CoeffStorageZZ::Small(vec![s])
            } else {
                CoeffStorageZZ::Big(vec![cp])
            };
            return Ok(Self {
                nvars: self.nvars,
                order: self.order,
                monoms: out_m,
                coeffs,
            });
        }

        let base = Self {
            nvars: self.nvars,
            order: self.order,
            monoms: self.monoms.convert_to(kind, self.nvars, self.order),
            coeffs: self.coeffs.clone(),
        };

        // Linear Johnson-heap chain for small bases (e.g. `(x+y+z+1)^20` has heap size 4,
        // and DoS inputs like `(x+y+z+w+1)^100` hit `max_terms` in < 5 ms with a tiny heap!).
        if base.len() <= 16 && exp <= 256 {
            let mut acc = base.clone();
            for _ in 1..exp {
                acc = acc.mul_with_packing_checked(&base, kind, max_terms)?;
            }
            return Ok(acc);
        }

        // Binary exponentiation for larger bases or high exponents.
        let mut res = Self::one(self.nvars, self.order);
        res.monoms = res.monoms.convert_to(kind, self.nvars, self.order);
        let mut b = base;
        let mut e = exp;
        while e > 0 {
            if (e & 1) == 1 {
                res = res.mul_with_packing_checked(&b, kind, max_terms)?;
            }
            e >>= 1;
            if e > 0 {
                b = b.mul_with_packing_checked(&b, kind, max_terms)?;
            }
        }
        Ok(res)
    }

    /// Multivariate Euclidean division over $\mathbb{Z}$ returning `(quotient, remainder)`.
    ///
    /// Note: strictly requires `LC(divisor)` to divide `LC(cur)` in $\mathbb{Z}$ to emit a quotient term.
    pub fn div_rem(&self, divisor: &Self) -> Result<(Self, Self), PolyError> {
        self.div_impl(divisor, false, None)
            .map(|opt| opt.expect("div_rem always succeeds for non-zero divisor"))
    }

    pub fn div_rem_checked(
        &self,
        divisor: &Self,
        max_terms: Option<usize>,
    ) -> Result<(Self, Self), PolyError> {
        self.div_impl(divisor, false, max_terms)
            .map(|opt| opt.expect("div_rem always succeeds for non-zero divisor"))
    }

    /// Fail-fast exact division over $\mathbb{Z}$: returns `Ok(None)` on the first
    /// leading term not divisible by `LT(divisor)`.
    pub fn try_div_exact(&self, divisor: &Self) -> Result<Option<Self>, PolyError> {
        Ok(self.div_impl(divisor, true, None)?.map(|(q, _)| q))
    }

    pub fn try_div_exact_checked(
        &self,
        divisor: &Self,
        max_terms: Option<usize>,
    ) -> Result<Option<Self>, PolyError> {
        Ok(self.div_impl(divisor, true, max_terms)?.map(|(q, _)| q))
    }

    fn div_impl(
        &self,
        divisor: &Self,
        exact_only: bool,
        max_terms: Option<usize>,
    ) -> Result<Option<(Self, Self)>, PolyError> {
        let limit = max_terms.unwrap_or(usize::MAX);
        if divisor.is_zero() {
            return Err(PolyError::DivisionByZero);
        }
        if self.is_zero() {
            return Ok(Some((
                Self::zero(self.nvars, self.order),
                Self::zero(self.nvars, self.order),
            )));
        }

        let max_d = self
            .monoms
            .max_total_deg(self.nvars, self.order)
            .max(divisor.monoms.max_total_deg(self.nvars, self.order));
        let kind = common_packing(
            self.nvars,
            self.order,
            max_d,
            self.monoms.kind(),
            divisor.monoms.kind(),
        );
        let f_m = self.monoms.convert_to(kind, self.nvars, self.order);
        let g_m = divisor.monoms.convert_to(kind, self.nvars, self.order);

        // Fast path: packed `i64` Monagan–Pearce heap division (zero per-step polynomial copies!).
        if let (CoeffStorageZZ::Small(fc), CoeffStorageZZ::Small(gc)) =
            (&self.coeffs, &divisor.coeffs)
        {
            match div_dispatch_small(&f_m, fc, &g_m, gc, self.nvars, self.order, exact_only, limit) {
                DivOutcome::Exact((qm, qc, rm, rc)) => {
                    return Ok(Some((
                        Self {
                            nvars: self.nvars,
                            order: self.order,
                            monoms: qm,
                            coeffs: CoeffStorageZZ::Small(qc),
                        },
                        Self {
                            nvars: self.nvars,
                            order: self.order,
                            monoms: rm,
                            coeffs: CoeffStorageZZ::Small(rc),
                        },
                    )));
                }
                DivOutcome::NotDivisible => return Ok(None),
                DivOutcome::BudgetExceeded(lim) => {
                    return Err(PolyError::BudgetExceeded { limit: lim });
                }
                DivOutcome::Overflow => {}
            }
        }

        // BigInt packed Monagan–Pearce heap division.
        let fb = self.coeffs.to_big_vec();
        let gb = divisor.coeffs.to_big_vec();
        match div_dispatch_big(&f_m, &fb, &g_m, &gb, self.nvars, self.order, exact_only, limit) {
            DivOutcome::Exact((qm, qc, rm, rc)) => Ok(Some((
                Self {
                    nvars: self.nvars,
                    order: self.order,
                    monoms: qm,
                    coeffs: compact_coeffs(qc),
                },
                Self {
                    nvars: self.nvars,
                    order: self.order,
                    monoms: rm,
                    coeffs: compact_coeffs(rc),
                },
            ))),
            DivOutcome::NotDivisible => Ok(None),
            DivOutcome::BudgetExceeded(lim) => Err(PolyError::BudgetExceeded { limit: lim }),
            DivOutcome::Overflow => {
                // Guard-bit overflow in packed key addition: fall back to Flat storage.
                let ff = self.monoms.convert_to(PackingKind::Flat, self.nvars, self.order);
                let gf = divisor.monoms.convert_to(PackingKind::Flat, self.nvars, self.order);
                let (MonomialStorage::Flat { data: fd, .. }, MonomialStorage::Flat { data: gd, .. }) =
                    (&ff, &gf)
                else {
                    unreachable!()
                };
                match heap_div_flat_big(fd, &fb, gd, &gb, self.nvars, self.order, exact_only, limit) {
                    DivOutcome::Exact((qd, qc, rd, rc)) => Ok(Some((
                        Self {
                            nvars: self.nvars,
                            order: self.order,
                            monoms: MonomialStorage::Flat {
                                stride: self.nvars,
                                data: qd,
                            },
                            coeffs: compact_coeffs(qc),
                        },
                        Self {
                            nvars: self.nvars,
                            order: self.order,
                            monoms: MonomialStorage::Flat {
                                stride: self.nvars,
                                data: rd,
                            },
                            coeffs: compact_coeffs(rc),
                        },
                    ))),
                    DivOutcome::NotDivisible => Ok(None),
                    DivOutcome::BudgetExceeded(lim) => Err(PolyError::BudgetExceeded { limit: lim }),
                    DivOutcome::Overflow => unreachable!("Flat BigInt division cannot overflow"),
                }
            }
        }
    }
}

fn compact_coeffs(big: Vec<IBig>) -> CoeffStorageZZ {
    if big.iter().all(|c| i64::try_from(c).is_ok()) {
        CoeffStorageZZ::Small(big.iter().map(|c| i64::try_from(c).unwrap()).collect())
    } else {
        CoeffStorageZZ::Big(big)
    }
}

#[inline]
fn div_rem_ibig(a: &IBig, b: &IBig) -> (IBig, IBig) {
    let q = a / b;
    let r = a - &q * b;
    (q, r)
}

fn ibig_pow_u32(mut base: IBig, mut exp: u32) -> IBig {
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

fn cmp_storage(
    a: &MonomialStorage,
    ia: usize,
    b: &MonomialStorage,
    ib: usize,
    nvars: usize,
    order: MonomialOrder,
) -> Ordering {
    match (a, b) {
        (MonomialStorage::PackedU64_8(va), MonomialStorage::PackedU64_8(vb)) => {
            cmp_u64_8(va[ia], vb[ib], order)
        }
        (MonomialStorage::PackedU64_16(va), MonomialStorage::PackedU64_16(vb)) => {
            cmp_u64_16(va[ia], vb[ib], order)
        }
        (MonomialStorage::PackedU128_8(va), MonomialStorage::PackedU128_8(vb)) => {
            cmp_u128_8(va[ia], vb[ib], order)
        }
        (MonomialStorage::PackedU128_16(va), MonomialStorage::PackedU128_16(vb)) => {
            cmp_u128_16(va[ia], vb[ib], order)
        }
        (
            MonomialStorage::Flat {
                stride: sa,
                data: da,
            },
            MonomialStorage::Flat {
                stride: sb,
                data: db,
            },
        ) => cmp_flat(
            &da[ia * sa..ia * sa + nvars],
            &db[ib * sb..ib * sb + nvars],
            order,
        ),
        _ => unreachable!("storages must share packing kind"),
    }
}

fn push_monom_from(dst: &mut MonomialStorage, src: &MonomialStorage, idx: usize, nvars: usize) {
    match (dst, src) {
        (MonomialStorage::PackedU64_8(d), MonomialStorage::PackedU64_8(s)) => d.push(s[idx]),
        (MonomialStorage::PackedU64_16(d), MonomialStorage::PackedU64_16(s)) => d.push(s[idx]),
        (MonomialStorage::PackedU128_8(d), MonomialStorage::PackedU128_8(s)) => d.push(s[idx]),
        (MonomialStorage::PackedU128_16(d), MonomialStorage::PackedU128_16(s)) => d.push(s[idx]),
        (
            MonomialStorage::Flat { data: d, .. },
            MonomialStorage::Flat { stride, data: s },
        ) => {
            let start = idx * stride;
            d.extend_from_slice(&s[start..start + nvars]);
        }
        _ => unreachable!("storages must share packing kind"),
    }
}

// --- Specialized zero-branch Johnson binary heap multiplication ---

#[derive(Copy, Clone)]
struct HeapItem<K: Copy> {
    key: K,
    a_idx: usize,
    b_idx: usize,
}

#[inline]
fn sift_down<K: Copy, F: Fn(K, K) -> Ordering>(heap: &mut [HeapItem<K>], mut i: usize, cmp: &F) {
    let n = heap.len();
    if i >= n {
        return;
    }
    // Floyd hole-sifting: save moving item once, shift best child up, write once at end.
    let item = heap[i];
    loop {
        let left = 2 * i + 1;
        if left >= n {
            break;
        }
        let right = left + 1;
        let best = if right < n && cmp(heap[right].key, heap[left].key) == Ordering::Greater {
            right
        } else {
            left
        };
        if cmp(heap[best].key, item.key) == Ordering::Greater {
            heap[i] = heap[best];
            i = best;
        } else {
            break;
        }
    }
    heap[i] = item;
}

// --- Open-addressed L1/L2 hash-accumulator multiplication (zero heap overhead) ---

const HASH_MUL_MAX_PRODS: usize = 262_144;

#[inline]
fn hash_u64_slot(k: u64, shift: u32) -> usize {
    (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize
}

#[inline]
fn hash_u128_slot(k: u128, shift: u32) -> usize {
    let folded = (k as u64) ^ ((k >> 64) as u64);
    (folded.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize
}

fn grow_hash_u64(keys: &mut Vec<u64>, vals: &mut Vec<i128>, shift: &mut u32) {
    let new_cap = keys.len() * 2;
    let new_shift = 64 - new_cap.trailing_zeros();
    let mask = new_cap - 1;
    let mut nk = vec![u64::MAX; new_cap];
    let mut nv = vec![0i128; new_cap];
    for (&k, &v) in keys.iter().zip(vals.iter()) {
        if k != u64::MAX {
            let mut idx = hash_u64_slot(k, new_shift);
            while nk[idx] != u64::MAX {
                idx = (idx + 1) & mask;
            }
            nk[idx] = k;
            nv[idx] = v;
        }
    }
    *keys = nk;
    *vals = nv;
    *shift = new_shift;
}

enum MulOutcome<T> {
    Ok(T),
    Overflow,
    BudgetExceeded(usize),
}

fn hash_mul_packed_u64_small(
    a_m: &[u64],
    a_c: &[i64],
    b_m: &[u64],
    b_c: &[i64],
    xor_mask: u64,
    limit: usize,
) -> MulOutcome<(Vec<u64>, Vec<i64>)> {
    let na = a_m.len();
    let nb = b_m.len();
    let est = (na + nb)
        .saturating_mul(4)
        .max(64)
        .min((na.saturating_mul(nb).saturating_mul(2)).saturating_add(64))
        .min(limit.saturating_mul(2).max(64));
    let cap = est.next_power_of_two();
    let mut shift = 64 - cap.trailing_zeros();
    let mut keys = vec![u64::MAX; cap];
    let mut vals = vec![0i128; cap];
    let mut count = 0usize;

    for i in 0..na {
        let am = a_m[i];
        let ac = a_c[i] as i128;
        for j in 0..nb {
            let k = am + b_m[j];
            let prod = ac * (b_c[j] as i128);
            let mask = keys.len() - 1;
            let mut idx = hash_u64_slot(k, shift);
            loop {
                let slot_k = keys[idx];
                if slot_k == k {
                    let Some(next_v) = vals[idx].checked_add(prod) else {
                        return MulOutcome::Overflow;
                    };
                    vals[idx] = next_v;
                    break;
                }
                if slot_k == u64::MAX {
                    count += 1;
                    if count > limit {
                        return MulOutcome::BudgetExceeded(limit);
                    }
                    keys[idx] = k;
                    vals[idx] = prod;
                    if count * 2 >= keys.len() {
                        grow_hash_u64(&mut keys, &mut vals, &mut shift);
                    }
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
    }

    let mut entries: Vec<(u64, u64, i64)> = Vec::with_capacity(count.min(limit));
    for (&k, &v) in keys.iter().zip(vals.iter()) {
        if k != u64::MAX && v != 0 {
            if entries.len() >= limit {
                return MulOutcome::BudgetExceeded(limit);
            }
            let Ok(small) = i64::try_from(v) else {
                return MulOutcome::Overflow;
            };
            entries.push((k ^ xor_mask, k, small));
        }
    }
    entries.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
    let mut out_m = Vec::with_capacity(entries.len());
    let mut out_c = Vec::with_capacity(entries.len());
    for (_, k, c) in entries {
        out_m.push(k);
        out_c.push(c);
    }
    MulOutcome::Ok((out_m, out_c))
}

fn grow_hash_u128(keys: &mut Vec<u128>, vals: &mut Vec<i128>, shift: &mut u32) {
    let new_cap = keys.len() * 2;
    let new_shift = 64 - new_cap.trailing_zeros();
    let mask = new_cap - 1;
    let mut nk = vec![u128::MAX; new_cap];
    let mut nv = vec![0i128; new_cap];
    for (&k, &v) in keys.iter().zip(vals.iter()) {
        if k != u128::MAX {
            let mut idx = hash_u128_slot(k, new_shift);
            while nk[idx] != u128::MAX {
                idx = (idx + 1) & mask;
            }
            nk[idx] = k;
            nv[idx] = v;
        }
    }
    *keys = nk;
    *vals = nv;
    *shift = new_shift;
}

fn hash_mul_packed_u128_small(
    a_m: &[u128],
    a_c: &[i64],
    b_m: &[u128],
    b_c: &[i64],
    xor_mask: u128,
    limit: usize,
) -> MulOutcome<(Vec<u128>, Vec<i64>)> {
    let na = a_m.len();
    let nb = b_m.len();
    let est = (na + nb)
        .saturating_mul(4)
        .max(64)
        .min((na.saturating_mul(nb).saturating_mul(2)).saturating_add(64))
        .min(limit.saturating_mul(2).max(64));
    let cap = est.next_power_of_two();
    let mut shift = 64 - cap.trailing_zeros();
    let mut keys = vec![u128::MAX; cap];
    let mut vals = vec![0i128; cap];
    let mut count = 0usize;

    for i in 0..na {
        let am = a_m[i];
        let ac = a_c[i] as i128;
        for j in 0..nb {
            let k = am + b_m[j];
            let prod = ac * (b_c[j] as i128);
            let mask = keys.len() - 1;
            let mut idx = hash_u128_slot(k, shift);
            loop {
                let slot_k = keys[idx];
                if slot_k == k {
                    let Some(next_v) = vals[idx].checked_add(prod) else {
                        return MulOutcome::Overflow;
                    };
                    vals[idx] = next_v;
                    break;
                }
                if slot_k == u128::MAX {
                    count += 1;
                    if count > limit {
                        return MulOutcome::BudgetExceeded(limit);
                    }
                    keys[idx] = k;
                    vals[idx] = prod;
                    if count * 2 >= keys.len() {
                        grow_hash_u128(&mut keys, &mut vals, &mut shift);
                    }
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
    }

    let mut entries: Vec<(u128, u128, i64)> = Vec::with_capacity(count.min(limit));
    for (&k, &v) in keys.iter().zip(vals.iter()) {
        if k != u128::MAX && v != 0 {
            if entries.len() >= limit {
                return MulOutcome::BudgetExceeded(limit);
            }
            let Ok(small) = i64::try_from(v) else {
                return MulOutcome::Overflow;
            };
            entries.push((k ^ xor_mask, k, small));
        }
    }
    entries.sort_unstable_by_key(|x| std::cmp::Reverse(x.0));
    let mut out_m = Vec::with_capacity(entries.len());
    let mut out_c = Vec::with_capacity(entries.len());
    for (_, k, c) in entries {
        out_m.push(k);
        out_c.push(c);
    }
    MulOutcome::Ok((out_m, out_c))
}

fn heap_mul_packed_small<K: Copy + Eq>(
    a_m: &[K],
    a_c: &[i64],
    b_m: &[K],
    b_c: &[i64],
    add_key: impl Fn(K, K) -> K,
    cmp: impl Fn(K, K) -> Ordering,
    limit: usize,
) -> MulOutcome<(Vec<K>, Vec<i64>)> {
    let na = a_m.len();
    let nb = b_m.len();
    let mut heap: Vec<HeapItem<K>> = Vec::with_capacity(na);
    for (i, &am) in a_m.iter().enumerate() {
        heap.push(HeapItem {
            key: add_key(am, b_m[0]),
            a_idx: i,
            b_idx: 0,
        });
    }
    for i in (0..na / 2).rev() {
        sift_down(&mut heap, i, &cmp);
    }

    let mut out_m: Vec<K> = Vec::with_capacity((na + nb).min(limit));
    let mut out_c: Vec<i64> = Vec::with_capacity((na + nb).min(limit));

    while !heap.is_empty() {
        let cur_key = heap[0].key;
        let mut acc: i128 = 0;

        while !heap.is_empty() && heap[0].key == cur_key {
            let item = heap[0];
            let prod = (a_c[item.a_idx] as i128) * (b_c[item.b_idx] as i128);
            let Some(next_acc) = acc.checked_add(prod) else {
                return MulOutcome::Overflow;
            };
            acc = next_acc;
            let next_b = item.b_idx + 1;
            if next_b < nb {
                heap[0] = HeapItem {
                    key: add_key(a_m[item.a_idx], b_m[next_b]),
                    a_idx: item.a_idx,
                    b_idx: next_b,
                };
                sift_down(&mut heap, 0, &cmp);
            } else {
                let last = heap.pop().unwrap();
                if !heap.is_empty() {
                    heap[0] = last;
                    sift_down(&mut heap, 0, &cmp);
                }
            }
        }

        if acc != 0 {
            if out_m.len() >= limit {
                return MulOutcome::BudgetExceeded(limit);
            }
            let Ok(small) = i64::try_from(acc) else {
                return MulOutcome::Overflow;
            };
            out_m.push(cur_key);
            out_c.push(small);
        }
    }
    MulOutcome::Ok((out_m, out_c))
}

fn heap_mul_packed_big<K: Copy + Eq>(
    a_m: &[K],
    a_c: &[IBig],
    b_m: &[K],
    b_c: &[IBig],
    add_key: impl Fn(K, K) -> K,
    cmp: impl Fn(K, K) -> Ordering,
    limit: usize,
) -> Result<(Vec<K>, Vec<IBig>), PolyError> {
    let na = a_m.len();
    let nb = b_m.len();
    let mut heap: Vec<HeapItem<K>> = Vec::with_capacity(na);
    for (i, &am) in a_m.iter().enumerate() {
        heap.push(HeapItem {
            key: add_key(am, b_m[0]),
            a_idx: i,
            b_idx: 0,
        });
    }
    for i in (0..na / 2).rev() {
        sift_down(&mut heap, i, &cmp);
    }

    let mut out_m: Vec<K> = Vec::with_capacity((na + nb).min(limit));
    let mut out_c: Vec<IBig> = Vec::with_capacity((na + nb).min(limit));

    while !heap.is_empty() {
        let cur_key = heap[0].key;
        let mut acc = IBig::ZERO;

        while !heap.is_empty() && heap[0].key == cur_key {
            let item = heap[0];
            acc += &a_c[item.a_idx] * &b_c[item.b_idx];
            let next_b = item.b_idx + 1;
            if next_b < nb {
                heap[0] = HeapItem {
                    key: add_key(a_m[item.a_idx], b_m[next_b]),
                    a_idx: item.a_idx,
                    b_idx: next_b,
                };
                sift_down(&mut heap, 0, &cmp);
            } else {
                let last = heap.pop().unwrap();
                if !heap.is_empty() {
                    heap[0] = last;
                    sift_down(&mut heap, 0, &cmp);
                }
            }
        }

        if acc != IBig::ZERO {
            if out_m.len() >= limit {
                return Err(PolyError::BudgetExceeded { limit });
            }
            out_m.push(cur_key);
            out_c.push(acc);
        }
    }
    Ok((out_m, out_c))
}

fn mul_heap_small(
    a_m: &MonomialStorage,
    a_c: &[i64],
    b_m: &MonomialStorage,
    b_c: &[i64],
    nvars: usize,
    order: MonomialOrder,
    limit: usize,
) -> MulOutcome<(MonomialStorage, Vec<i64>)> {
    // For tiny multipliers (e.g. `<= 8` terms), the Johnson heap stays in 2 cache lines,
    // skips sorting/hash-table allocation, and aborts immediately on `max_terms`!
    let use_hash = a_c.len() > 8 && a_c.len().saturating_mul(b_c.len()) <= HASH_MUL_MAX_PRODS;
    let map_out = |res: MulOutcome<(Vec<u64>, Vec<i64>)>, wrap: fn(Vec<u64>) -> MonomialStorage| match res {
        MulOutcome::Ok((m, c)) => MulOutcome::Ok((wrap(m), c)),
        MulOutcome::Overflow => MulOutcome::Overflow,
        MulOutcome::BudgetExceeded(l) => MulOutcome::BudgetExceeded(l),
    };
    let map_out128 = |res: MulOutcome<(Vec<u128>, Vec<i64>)>, wrap: fn(Vec<u128>) -> MonomialStorage| match res {
        MulOutcome::Ok((m, c)) => MulOutcome::Ok((wrap(m), c)),
        MulOutcome::Overflow => MulOutcome::Overflow,
        MulOutcome::BudgetExceeded(l) => MulOutcome::BudgetExceeded(l),
    };
    match (a_m, b_m) {
        (MonomialStorage::PackedU64_8(am), MonomialStorage::PackedU64_8(bm)) => {
            let r = if use_hash {
                hash_mul_packed_u64_small(am, a_c, bm, b_c, grevlex_xor_u64_8(order), limit)
            } else {
                heap_mul_packed_small(am, a_c, bm, b_c, |x, y| x + y, |x, y| cmp_u64_8(x, y, order), limit)
            };
            map_out(r, MonomialStorage::PackedU64_8)
        }
        (MonomialStorage::PackedU64_16(am), MonomialStorage::PackedU64_16(bm)) => {
            let r = if use_hash {
                hash_mul_packed_u64_small(am, a_c, bm, b_c, grevlex_xor_u64_16(order), limit)
            } else {
                heap_mul_packed_small(am, a_c, bm, b_c, |x, y| x + y, |x, y| cmp_u64_16(x, y, order), limit)
            };
            map_out(r, MonomialStorage::PackedU64_16)
        }
        (MonomialStorage::PackedU128_8(am), MonomialStorage::PackedU128_8(bm)) => {
            let r = if use_hash {
                hash_mul_packed_u128_small(am, a_c, bm, b_c, grevlex_xor_u128_8(order), limit)
            } else {
                heap_mul_packed_small(am, a_c, bm, b_c, |x, y| x + y, |x, y| cmp_u128_8(x, y, order), limit)
            };
            map_out128(r, MonomialStorage::PackedU128_8)
        }
        (MonomialStorage::PackedU128_16(am), MonomialStorage::PackedU128_16(bm)) => {
            let r = if use_hash {
                hash_mul_packed_u128_small(am, a_c, bm, b_c, grevlex_xor_u128_16(order), limit)
            } else {
                heap_mul_packed_small(am, a_c, bm, b_c, |x, y| x + y, |x, y| cmp_u128_16(x, y, order), limit)
            };
            map_out128(r, MonomialStorage::PackedU128_16)
        }
        (
            MonomialStorage::Flat { stride, data: ad },
            MonomialStorage::Flat { data: bd, .. },
        ) => match mul_flat_small(ad, a_c, bd, b_c, *stride, nvars, order, limit) {
            MulOutcome::Ok((d, c)) => MulOutcome::Ok((MonomialStorage::Flat { stride: *stride, data: d }, c)),
            MulOutcome::Overflow => MulOutcome::Overflow,
            MulOutcome::BudgetExceeded(l) => MulOutcome::BudgetExceeded(l),
        },
        _ => unreachable!(),
    }
}

fn mul_heap_big(
    a_m: &MonomialStorage,
    a_c: &[IBig],
    b_m: &MonomialStorage,
    b_c: &[IBig],
    nvars: usize,
    order: MonomialOrder,
    limit: usize,
) -> Result<(MonomialStorage, Vec<IBig>), PolyError> {
    match (a_m, b_m) {
        (MonomialStorage::PackedU64_8(am), MonomialStorage::PackedU64_8(bm)) => {
            let (m, c) =
                heap_mul_packed_big(am, a_c, bm, b_c, |x, y| x + y, |x, y| cmp_u64_8(x, y, order), limit)?;
            Ok((MonomialStorage::PackedU64_8(m), c))
        }
        (MonomialStorage::PackedU64_16(am), MonomialStorage::PackedU64_16(bm)) => {
            let (m, c) =
                heap_mul_packed_big(am, a_c, bm, b_c, |x, y| x + y, |x, y| cmp_u64_16(x, y, order), limit)?;
            Ok((MonomialStorage::PackedU64_16(m), c))
        }
        (MonomialStorage::PackedU128_8(am), MonomialStorage::PackedU128_8(bm)) => {
            let (m, c) =
                heap_mul_packed_big(am, a_c, bm, b_c, |x, y| x + y, |x, y| cmp_u128_8(x, y, order), limit)?;
            Ok((MonomialStorage::PackedU128_8(m), c))
        }
        (MonomialStorage::PackedU128_16(am), MonomialStorage::PackedU128_16(bm)) => {
            let (m, c) =
                heap_mul_packed_big(am, a_c, bm, b_c, |x, y| x + y, |x, y| cmp_u128_16(x, y, order), limit)?;
            Ok((MonomialStorage::PackedU128_16(m), c))
        }
        (
            MonomialStorage::Flat { stride, data: ad },
            MonomialStorage::Flat { data: bd, .. },
        ) => {
            let (d, c) = mul_flat_big(ad, a_c, bd, b_c, *stride, nvars, order, limit)?;
            Ok((MonomialStorage::Flat { stride: *stride, data: d }, c))
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn mul_flat_small(
    ad: &[u32],
    ac: &[i64],
    bd: &[u32],
    bc: &[i64],
    stride: usize,
    nvars: usize,
    order: MonomialOrder,
    limit: usize,
) -> MulOutcome<(Vec<u32>, Vec<i64>)> {
    let na = ac.len();
    let nb = bc.len();
    let mut prods: Vec<(Vec<u32>, i128)> = Vec::with_capacity(na.saturating_mul(nb).min(limit.saturating_mul(8)));
    for i in 0..na {
        let sa = &ad[i * stride..i * stride + nvars];
        for j in 0..nb {
            let sb = &bd[j * stride..j * stride + nvars];
            let m: Vec<u32> = sa.iter().zip(sb.iter()).map(|(x, y)| x + y).collect();
            prods.push((m, (ac[i] as i128) * (bc[j] as i128)));
        }
    }
    prods.sort_unstable_by(|a, b| cmp_flat(&b.0, &a.0, order));
    let mut out_d = Vec::new();
    let mut out_c = Vec::new();
    let mut i = 0;
    while i < prods.len() {
        let mut acc = prods[i].1;
        let mut j = i + 1;
        while j < prods.len() && prods[j].0 == prods[i].0 {
            let Some(next_acc) = acc.checked_add(prods[j].1) else {
                return MulOutcome::Overflow;
            };
            acc = next_acc;
            j += 1;
        }
        if acc != 0 {
            if out_c.len() >= limit {
                return MulOutcome::BudgetExceeded(limit);
            }
            let Ok(s) = i64::try_from(acc) else {
                return MulOutcome::Overflow;
            };
            out_d.extend_from_slice(&prods[i].0);
            out_c.push(s);
        }
        i = j;
    }
    MulOutcome::Ok((out_d, out_c))
}

#[allow(clippy::too_many_arguments)]
fn mul_flat_big(
    ad: &[u32],
    ac: &[IBig],
    bd: &[u32],
    bc: &[IBig],
    stride: usize,
    nvars: usize,
    order: MonomialOrder,
    limit: usize,
) -> Result<(Vec<u32>, Vec<IBig>), PolyError> {
    let na = ac.len();
    let nb = bc.len();
    let mut prods: Vec<(Vec<u32>, IBig)> = Vec::with_capacity(na.saturating_mul(nb).min(limit.saturating_mul(8)));
    for i in 0..na {
        let sa = &ad[i * stride..i * stride + nvars];
        for j in 0..nb {
            let sb = &bd[j * stride..j * stride + nvars];
            let m: Vec<u32> = sa.iter().zip(sb.iter()).map(|(x, y)| x + y).collect();
            prods.push((m, &ac[i] * &bc[j]));
        }
    }
    prods.sort_unstable_by(|a, b| cmp_flat(&b.0, &a.0, order));
    let mut out_d = Vec::new();
    let mut out_c = Vec::new();
    let mut i = 0;
    while i < prods.len() {
        let mut acc = prods[i].1.clone();
        let mut j = i + 1;
        while j < prods.len() && prods[j].0 == prods[i].0 {
            acc += &prods[j].1;
            j += 1;
        }
        if acc != IBig::ZERO {
            if out_c.len() >= limit {
                return Err(PolyError::BudgetExceeded { limit });
            }
            out_d.extend_from_slice(&prods[i].0);
            out_c.push(acc);
        }
        i = j;
    }
    Ok((out_d, out_c))
}

// --- Monagan–Pearce binary-heap multivariate division ---

pub(crate) enum DivOutcome<T> {
    Exact(T),
    NotDivisible,
    Overflow,
    BudgetExceeded(usize),
}

#[inline]
fn sift_up<K: Copy, F: Fn(K, K) -> Ordering>(heap: &mut [HeapItem<K>], mut i: usize, cmp: &F) {
    if i == 0 {
        return;
    }
    let item = heap[i];
    while i > 0 {
        let parent = (i - 1) / 2;
        if cmp(item.key, heap[parent].key) == Ordering::Greater {
            heap[i] = heap[parent];
            i = parent;
        } else {
            break;
        }
    }
    heap[i] = item;
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn heap_div_packed_small<K: Copy + Eq>(
    f_m: &[K],
    f_c: &[i64],
    g_m: &[K],
    g_c: &[i64],
    exact_only: bool,
    limit: usize,
    div_key: impl Fn(K, K) -> Option<K>,
    add_checked: impl Fn(K, K) -> Option<K>,
    cmp: impl Fn(K, K) -> Ordering,
) -> DivOutcome<(Vec<K>, Vec<i64>, Vec<K>, Vec<i64>)> {
    let nf = f_m.len();
    let ng = g_m.len();
    let g_lt = g_m[0];
    let g_lc = g_c[0] as i128;

    let mut q_m: Vec<K> = Vec::with_capacity(nf.min(256));
    let mut q_c: Vec<i64> = Vec::with_capacity(nf.min(256));
    let mut r_m: Vec<K> = Vec::new();
    let mut r_c: Vec<i64> = Vec::new();

    if ng == 1 {
        for i in 0..nf {
            if let Some(qm) = div_key(f_m[i], g_lt) {
                let fc = f_c[i] as i128;
                if fc % g_lc == 0 {
                    let Ok(qv) = i64::try_from(fc / g_lc) else {
                        return DivOutcome::Overflow;
                    };
                    q_m.push(qm);
                    q_c.push(qv);
                    continue;
                }
            }
            if exact_only {
                return DivOutcome::NotDivisible;
            }
            r_m.push(f_m[i]);
            r_c.push(f_c[i]);
        }
        return DivOutcome::Exact((q_m, q_c, r_m, r_c));
    }

    let mut heap: Vec<HeapItem<K>> = Vec::with_capacity(ng - 1);
    let mut waiting: Vec<usize> = (1..ng).collect();
    let mut f_idx = 0usize;

    loop {
        let cur_m = match (f_idx < nf, heap.first()) {
            (false, None) => break,
            (true, None) => f_m[f_idx],
            (false, Some(h)) => h.key,
            (true, Some(h)) => {
                if cmp(f_m[f_idx], h.key) == Ordering::Less {
                    h.key
                } else {
                    f_m[f_idx]
                }
            }
        };

        let mut acc: i128 = 0;
        if f_idx < nf && f_m[f_idx] == cur_m {
            acc = f_c[f_idx] as i128;
            f_idx += 1;
        }

        while !heap.is_empty() && heap[0].key == cur_m {
            let item = heap[0];
            let prod = (q_c[item.a_idx] as i128) * (g_c[item.b_idx] as i128);
            let Some(next_acc) = acc.checked_sub(prod) else {
                return DivOutcome::Overflow;
            };
            acc = next_acc;

            let next_q = item.a_idx + 1;
            if next_q < q_m.len() {
                let Some(next_k) = add_checked(q_m[next_q], g_m[item.b_idx]) else {
                    return DivOutcome::Overflow;
                };
                heap[0] = HeapItem {
                    key: next_k,
                    a_idx: next_q,
                    b_idx: item.b_idx,
                };
                sift_down(&mut heap, 0, &cmp);
            } else {
                let last = heap.pop().unwrap();
                if !heap.is_empty() {
                    heap[0] = last;
                    sift_down(&mut heap, 0, &cmp);
                }
                waiting.push(item.b_idx);
            }
        }

        if acc == 0 {
            continue;
        }

        if let Some(q_new_m) = div_key(cur_m, g_lt)
            && acc % g_lc == 0
        {
            let Ok(q_new_c) = i64::try_from(acc / g_lc) else {
                return DivOutcome::Overflow;
            };
            if q_c.len().saturating_add(r_c.len()) >= limit {
                return DivOutcome::BudgetExceeded(limit);
            }
            let k = q_m.len();
            q_m.push(q_new_m);
            q_c.push(q_new_c);
            for j in waiting.drain(..) {
                let Some(prod_k) = add_checked(q_new_m, g_m[j]) else {
                    return DivOutcome::Overflow;
                };
                heap.push(HeapItem {
                    key: prod_k,
                    a_idx: k,
                    b_idx: j,
                });
                let last_idx = heap.len() - 1;
                sift_up(&mut heap, last_idx, &cmp);
            }
        } else {
            if exact_only {
                return DivOutcome::NotDivisible;
            }
            let Ok(rv) = i64::try_from(acc) else {
                return DivOutcome::Overflow;
            };
            if q_c.len().saturating_add(r_c.len()) >= limit {
                return DivOutcome::BudgetExceeded(limit);
            }
            r_m.push(cur_m);
            r_c.push(rv);
        }
    }

    DivOutcome::Exact((q_m, q_c, r_m, r_c))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn heap_div_packed_big<K: Copy + Eq>(
    f_m: &[K],
    f_c: &[IBig],
    g_m: &[K],
    g_c: &[IBig],
    exact_only: bool,
    limit: usize,
    div_key: impl Fn(K, K) -> Option<K>,
    add_checked: impl Fn(K, K) -> Option<K>,
    cmp: impl Fn(K, K) -> Ordering,
) -> DivOutcome<(Vec<K>, Vec<IBig>, Vec<K>, Vec<IBig>)> {
    let nf = f_m.len();
    let ng = g_m.len();
    let g_lt = g_m[0];
    let g_lc = &g_c[0];

    let mut q_m: Vec<K> = Vec::new();
    let mut q_c: Vec<IBig> = Vec::new();
    let mut r_m: Vec<K> = Vec::new();
    let mut r_c: Vec<IBig> = Vec::new();

    if ng == 1 {
        for i in 0..nf {
            if let Some(qm) = div_key(f_m[i], g_lt) {
                let (qv, rv) = div_rem_ibig(&f_c[i], g_lc);
                if rv == IBig::ZERO {
                    q_m.push(qm);
                    q_c.push(qv);
                    continue;
                }
            }
            if exact_only {
                return DivOutcome::NotDivisible;
            }
            r_m.push(f_m[i]);
            r_c.push(f_c[i].clone());
        }
        return DivOutcome::Exact((q_m, q_c, r_m, r_c));
    }

    let mut heap: Vec<HeapItem<K>> = Vec::with_capacity(ng - 1);
    let mut waiting: Vec<usize> = (1..ng).collect();
    let mut f_idx = 0usize;

    loop {
        let cur_m = match (f_idx < nf, heap.first()) {
            (false, None) => break,
            (true, None) => f_m[f_idx],
            (false, Some(h)) => h.key,
            (true, Some(h)) => {
                if cmp(f_m[f_idx], h.key) == Ordering::Less {
                    h.key
                } else {
                    f_m[f_idx]
                }
            }
        };

        let mut acc = if f_idx < nf && f_m[f_idx] == cur_m {
            let v = f_c[f_idx].clone();
            f_idx += 1;
            v
        } else {
            IBig::ZERO
        };

        while !heap.is_empty() && heap[0].key == cur_m {
            let item = heap[0];
            acc -= &q_c[item.a_idx] * &g_c[item.b_idx];

            let next_q = item.a_idx + 1;
            if next_q < q_m.len() {
                let Some(next_k) = add_checked(q_m[next_q], g_m[item.b_idx]) else {
                    return DivOutcome::Overflow;
                };
                heap[0] = HeapItem {
                    key: next_k,
                    a_idx: next_q,
                    b_idx: item.b_idx,
                };
                sift_down(&mut heap, 0, &cmp);
            } else {
                let last = heap.pop().unwrap();
                if !heap.is_empty() {
                    heap[0] = last;
                    sift_down(&mut heap, 0, &cmp);
                }
                waiting.push(item.b_idx);
            }
        }

        if acc == IBig::ZERO {
            continue;
        }

        if let Some(q_new_m) = div_key(cur_m, g_lt) {
            let (q_new_c, rem) = div_rem_ibig(&acc, g_lc);
            if rem == IBig::ZERO {
                if q_c.len().saturating_add(r_c.len()) >= limit {
                    return DivOutcome::BudgetExceeded(limit);
                }
                let k = q_m.len();
                q_m.push(q_new_m);
                q_c.push(q_new_c);
                for j in waiting.drain(..) {
                    let Some(prod_k) = add_checked(q_new_m, g_m[j]) else {
                        return DivOutcome::Overflow;
                    };
                    heap.push(HeapItem {
                        key: prod_k,
                        a_idx: k,
                        b_idx: j,
                    });
                    let last_idx = heap.len() - 1;
                    sift_up(&mut heap, last_idx, &cmp);
                }
                continue;
            }
        }

        if exact_only {
            return DivOutcome::NotDivisible;
        }
        if q_c.len().saturating_add(r_c.len()) >= limit {
            return DivOutcome::BudgetExceeded(limit);
        }
        r_m.push(cur_m);
        r_c.push(acc);
    }

    DivOutcome::Exact((q_m, q_c, r_m, r_c))
}

#[derive(Clone)]
struct FlatHeapItem {
    key: Vec<u32>,
    a_idx: usize,
    b_idx: usize,
}

fn sift_down_flat(heap: &mut [FlatHeapItem], mut i: usize, order: MonomialOrder) {
    let n = heap.len();
    loop {
        let left = 2 * i + 1;
        if left >= n {
            break;
        }
        let right = left + 1;
        let best = if right < n && cmp_flat(&heap[right].key, &heap[left].key, order) == Ordering::Greater {
            right
        } else {
            left
        };
        if cmp_flat(&heap[best].key, &heap[i].key, order) == Ordering::Greater {
            heap.swap(i, best);
            i = best;
        } else {
            break;
        }
    }
}

fn sift_up_flat(heap: &mut [FlatHeapItem], mut i: usize, order: MonomialOrder) {
    while i > 0 {
        let parent = (i - 1) / 2;
        if cmp_flat(&heap[i].key, &heap[parent].key, order) == Ordering::Greater {
            heap.swap(i, parent);
            i = parent;
        } else {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn heap_div_flat_big(
    f_d: &[u32],
    f_c: &[IBig],
    g_d: &[u32],
    g_c: &[IBig],
    nvars: usize,
    order: MonomialOrder,
    exact_only: bool,
    limit: usize,
) -> DivOutcome<(Vec<u32>, Vec<IBig>, Vec<u32>, Vec<IBig>)> {
    let nf = f_c.len();
    let ng = g_c.len();
    let g_lt = &g_d[..nvars];
    let g_lc = &g_c[0];

    let mut q_d: Vec<u32> = Vec::new();
    let mut q_c: Vec<IBig> = Vec::new();
    let mut r_d: Vec<u32> = Vec::new();
    let mut r_c: Vec<IBig> = Vec::new();

    let mut heap: Vec<FlatHeapItem> = Vec::with_capacity(ng.saturating_sub(1));
    let mut waiting: Vec<usize> = (1..ng).collect();
    let mut f_idx = 0usize;

    loop {
        let cur_m = match (f_idx < nf, heap.first()) {
            (false, None) => break,
            (true, None) => f_d[f_idx * nvars..(f_idx + 1) * nvars].to_vec(),
            (false, Some(h)) => h.key.clone(),
            (true, Some(h)) => {
                let fs = &f_d[f_idx * nvars..(f_idx + 1) * nvars];
                if cmp_flat(fs, &h.key, order) == Ordering::Less {
                    h.key.clone()
                } else {
                    fs.to_vec()
                }
            }
        };

        let mut acc = if f_idx < nf && &f_d[f_idx * nvars..(f_idx + 1) * nvars] == cur_m.as_slice() {
            let v = f_c[f_idx].clone();
            f_idx += 1;
            v
        } else {
            IBig::ZERO
        };

        while !heap.is_empty() && heap[0].key == cur_m {
            let item_a = heap[0].a_idx;
            let item_b = heap[0].b_idx;
            acc -= &q_c[item_a] * &g_c[item_b];

            let next_q = item_a + 1;
            if next_q < q_c.len() {
                let qs = &q_d[next_q * nvars..(next_q + 1) * nvars];
                let gs = &g_d[item_b * nvars..(item_b + 1) * nvars];
                let key = qs.iter().zip(gs.iter()).map(|(x, y)| x + y).collect();
                heap[0] = FlatHeapItem {
                    key,
                    a_idx: next_q,
                    b_idx: item_b,
                };
                sift_down_flat(&mut heap, 0, order);
            } else {
                let last = heap.pop().unwrap();
                if !heap.is_empty() {
                    heap[0] = last;
                    sift_down_flat(&mut heap, 0, order);
                }
                waiting.push(item_b);
            }
        }

        if acc == IBig::ZERO {
            continue;
        }

        let divisible = cur_m.iter().zip(g_lt.iter()).all(|(a, b)| a >= b);
        if divisible {
            let (q_new_c, rem) = div_rem_ibig(&acc, g_lc);
            if rem == IBig::ZERO {
                if q_c.len().saturating_add(r_c.len()) >= limit {
                    return DivOutcome::BudgetExceeded(limit);
                }
                let q_new_m: Vec<u32> = cur_m.iter().zip(g_lt.iter()).map(|(a, b)| a - b).collect();
                let k = q_c.len();
                q_d.extend_from_slice(&q_new_m);
                q_c.push(q_new_c);
                for j in waiting.drain(..) {
                    let gs = &g_d[j * nvars..(j + 1) * nvars];
                    let key = q_new_m.iter().zip(gs.iter()).map(|(x, y)| x + y).collect();
                    heap.push(FlatHeapItem {
                        key,
                        a_idx: k,
                        b_idx: j,
                    });
                    let last_idx = heap.len() - 1;
                    sift_up_flat(&mut heap, last_idx, order);
                }
                continue;
            }
        }

        if exact_only {
            return DivOutcome::NotDivisible;
        }
        if q_c.len().saturating_add(r_c.len()) >= limit {
            return DivOutcome::BudgetExceeded(limit);
        }
        r_d.extend_from_slice(&cur_m);
        r_c.push(acc);
    }

    DivOutcome::Exact((q_d, q_c, r_d, r_c))
}

#[inline]
fn add_checked_u64_8(a: u64, b: u64) -> Option<u64> {
    let s = a + b;
    if (s & GUARD_U64_8) == 0 { Some(s) } else { None }
}
#[inline]
fn add_checked_u64_16(a: u64, b: u64) -> Option<u64> {
    let s = a + b;
    if (s & GUARD_U64_16) == 0 { Some(s) } else { None }
}
#[inline]
fn add_checked_u128_8(a: u128, b: u128) -> Option<u128> {
    let s = a + b;
    if (s & GUARD_U128_8) == 0 { Some(s) } else { None }
}
#[inline]
fn add_checked_u128_16(a: u128, b: u128) -> Option<u128> {
    let s = a + b;
    if (s & GUARD_U128_16) == 0 { Some(s) } else { None }
}

#[allow(clippy::too_many_arguments)]
fn div_dispatch_small(
    f_m: &MonomialStorage,
    f_c: &[i64],
    g_m: &MonomialStorage,
    g_c: &[i64],
    _nvars: usize,
    order: MonomialOrder,
    exact_only: bool,
    limit: usize,
) -> DivOutcome<(MonomialStorage, Vec<i64>, MonomialStorage, Vec<i64>)> {
    match (f_m, g_m) {
        (MonomialStorage::PackedU64_8(fm), MonomialStorage::PackedU64_8(gm)) => {
            match heap_div_packed_small(
                fm,
                f_c,
                gm,
                g_c,
                exact_only,
                limit,
                div_exact_u64_8,
                add_checked_u64_8,
                |x, y| cmp_u64_8(x, y, order),
            ) {
                DivOutcome::Exact((qm, qc, rm, rc)) => DivOutcome::Exact((
                    MonomialStorage::PackedU64_8(qm),
                    qc,
                    MonomialStorage::PackedU64_8(rm),
                    rc,
                )),
                DivOutcome::NotDivisible => DivOutcome::NotDivisible,
                DivOutcome::Overflow => DivOutcome::Overflow,
                DivOutcome::BudgetExceeded(l) => DivOutcome::BudgetExceeded(l),
            }
        }
        (MonomialStorage::PackedU64_16(fm), MonomialStorage::PackedU64_16(gm)) => {
            match heap_div_packed_small(
                fm,
                f_c,
                gm,
                g_c,
                exact_only,
                limit,
                div_exact_u64_16,
                add_checked_u64_16,
                |x, y| cmp_u64_16(x, y, order),
            ) {
                DivOutcome::Exact((qm, qc, rm, rc)) => DivOutcome::Exact((
                    MonomialStorage::PackedU64_16(qm),
                    qc,
                    MonomialStorage::PackedU64_16(rm),
                    rc,
                )),
                DivOutcome::NotDivisible => DivOutcome::NotDivisible,
                DivOutcome::Overflow => DivOutcome::Overflow,
                DivOutcome::BudgetExceeded(l) => DivOutcome::BudgetExceeded(l),
            }
        }
        (MonomialStorage::PackedU128_8(fm), MonomialStorage::PackedU128_8(gm)) => {
            match heap_div_packed_small(
                fm,
                f_c,
                gm,
                g_c,
                exact_only,
                limit,
                div_exact_u128_8,
                add_checked_u128_8,
                |x, y| cmp_u128_8(x, y, order),
            ) {
                DivOutcome::Exact((qm, qc, rm, rc)) => DivOutcome::Exact((
                    MonomialStorage::PackedU128_8(qm),
                    qc,
                    MonomialStorage::PackedU128_8(rm),
                    rc,
                )),
                DivOutcome::NotDivisible => DivOutcome::NotDivisible,
                DivOutcome::Overflow => DivOutcome::Overflow,
                DivOutcome::BudgetExceeded(l) => DivOutcome::BudgetExceeded(l),
            }
        }
        (MonomialStorage::PackedU128_16(fm), MonomialStorage::PackedU128_16(gm)) => {
            match heap_div_packed_small(
                fm,
                f_c,
                gm,
                g_c,
                exact_only,
                limit,
                div_exact_u128_16,
                add_checked_u128_16,
                |x, y| cmp_u128_16(x, y, order),
            ) {
                DivOutcome::Exact((qm, qc, rm, rc)) => DivOutcome::Exact((
                    MonomialStorage::PackedU128_16(qm),
                    qc,
                    MonomialStorage::PackedU128_16(rm),
                    rc,
                )),
                DivOutcome::NotDivisible => DivOutcome::NotDivisible,
                DivOutcome::Overflow => DivOutcome::Overflow,
                DivOutcome::BudgetExceeded(l) => DivOutcome::BudgetExceeded(l),
            }
        }
        _ => DivOutcome::Overflow,
    }
}

#[allow(clippy::too_many_arguments)]
fn div_dispatch_big(
    f_m: &MonomialStorage,
    f_c: &[IBig],
    g_m: &MonomialStorage,
    g_c: &[IBig],
    nvars: usize,
    order: MonomialOrder,
    exact_only: bool,
    limit: usize,
) -> DivOutcome<(MonomialStorage, Vec<IBig>, MonomialStorage, Vec<IBig>)> {
    match (f_m, g_m) {
        (MonomialStorage::PackedU64_8(fm), MonomialStorage::PackedU64_8(gm)) => {
            match heap_div_packed_big(
                fm,
                f_c,
                gm,
                g_c,
                exact_only,
                limit,
                div_exact_u64_8,
                add_checked_u64_8,
                |x, y| cmp_u64_8(x, y, order),
            ) {
                DivOutcome::Exact((qm, qc, rm, rc)) => DivOutcome::Exact((
                    MonomialStorage::PackedU64_8(qm),
                    qc,
                    MonomialStorage::PackedU64_8(rm),
                    rc,
                )),
                DivOutcome::NotDivisible => DivOutcome::NotDivisible,
                DivOutcome::Overflow => DivOutcome::Overflow,
                DivOutcome::BudgetExceeded(l) => DivOutcome::BudgetExceeded(l),
            }
        }
        (MonomialStorage::PackedU64_16(fm), MonomialStorage::PackedU64_16(gm)) => {
            match heap_div_packed_big(
                fm,
                f_c,
                gm,
                g_c,
                exact_only,
                limit,
                div_exact_u64_16,
                add_checked_u64_16,
                |x, y| cmp_u64_16(x, y, order),
            ) {
                DivOutcome::Exact((qm, qc, rm, rc)) => DivOutcome::Exact((
                    MonomialStorage::PackedU64_16(qm),
                    qc,
                    MonomialStorage::PackedU64_16(rm),
                    rc,
                )),
                DivOutcome::NotDivisible => DivOutcome::NotDivisible,
                DivOutcome::Overflow => DivOutcome::Overflow,
                DivOutcome::BudgetExceeded(l) => DivOutcome::BudgetExceeded(l),
            }
        }
        (MonomialStorage::PackedU128_8(fm), MonomialStorage::PackedU128_8(gm)) => {
            match heap_div_packed_big(
                fm,
                f_c,
                gm,
                g_c,
                exact_only,
                limit,
                div_exact_u128_8,
                add_checked_u128_8,
                |x, y| cmp_u128_8(x, y, order),
            ) {
                DivOutcome::Exact((qm, qc, rm, rc)) => DivOutcome::Exact((
                    MonomialStorage::PackedU128_8(qm),
                    qc,
                    MonomialStorage::PackedU128_8(rm),
                    rc,
                )),
                DivOutcome::NotDivisible => DivOutcome::NotDivisible,
                DivOutcome::Overflow => DivOutcome::Overflow,
                DivOutcome::BudgetExceeded(l) => DivOutcome::BudgetExceeded(l),
            }
        }
        (MonomialStorage::PackedU128_16(fm), MonomialStorage::PackedU128_16(gm)) => {
            match heap_div_packed_big(
                fm,
                f_c,
                gm,
                g_c,
                exact_only,
                limit,
                div_exact_u128_16,
                add_checked_u128_16,
                |x, y| cmp_u128_16(x, y, order),
            ) {
                DivOutcome::Exact((qm, qc, rm, rc)) => DivOutcome::Exact((
                    MonomialStorage::PackedU128_16(qm),
                    qc,
                    MonomialStorage::PackedU128_16(rm),
                    rc,
                )),
                DivOutcome::NotDivisible => DivOutcome::NotDivisible,
                DivOutcome::Overflow => DivOutcome::Overflow,
                DivOutcome::BudgetExceeded(l) => DivOutcome::BudgetExceeded(l),
            }
        }
        (
            MonomialStorage::Flat { data: fd, .. },
            MonomialStorage::Flat { data: gd, .. },
        ) => match heap_div_flat_big(fd, f_c, gd, g_c, nvars, order, exact_only, limit) {
            DivOutcome::Exact((qd, qc, rd, rc)) => DivOutcome::Exact((
                MonomialStorage::Flat { stride: nvars, data: qd },
                qc,
                MonomialStorage::Flat { stride: nvars, data: rd },
                rc,
            )),
            DivOutcome::NotDivisible => DivOutcome::NotDivisible,
            DivOutcome::Overflow => DivOutcome::Overflow,
            DivOutcome::BudgetExceeded(l) => DivOutcome::BudgetExceeded(l),
        },
        _ => unreachable!(),
    }
}
