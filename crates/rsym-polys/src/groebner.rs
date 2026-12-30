//! Reduced Gröbner basis engine and multivariate normal-form `reduced(f, G)`.
//!
//! Architecture (Phase 2C):
//! - Monomorphized bit-packed monomials (`M64`, `M128`) with automatic widening to `MFlat`
//!   supporting `Lex`, `Grlex`, and `Grevlex`.
//! - Primitive integer (`ZZ`) Buchberger loop using `FastInt` (`i64` fast-path + `Box<IBig>`).
//! - Ascending-order `GeobucketZZ` / `GeobucketQQ` accumulator for fast normal-form reduction.
//! - Full Gebauer–Möller `UPDATE` criteria (M, F, E/Product, B/Chain) + Sugar pair selection.
//! - Final minimalization and full tail autoreduction returning the unique monic `QQ` basis.
//! - Configurable DoS budget (`max_steps`, `max_basis`, `max_coeff_bits`) returning `PolyError::BudgetExceeded`.

use std::cmp::Ordering;

use dashu_int::ops::{BitTest, Gcd};
use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;
use rsym_core::{Arena, ExprId};

use crate::bridge::{expr_to_poly_qq, poly_qq_to_expr};
use crate::error::PolyError;
use crate::monomial::{
    GUARD_U64_8, GUARD_U128_8, MonomialOrder, choose_packing, cmp_flat,
    cmp_u64_8, cmp_u128_8, div_exact_u64_8, div_exact_u128_8, pack_u64_8, pack_u128_8,
    unpack_u64_8, unpack_u128_8,
};
use crate::multi::rational::collect_poly_gens;
use crate::poly_qq::PolyQQ;
use crate::poly_zz::PolyZZ;

pub const DEFAULT_GROEBNER_MAX_STEPS: usize = 50_000;
pub const DEFAULT_GROEBNER_MAX_BASIS: usize = 2_000;
pub const DEFAULT_GROEBNER_MAX_COEFF_BITS: usize = 65_536;

/// Configuration bounds for Buchberger Gröbner basis computation.
#[derive(Copy, Clone, Debug)]
pub struct GroebnerConfig {
    pub max_steps: usize,
    pub max_basis: usize,
    pub max_coeff_bits: usize,
}

impl Default for GroebnerConfig {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_GROEBNER_MAX_STEPS,
            max_basis: DEFAULT_GROEBNER_MAX_BASIS,
            max_coeff_bits: DEFAULT_GROEBNER_MAX_COEFF_BITS,
        }
    }
}

enum GbInternalError {
    Overflow,
    Fatal(PolyError),
}

// ---------------------------------------------------------------------------
// FastInt: compact `i64` fast-path with automatic `Box<IBig>` promotion
// ---------------------------------------------------------------------------

#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
fn gcd_ubig(a: UBig, b: UBig) -> UBig {
    if a == UBig::ZERO {
        b
    } else if b == UBig::ZERO {
        a
    } else {
        a.gcd(b)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum FastInt {
    Small(i64),
    Big(Box<IBig>),
}

impl FastInt {
    #[inline]
    fn one() -> Self {
        FastInt::Small(1)
    }

    fn from_ibig(v: IBig) -> Self {
        match i64::try_from(&v) {
            Ok(s) => FastInt::Small(s),
            Err(_) => FastInt::Big(Box::new(v)),
        }
    }

    fn to_ibig(&self) -> IBig {
        match self {
            FastInt::Small(v) => IBig::from(*v),
            FastInt::Big(b) => (**b).clone(),
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        match self {
            FastInt::Small(v) => *v == 0,
            FastInt::Big(b) => **b == IBig::ZERO,
        }
    }

    #[inline]
    fn is_one(&self) -> bool {
        match self {
            FastInt::Small(v) => *v == 1,
            FastInt::Big(b) => **b == IBig::ONE,
        }
    }

    #[inline]
    fn is_neg(&self) -> bool {
        match self {
            FastInt::Small(v) => *v < 0,
            FastInt::Big(b) => **b < IBig::ZERO,
        }
    }

    #[inline]
    fn bit_len(&self) -> usize {
        match self {
            FastInt::Small(v) => 64 - ((*v as i128).unsigned_abs().leading_zeros().saturating_sub(64) as usize),
            FastInt::Big(b) => b.bit_len(),
        }
    }

    #[inline]
    fn lc_tier(&self) -> usize {
        match self {
            FastInt::Small(1) => 0,
            FastInt::Small(v) => 1 + ((64 - v.unsigned_abs().leading_zeros()) as usize) / 16,
            FastInt::Big(b) => 6 + b.bit_len(),
        }
    }

    fn neg_assign(&mut self) {
        match self {
            FastInt::Small(v) => {
                if let Some(nv) = v.checked_neg() {
                    *v = nv;
                } else {
                    *self = FastInt::Big(Box::new(-IBig::from(*v)));
                }
            }
            FastInt::Big(b) => {
                let inner = std::mem::take(&mut **b);
                **b = -inner;
                if let Ok(s) = i64::try_from(&**b) {
                    *self = FastInt::Small(s);
                }
            }
        }
    }

    fn abs_ubig(&self) -> UBig {
        match self {
            FastInt::Small(v) => UBig::from((*v as i128).unsigned_abs()),
            FastInt::Big(b) => {
                if **b < IBig::ZERO {
                    let neg = -(**b).clone();
                    UBig::try_from(neg).unwrap()
                } else {
                    UBig::try_from((**b).clone()).unwrap()
                }
            }
        }
    }

    fn gcd_ubig(&self, other: &FastInt) -> UBig {
        match (self, other) {
            (FastInt::Small(a), FastInt::Small(b)) => {
                let g = gcd_u128((*a as i128).unsigned_abs(), (*b as i128).unsigned_abs());
                UBig::from(g)
            }
            _ => gcd_ubig(self.abs_ubig(), other.abs_ubig()),
        }
    }

    fn mul_val(&self, rhs: &FastInt) -> FastInt {
        match (self, rhs) {
            (FastInt::Small(a), FastInt::Small(b)) => {
                if let Some(p) = a.checked_mul(*b) {
                    FastInt::Small(p)
                } else {
                    let p = (*a as i128) * (*b as i128);
                    FastInt::from_ibig(IBig::from(p))
                }
            }
            _ => FastInt::from_ibig(self.to_ibig() * rhs.to_ibig()),
        }
    }

    fn mul_assign(&mut self, rhs: &FastInt) {
        if rhs.is_one() {
            return;
        }
        if let FastInt::Small(b) = rhs
            && *b == 0
        {
            *self = FastInt::Small(0);
            return;
        }
        match (&*self, rhs) {
            (FastInt::Small(a), FastInt::Small(b)) => {
                if let Some(p) = a.checked_mul(*b) {
                    *self = FastInt::Small(p);
                } else {
                    let p = (*a as i128) * (*b as i128);
                    *self = FastInt::from_ibig(IBig::from(p));
                }
            }
            _ => {
                let prod = self.to_ibig() * rhs.to_ibig();
                *self = FastInt::from_ibig(prod);
            }
        }
    }

    fn div_exact_ubig(&mut self, d: &UBig) {
        if d == &UBig::ONE {
            return;
        }
        if let FastInt::Small(a) = self
            && let Ok(ds) = u64::try_from(d)
        {
            let q = (*a as i128) / (ds as i128);
            if let Ok(qs) = i64::try_from(q) {
                *a = qs;
                return;
            }
            *self = FastInt::Big(Box::new(IBig::from(q)));
            return;
        }
        let q = self.to_ibig() / IBig::from(d.clone());
        *self = FastInt::from_ibig(q);
    }
}

#[inline]
fn fast_add_assign(lhs: &mut FastInt, rhs: &FastInt) {
    match (&mut *lhs, rhs) {
        (FastInt::Small(a), FastInt::Small(b)) => {
            if let Some(s) = a.checked_add(*b) {
                *a = s;
            } else {
                let s = (*a as i128) + (*b as i128);
                *lhs = FastInt::Big(Box::new(IBig::from(s)));
            }
        }
        (FastInt::Big(a), FastInt::Small(b)) => {
            **a += IBig::from(*b);
            if let Ok(s) = i64::try_from(&**a) {
                *lhs = FastInt::Small(s);
            }
        }
        (FastInt::Small(a), FastInt::Big(b)) => {
            let s = IBig::from(*a) + &**b;
            *lhs = FastInt::from_ibig(s);
        }
        (FastInt::Big(a), FastInt::Big(b)) => {
            **a += &**b;
            if let Ok(s) = i64::try_from(&**a) {
                *lhs = FastInt::Small(s);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// GbMonom: monomorphized monomial arithmetic for M64, M128, MFlat
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
struct GbCtx {
    nvars: usize,
    order: MonomialOrder,
}

trait GbMonom: Clone + Eq {
    fn one(ctx: GbCtx) -> Self;
    fn is_one(&self, ctx: GbCtx) -> bool;
    fn total_deg(&self, ctx: GbCtx) -> u32;
    fn cmp_order(&self, other: &Self, ctx: GbCtx) -> Ordering;
    fn mul(&self, other: &Self, ctx: GbCtx) -> Option<Self>;
    fn div_exact(&self, divisor: &Self, ctx: GbCtx) -> Option<Self>;
    fn divides(&self, target: &Self, ctx: GbCtx) -> bool;
    fn lcm(&self, other: &Self, ctx: GbCtx) -> Option<Self>;
    fn disjoint(&self, other: &Self, ctx: GbCtx) -> bool;
    fn pack_from_exps(exps: &[u32], ctx: GbCtx) -> Option<Self>;
    fn unpack_into(&self, ctx: GbCtx, out: &mut [u32]);
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct M64(u64);

impl GbMonom for M64 {
    #[inline]
    fn one(_ctx: GbCtx) -> Self {
        M64(0)
    }

    #[inline]
    fn is_one(&self, _ctx: GbCtx) -> bool {
        self.0 == 0
    }

    #[inline]
    fn total_deg(&self, ctx: GbCtx) -> u32 {
        if ctx.order != MonomialOrder::Lex {
            (self.0 >> 56) as u32
        } else {
            let mut sum = 0u32;
            for i in 0..ctx.nvars {
                sum += ((self.0 >> ((7 - i) * 8)) & 0x7F) as u32;
            }
            sum
        }
    }

    #[inline]
    fn cmp_order(&self, other: &Self, ctx: GbCtx) -> Ordering {
        cmp_u64_8(self.0, other.0, ctx.order)
    }

    #[inline]
    fn mul(&self, other: &Self, _ctx: GbCtx) -> Option<Self> {
        let s = self.0.wrapping_add(other.0);
        ((s & GUARD_U64_8) == 0).then_some(M64(s))
    }

    #[inline]
    fn div_exact(&self, divisor: &Self, _ctx: GbCtx) -> Option<Self> {
        div_exact_u64_8(self.0, divisor.0).map(M64)
    }

    #[inline]
    fn divides(&self, target: &Self, _ctx: GbCtx) -> bool {
        div_exact_u64_8(target.0, self.0).is_some()
    }

    #[inline]
    fn lcm(&self, other: &Self, ctx: GbCtx) -> Option<Self> {
        let start_byte = if ctx.order == MonomialOrder::Lex { 7 } else { 6 };
        let mut out = 0u64;
        let mut total = 0u32;
        for i in 0..ctx.nvars {
            let sh = (start_byte - i) * 8;
            let a = ((self.0 >> sh) & 0x7F) as u32;
            let b = ((other.0 >> sh) & 0x7F) as u32;
            let m = a.max(b);
            total += m;
            out |= (m as u64) << sh;
        }
        if ctx.order != MonomialOrder::Lex {
            if total > 127 {
                return None;
            }
            out |= (total as u64) << 56;
        }
        Some(M64(out))
    }

    #[inline]
    fn disjoint(&self, other: &Self, ctx: GbCtx) -> bool {
        let start_byte = if ctx.order == MonomialOrder::Lex { 7 } else { 6 };
        for i in 0..ctx.nvars {
            let sh = (start_byte - i) * 8;
            if ((self.0 >> sh) & 0x7F) != 0 && ((other.0 >> sh) & 0x7F) != 0 {
                return false;
            }
        }
        true
    }

    fn pack_from_exps(exps: &[u32], ctx: GbCtx) -> Option<Self> {
        let lanes = if ctx.order == MonomialOrder::Lex {
            ctx.nvars
        } else {
            ctx.nvars + 1
        };
        if lanes > 8 {
            return None;
        }
        let total: u64 = exps.iter().map(|&e| e as u64).sum();
        if total > 127 {
            return None;
        }
        Some(M64(pack_u64_8(exps, ctx.order)))
    }

    fn unpack_into(&self, ctx: GbCtx, out: &mut [u32]) {
        unpack_u64_8(self.0, ctx.nvars, ctx.order, out);
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct M128(u128);

impl GbMonom for M128 {
    #[inline]
    fn one(_ctx: GbCtx) -> Self {
        M128(0)
    }

    #[inline]
    fn is_one(&self, _ctx: GbCtx) -> bool {
        self.0 == 0
    }

    #[inline]
    fn total_deg(&self, ctx: GbCtx) -> u32 {
        if ctx.order != MonomialOrder::Lex {
            (self.0 >> 120) as u32
        } else {
            let mut sum = 0u32;
            for i in 0..ctx.nvars {
                sum += ((self.0 >> ((15 - i) * 8)) & 0x7F) as u32;
            }
            sum
        }
    }

    #[inline]
    fn cmp_order(&self, other: &Self, ctx: GbCtx) -> Ordering {
        cmp_u128_8(self.0, other.0, ctx.order)
    }

    #[inline]
    fn mul(&self, other: &Self, _ctx: GbCtx) -> Option<Self> {
        let s = self.0.wrapping_add(other.0);
        ((s & GUARD_U128_8) == 0).then_some(M128(s))
    }

    #[inline]
    fn div_exact(&self, divisor: &Self, _ctx: GbCtx) -> Option<Self> {
        div_exact_u128_8(self.0, divisor.0).map(M128)
    }

    #[inline]
    fn divides(&self, target: &Self, _ctx: GbCtx) -> bool {
        div_exact_u128_8(target.0, self.0).is_some()
    }

    #[inline]
    fn lcm(&self, other: &Self, ctx: GbCtx) -> Option<Self> {
        let start_byte = if ctx.order == MonomialOrder::Lex { 15 } else { 14 };
        let mut out = 0u128;
        let mut total = 0u32;
        for i in 0..ctx.nvars {
            let sh = (start_byte - i) * 8;
            let a = ((self.0 >> sh) & 0x7F) as u32;
            let b = ((other.0 >> sh) & 0x7F) as u32;
            let m = a.max(b);
            total += m;
            out |= (m as u128) << sh;
        }
        if ctx.order != MonomialOrder::Lex {
            if total > 127 {
                return None;
            }
            out |= (total as u128) << 120;
        }
        Some(M128(out))
    }

    #[inline]
    fn disjoint(&self, other: &Self, ctx: GbCtx) -> bool {
        let start_byte = if ctx.order == MonomialOrder::Lex { 15 } else { 14 };
        for i in 0..ctx.nvars {
            let sh = (start_byte - i) * 8;
            if ((self.0 >> sh) & 0x7F) != 0 && ((other.0 >> sh) & 0x7F) != 0 {
                return false;
            }
        }
        true
    }

    fn pack_from_exps(exps: &[u32], ctx: GbCtx) -> Option<Self> {
        let lanes = if ctx.order == MonomialOrder::Lex {
            ctx.nvars
        } else {
            ctx.nvars + 1
        };
        if lanes > 16 {
            return None;
        }
        let total: u64 = exps.iter().map(|&e| e as u64).sum();
        if total > 127 {
            return None;
        }
        Some(M128(pack_u128_8(exps, ctx.order)))
    }

    fn unpack_into(&self, ctx: GbCtx, out: &mut [u32]) {
        unpack_u128_8(self.0, ctx.nvars, ctx.order, out);
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct MFlat(Vec<u32>);

impl GbMonom for MFlat {
    fn one(ctx: GbCtx) -> Self {
        MFlat(vec![0u32; ctx.nvars])
    }

    fn is_one(&self, _ctx: GbCtx) -> bool {
        self.0.iter().all(|&e| e == 0)
    }

    fn total_deg(&self, _ctx: GbCtx) -> u32 {
        self.0.iter().copied().fold(0u32, u32::saturating_add)
    }

    fn cmp_order(&self, other: &Self, ctx: GbCtx) -> Ordering {
        cmp_flat(&self.0, &other.0, ctx.order)
    }

    fn mul(&self, other: &Self, _ctx: GbCtx) -> Option<Self> {
        let mut out = Vec::with_capacity(self.0.len());
        for (&a, &b) in self.0.iter().zip(other.0.iter()) {
            out.push(a.checked_add(b)?);
        }
        Some(MFlat(out))
    }

    fn div_exact(&self, divisor: &Self, _ctx: GbCtx) -> Option<Self> {
        let mut out = Vec::with_capacity(self.0.len());
        for (&a, &b) in self.0.iter().zip(divisor.0.iter()) {
            if a < b {
                return None;
            }
            out.push(a - b);
        }
        Some(MFlat(out))
    }

    fn divides(&self, target: &Self, _ctx: GbCtx) -> bool {
        self.0.iter().zip(target.0.iter()).all(|(&d, &t)| t >= d)
    }

    fn lcm(&self, other: &Self, _ctx: GbCtx) -> Option<Self> {
        Some(MFlat(
            self.0
                .iter()
                .zip(other.0.iter())
                .map(|(&a, &b)| a.max(b))
                .collect(),
        ))
    }

    fn disjoint(&self, other: &Self, _ctx: GbCtx) -> bool {
        self.0
            .iter()
            .zip(other.0.iter())
            .all(|(&a, &b)| a == 0 || b == 0)
    }

    fn pack_from_exps(exps: &[u32], _ctx: GbCtx) -> Option<Self> {
        Some(MFlat(exps.to_vec()))
    }

    fn unpack_into(&self, _ctx: GbCtx, out: &mut [u32]) {
        out[..self.0.len()].copy_from_slice(&self.0);
    }
}

// ---------------------------------------------------------------------------
// Primitive ascending-order GbPoly<M> and GeobucketZZ<M>
// ---------------------------------------------------------------------------

/// Sparse primitive polynomial over `ZZ` stored in strictly **ascending** monomial order
/// (`terms.last()` is the leading term `(LM, LC)` with `LC > 0`).
#[derive(Clone, Debug)]
struct GbPoly<M: GbMonom> {
    terms: Vec<(M, FastInt)>,
}

impl<M: GbMonom> GbPoly<M> {
    #[inline]
    fn len(&self) -> usize {
        self.terms.len()
    }

    #[inline]
    fn lm(&self) -> &M {
        &self.terms.last().unwrap().0
    }

    #[inline]
    fn lc(&self) -> &FastInt {
        &self.terms.last().unwrap().1
    }

    fn normalize_primitive(&mut self) {
        if self.terms.is_empty() {
            return;
        }
        let mut g = self.terms[0].1.abs_ubig();
        if g != UBig::ONE {
            for (_, c) in &self.terms[1..] {
                g = gcd_ubig(g, c.abs_ubig());
                if g == UBig::ONE {
                    break;
                }
            }
            if g > UBig::ONE {
                for (_, c) in &mut self.terms {
                    c.div_exact_ubig(&g);
                }
            }
        }
        if self.terms.last().unwrap().1.is_neg() {
            for (_, c) in &mut self.terms {
                c.neg_assign();
            }
        }
    }

    fn from_poly_qq(p: &PolyQQ, ctx: GbCtx) -> Result<Option<Self>, GbInternalError> {
        if p.is_zero() {
            return Ok(None);
        }
        let n = p.len();
        let mut exps = vec![0u32; ctx.nvars];
        let mut terms = Vec::with_capacity(n);
        // `PolyZZ` is strictly descending -> iterate in reverse for ascending order!
        for i in (0..n).rev() {
            p.num.monoms.unpack_into(i, ctx.nvars, ctx.order, &mut exps);
            let m = M::pack_from_exps(&exps, ctx).ok_or(GbInternalError::Overflow)?;
            let c = FastInt::from_ibig(p.num.coeffs.get_ibig(i));
            if !c.is_zero() {
                terms.push((m, c));
            }
        }
        if terms.is_empty() {
            return Ok(None);
        }
        let mut out = GbPoly { terms };
        out.normalize_primitive();
        Ok(Some(out))
    }

    fn to_monic_asc_qq(&self) -> Vec<(M, RBig)> {
        let lc_abs = self.lc().abs_ubig();
        self.terms
            .iter()
            .map(|(m, c)| (m.clone(), RBig::from_parts(c.to_ibig(), lc_abs.clone())))
            .collect()
    }
}

#[inline]
fn bucket_cap(i: usize) -> usize {
    let shift = 2 * i;
    if shift >= usize::BITS as usize - 2 {
        usize::MAX
    } else {
        4usize << shift
    }
}

/// Ascending-order integer geobucket accumulator (`buckets[i]` holds up to `4 * 4^i` terms).
struct GeobucketZZ<M: GbMonom> {
    buckets: Vec<Vec<(M, FastInt)>>,
    term_buf: Vec<(M, FastInt)>,
    scratch: Vec<(M, FastInt)>,
}

impl<M: GbMonom> GeobucketZZ<M> {
    fn new() -> Self {
        Self {
            buckets: Vec::with_capacity(8),
            term_buf: Vec::with_capacity(32),
            scratch: Vec::with_capacity(64),
        }
    }

    fn clear(&mut self) {
        for b in &mut self.buckets {
            b.clear();
        }
    }

    fn add_scaled_poly(
        &mut self,
        g: &GbPoly<M>,
        q_m: &M,
        scale: &FastInt,
        skip_lead: bool,
        ctx: GbCtx,
    ) -> Result<(), GbInternalError> {
        if scale.is_zero() {
            return Ok(());
        }
        let end = if skip_lead {
            g.terms.len().saturating_sub(1)
        } else {
            g.terms.len()
        };
        if end == 0 {
            return Ok(());
        }

        self.term_buf.clear();
        self.term_buf.reserve(end);
        let q_is_one = q_m.is_one(ctx);
        let scale_is_one = scale.is_one();
        let scale_is_neg1 = matches!(scale, FastInt::Small(-1));
        for (m, c) in &g.terms[..end] {
            let nm = if q_is_one {
                m.clone()
            } else {
                m.mul(q_m, ctx).ok_or(GbInternalError::Overflow)?
            };
            let nc = if scale_is_one {
                c.clone()
            } else if scale_is_neg1 {
                let mut v = c.clone();
                v.neg_assign();
                v
            } else {
                c.mul_val(scale)
            };
            self.term_buf.push((nm, nc));
        }
        self.merge_term_buf(ctx);
        Ok(())
    }

    fn merge_term_buf(&mut self, ctx: GbCtx) {
        let len = self.term_buf.len();
        if len == 0 {
            return;
        }
        let mut idx = 0usize;
        while len > bucket_cap(idx) {
            idx += 1;
        }
        while self.buckets.len() <= idx {
            self.buckets.push(Vec::new());
        }
        if self.buckets[idx].is_empty() {
            std::mem::swap(&mut self.buckets[idx], &mut self.term_buf);
            return;
        }
        Self::merge_into(&mut self.buckets[idx], &mut self.term_buf, &mut self.scratch, ctx);

        // Cascade upward when bucket exceeds its capacity.
        while self.buckets[idx].len() > bucket_cap(idx) {
            let mut carry = std::mem::take(&mut self.buckets[idx]);
            idx += 1;
            while self.buckets.len() <= idx {
                self.buckets.push(Vec::new());
            }
            if self.buckets[idx].is_empty() {
                self.buckets[idx] = carry;
                break;
            }
            Self::merge_into(&mut self.buckets[idx], &mut carry, &mut self.scratch, ctx);
        }
    }

    fn merge_into(
        dst: &mut Vec<(M, FastInt)>,
        src: &mut Vec<(M, FastInt)>,
        scratch: &mut Vec<(M, FastInt)>,
        ctx: GbCtx,
    ) {
        scratch.clear();
        scratch.reserve(dst.len() + src.len());
        let mut di = dst.drain(..).peekable();
        let mut si = src.drain(..).peekable();

        loop {
            match (di.peek(), si.peek()) {
                (None, None) => break,
                (Some(_), None) => {
                    scratch.extend(&mut di);
                    break;
                }
                (None, Some(_)) => {
                    scratch.extend(&mut si);
                    break;
                }
                (Some(a), Some(b)) => match a.0.cmp_order(&b.0, ctx) {
                    Ordering::Less => scratch.push(di.next().unwrap()),
                    Ordering::Greater => scratch.push(si.next().unwrap()),
                    Ordering::Equal => {
                        let (m, mut c) = di.next().unwrap();
                        let (_, bc) = si.next().unwrap();
                        fast_add_assign(&mut c, &bc);
                        if !c.is_zero() {
                            scratch.push((m, c));
                        }
                    }
                },
            }
        }
        drop(di);
        drop(si);
        std::mem::swap(dst, scratch);
    }

    fn scale_all(&mut self, alpha: &FastInt) {
        if alpha.is_one() {
            return;
        }
        for b in &mut self.buckets {
            for (_, c) in b.iter_mut() {
                c.mul_assign(alpha);
            }
        }
    }

    fn pop_leading_term(&mut self, ctx: GbCtx) -> Option<(M, FastInt)> {
        loop {
            let mut best_b: Option<usize> = None;
            for (bi, b) in self.buckets.iter().enumerate() {
                if let Some((m, _)) = b.last() {
                    best_b = match best_b {
                        None => Some(bi),
                        Some(prev) => {
                            let pm = &self.buckets[prev].last().unwrap().0;
                            if m.cmp_order(pm, ctx) == Ordering::Greater {
                                Some(bi)
                            } else {
                                Some(prev)
                            }
                        }
                    };
                }
            }
            let bi = best_b?;
            let (lead_m, mut acc) = self.buckets[bi].pop().unwrap();
            for b in self.buckets.iter_mut() {
                if let Some((m, _)) = b.last()
                    && m == &lead_m
                {
                    let (_, c) = b.pop().unwrap();
                    fast_add_assign(&mut acc, &c);
                }
            }
            if !acc.is_zero() {
                return Some((lead_m, acc));
            }
        }
    }

    fn strip_content_buckets(&mut self) {
        let mut g = UBig::ZERO;
        for b in &self.buckets {
            for (_, c) in b.iter() {
                g = if g == UBig::ZERO {
                    c.abs_ubig()
                } else {
                    gcd_ubig(g, c.abs_ubig())
                };
                if g == UBig::ONE {
                    return;
                }
            }
        }
        if g <= UBig::ONE {
            return;
        }
        for b in &mut self.buckets {
            for (_, c) in b.iter_mut() {
                c.div_exact_ubig(&g);
            }
        }
    }

    fn drain_into_sorted(&mut self, lead: (M, FastInt), ctx: GbCtx) -> Vec<(M, FastInt)> {
        let mut desc = vec![lead];
        while let Some(term) = self.pop_leading_term(ctx) {
            desc.push(term);
        }
        desc.reverse();
        desc
    }
}

#[inline]
fn check_coeff_bits(c: &FastInt, max_bits: usize) -> Result<(), GbInternalError> {
    if c.bit_len() > max_bits {
        return Err(GbInternalError::Fatal(PolyError::BudgetExceeded {
            limit: max_bits,
        }));
    }
    Ok(())
}

#[inline]
fn check_rbig_bits(r: &RBig, max_bits: usize) -> Result<(), GbInternalError> {
    if r.numerator().bit_len() > max_bits || r.denominator().bit_len() > max_bits {
        return Err(GbInternalError::Fatal(PolyError::BudgetExceeded {
            limit: max_bits,
        }));
    }
    Ok(())
}

/// **Head-only** integer reduction modulo `basis[active]`: avoids tail `alpha`-scaling swell
/// during the primitive `ZZ` Buchberger loop. Full tail autoreduction runs once in monic `QQ`.
#[allow(clippy::too_many_arguments)]
fn reduce_head_zz<M: GbMonom>(
    gb: &mut GeobucketZZ<M>,
    basis: &[GbPoly<M>],
    active: &[usize],
    sugar: &mut u32,
    sugars: &[u32],
    ctx: GbCtx,
    remaining_steps: &mut usize,
    limit: usize,
    max_coeff_bits: usize,
) -> Result<Option<GbPoly<M>>, GbInternalError> {
    let mut non_unit_scales = 0u32;

    while let Some((m, a)) = gb.pop_leading_term(ctx) {
        check_coeff_bits(&a, max_coeff_bits)?;
        // Prefer smallest `lc_tier` (unit lc first!), then shortest polynomial.
        let mut best_k: Option<(usize, (usize, usize))> = None;
        for &k in active {
            let g = &basis[k];
            if g.lm().divides(&m, ctx) {
                let key = (g.lc().lc_tier(), g.len());
                if best_k.is_none_or(|(_, bk)| key < bk) {
                    best_k = Some((k, key));
                }
            }
        }

        if let Some((k, _)) = best_k {
            if *remaining_steps == 0 {
                return Err(GbInternalError::Fatal(PolyError::BudgetExceeded { limit }));
            }
            *remaining_steps -= 1;

            let g = &basis[k];
            let q_m = m.div_exact(g.lm(), ctx).unwrap();
            let q_deg = q_m.total_deg(ctx);
            *sugar = (*sugar).max(sugars[k].saturating_add(q_deg));

            let b = g.lc();
            let d = a.gcd_ubig(b);
            let mut alpha = b.clone();
            alpha.div_exact_ubig(&d);
            let mut beta = a;
            beta.div_exact_ubig(&d);
            beta.neg_assign();

            let alpha_big = matches!(alpha, FastInt::Big(_));
            if !alpha.is_one() {
                gb.scale_all(&alpha);
                non_unit_scales += 1;
            }
            gb.add_scaled_poly(g, &q_m, &beta, true, ctx)?;
            if !alpha.is_one() && (alpha_big || non_unit_scales >= 4) {
                gb.strip_content_buckets();
                non_unit_scales = 0;
            }
        } else {
            // Head is irreducible: stop immediately without tail-scaling!
            let terms = gb.drain_into_sorted((m, a), ctx);
            let mut out = GbPoly { terms };
            out.normalize_primitive();
            for (_, c) in &out.terms {
                check_coeff_bits(c, max_coeff_bits)?;
            }
            return Ok(Some(out));
        }
    }

    Ok(None)
}

// ---------------------------------------------------------------------------
// Gebauer–Möller `UPDATE` + Buchberger main loop (Sugar strategy)
// ---------------------------------------------------------------------------

struct CritPair<M: GbMonom> {
    i: usize,
    j: usize,
    lcm: M,
    lcm_deg: u32,
    sugar: u32,
}

fn gm_update<M: GbMonom>(
    basis: &[GbPoly<M>],
    sugars: &[u32],
    active: &mut Vec<usize>,
    pairs: &mut Vec<CritPair<M>>,
    t: usize,
    ctx: GbCtx,
) -> Result<(), GbInternalError> {
    let lm_t = basis[t].lm();
    let deg_t = lm_t.total_deg(ctx);
    let sugar_t = sugars[t];

    // 1. Build C = {(i, t) : i in active}
    let mut c_pairs: Vec<(usize, M, u32, u32, bool)> = Vec::with_capacity(active.len());
    for &i in active.iter() {
        let lm_i = basis[i].lm();
        let lcm_it = lm_i.lcm(lm_t, ctx).ok_or(GbInternalError::Overflow)?;
        let lcm_deg = lcm_it.total_deg(ctx);
        let deg_i = lm_i.total_deg(ctx);
        let sugar = sugars[i]
            .saturating_add(lcm_deg - deg_i)
            .max(sugar_t.saturating_add(lcm_deg - deg_t));
        let disjoint = lm_i.disjoint(lm_t, ctx);
        c_pairs.push((i, lcm_it, lcm_deg, sugar, disjoint));
    }

    // 2. Sort C by `(lcm_deg, lcm_order_asc, !disjoint, i)` so disjoint pairs subsume on ties.
    c_pairs.sort_by(|a, b| {
        a.2.cmp(&b.2)
            .then_with(|| a.1.cmp_order(&b.1, ctx))
            .then_with(|| (!a.4).cmp(&(!b.4)))
            .then_with(|| a.0.cmp(&b.0))
    });

    // 3. Criteria M + F: keep first minimal LCMs.
    let mut d_pairs: Vec<(usize, M, u32, u32, bool)> = Vec::with_capacity(c_pairs.len());
    for cand in c_pairs {
        if !d_pairs.iter().any(|kept| kept.1.divides(&cand.1, ctx)) {
            d_pairs.push(cand);
        }
    }

    // 4. Criterion E (Product): drop disjoint pairs.
    let e_pairs = d_pairs
        .into_iter()
        .filter(|(_, _, _, _, disjoint)| !*disjoint)
        .map(|(i, lcm, lcm_deg, sugar, _)| CritPair {
            i,
            j: t,
            lcm,
            lcm_deg,
            sugar,
        });

    // 5. Criterion B (Chain): remove existing pairs subsumed by `t`.
    pairs.retain(|p| {
        if !lm_t.divides(&p.lcm, ctx) {
            return true;
        }
        let l_it = basis[p.i].lm().lcm(lm_t, ctx);
        let l_jt = basis[p.j].lm().lcm(lm_t, ctx);
        matches!(l_it, Some(ref x) if x == &p.lcm) || matches!(l_jt, Some(ref x) if x == &p.lcm)
    });

    // 6. Append surviving new pairs.
    pairs.extend(e_pairs);

    // 7. Prune redundant leading monomials from `active` and push `t`.
    active.retain(|&i| !lm_t.divides(basis[i].lm(), ctx));
    active.push(t);
    Ok(())
}

fn groebner_impl<M: GbMonom>(
    polys: &[PolyQQ],
    ctx: GbCtx,
    config: GroebnerConfig,
) -> Result<Vec<PolyQQ>, GbInternalError> {
    let mut inputs: Vec<GbPoly<M>> = Vec::with_capacity(polys.len());
    for p in polys {
        if let Some(gp) = GbPoly::from_poly_qq(p, ctx)? {
            for (_, c) in &gp.terms {
                check_coeff_bits(c, config.max_coeff_bits)?;
            }
            inputs.push(gp);
        }
    }
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    inputs.sort_by(|a, b| {
        a.lm()
            .total_deg(ctx)
            .cmp(&b.lm().total_deg(ctx))
            .then_with(|| a.lm().cmp_order(b.lm(), ctx))
            .then_with(|| a.len().cmp(&b.len()))
    });

    let mut basis: Vec<GbPoly<M>> = Vec::new();
    let mut sugars: Vec<u32> = Vec::new();
    let mut active: Vec<usize> = Vec::new();
    let mut pairs: Vec<CritPair<M>> = Vec::new();
    let mut gb = GeobucketZZ::<M>::new();
    let mut remaining_steps = config.max_steps.saturating_mul(16).max(1);
    let mut spoly_steps = 0usize;
    let one = M::one(ctx);
    let pos_one = FastInt::one();

    // Seed basis by reducing each input against current active set first.
    for inp in inputs {
        let mut s = inp.terms.iter().map(|(m, _)| m.total_deg(ctx)).max().unwrap_or(0);
        gb.clear();
        gb.add_scaled_poly(&inp, &one, &pos_one, false, ctx)?;
        if let Some(h) = reduce_head_zz(
            &mut gb,
            &basis,
            &active,
            &mut s,
            &sugars,
            ctx,
            &mut remaining_steps,
            config.max_steps,
            config.max_coeff_bits,
        )? {
            if h.lm().is_one(ctx) {
                return Ok(vec![PolyQQ::one(ctx.nvars, ctx.order)]);
            }
            if basis.len() >= config.max_basis {
                return Err(GbInternalError::Fatal(PolyError::BudgetExceeded {
                    limit: config.max_basis,
                }));
            }
            for (_, c) in &h.terms {
                check_coeff_bits(c, config.max_coeff_bits)?;
            }
            let t = basis.len();
            basis.push(h);
            sugars.push(s);
            gm_update(&basis, &sugars, &mut active, &mut pairs, t, ctx)?;
        }
    }

    // Main Buchberger loop (Sugar + LCM normal strategy).
    while !pairs.is_empty() {
        let mut best_idx = 0usize;
        for idx in 1..pairs.len() {
            let a = &pairs[idx];
            let b = &pairs[best_idx];
            let ord = a
                .sugar
                .cmp(&b.sugar)
                .then_with(|| a.lcm_deg.cmp(&b.lcm_deg))
                .then_with(|| a.lcm.cmp_order(&b.lcm, ctx));
            if ord == Ordering::Less {
                best_idx = idx;
            }
        }
        let pair = pairs.swap_remove(best_idx);

        spoly_steps += 1;
        if spoly_steps > config.max_steps {
            return Err(GbInternalError::Fatal(PolyError::BudgetExceeded {
                limit: config.max_steps,
            }));
        }

        let gi = &basis[pair.i];
        let gj = &basis[pair.j];
        let qi = pair.lcm.div_exact(gi.lm(), ctx).unwrap();
        let qj = pair.lcm.div_exact(gj.lm(), ctx).unwrap();
        let d = gi.lc().gcd_ubig(gj.lc());
        let mut si = gj.lc().clone();
        si.div_exact_ubig(&d);
        let mut sj = gi.lc().clone();
        sj.div_exact_ubig(&d);
        sj.neg_assign();

        gb.clear();
        gb.add_scaled_poly(gi, &qi, &si, true, ctx)?;
        gb.add_scaled_poly(gj, &qj, &sj, true, ctx)?;

        let mut s = pair.sugar;
        if let Some(h) = reduce_head_zz(
            &mut gb,
            &basis,
            &active,
            &mut s,
            &sugars,
            ctx,
            &mut remaining_steps,
            config.max_steps,
            config.max_coeff_bits,
        )? {
            if h.lm().is_one(ctx) {
                return Ok(vec![PolyQQ::one(ctx.nvars, ctx.order)]);
            }
            if basis.len() >= config.max_basis {
                return Err(GbInternalError::Fatal(PolyError::BudgetExceeded {
                    limit: config.max_basis,
                }));
            }
            for (_, c) in &h.terms {
                check_coeff_bits(c, config.max_coeff_bits)?;
            }
            let t = basis.len();
            basis.push(h);
            sugars.push(s);
            gm_update(&basis, &sugars, &mut active, &mut pairs, t, ctx)?;
        }
    }

    // Minimalize basis (keep only minimal LMs).
    let mut minimal_ids: Vec<usize> = Vec::with_capacity(active.len());
    for &i in &active {
        let lm_i = basis[i].lm();
        let subsumed = active.iter().any(|&j| {
            if i == j {
                return false;
            }
            let lm_j = basis[j].lm();
            if lm_j == lm_i {
                j < i
            } else {
                lm_j.divides(lm_i, ctx)
            }
        });
        if !subsumed {
            minimal_ids.push(i);
        }
    }

    // Sort ascending by LM so smaller divisors are autoreduced before larger ones.
    minimal_ids.sort_by(|&a, &b| basis[a].lm().cmp_order(basis[b].lm(), ctx));

    // Final interreduction (full tail autoreduction) in MONIC `QQ` via `GeobucketQQ`.
    let mut minimal_qq: Vec<Vec<(M, RBig)>> = minimal_ids
        .into_iter()
        .map(|i| basis[i].to_monic_asc_qq())
        .collect();
    let mut gb_qq = GeobucketQQ::<M>::new();
    let mut rem_qq: Vec<(M, RBig)> = Vec::new();

    for idx in 0..minimal_qq.len() {
        let lead = minimal_qq[idx].last().unwrap().clone();
        gb_qq.clear();
        gb_qq.add_scaled(&minimal_qq[idx], &one, &RBig::ONE, true, ctx)?;
        rem_qq.clear();

        while let Some((m, c)) = gb_qq.pop_leading_term(ctx) {
            check_rbig_bits(&c, config.max_coeff_bits)?;
            let mut reduced = false;
            for (j, gj) in minimal_qq.iter().enumerate() {
                if j == idx {
                    continue;
                }
                let lm_j = &gj.last().unwrap().0;
                if lm_j.divides(&m, ctx) {
                    let q_m = m.div_exact(lm_j, ctx).unwrap();
                    let neg_c = -c.clone();
                    gb_qq.add_scaled(gj, &q_m, &neg_c, true, ctx)?;
                    reduced = true;
                    break;
                }
            }
            if !reduced {
                rem_qq.push((m, c));
            }
        }
        rem_qq.reverse();
        rem_qq.push(lead);
        minimal_qq[idx] = std::mem::take(&mut rem_qq);
    }

    // Canonical order: descending LM (matches SymPy 1.14 `sp.groebner`).
    minimal_qq.sort_by(|a, b| b.last().unwrap().0.cmp_order(&a.last().unwrap().0, ctx));
    for poly in &minimal_qq {
        for (_, r) in poly {
            check_rbig_bits(r, config.max_coeff_bits)?;
        }
    }
    Ok(minimal_qq
        .into_iter()
        .map(|terms| asc_to_poly_qq(terms, ctx))
        .collect())
}

// ---------------------------------------------------------------------------
// GeobucketQQ for exact `poly_reduced(f, divisors)` over QQ
// ---------------------------------------------------------------------------

struct GeobucketQQ<M: GbMonom> {
    buckets: Vec<Vec<(M, RBig)>>,
    term_buf: Vec<(M, RBig)>,
    scratch: Vec<(M, RBig)>,
}

impl<M: GbMonom> GeobucketQQ<M> {
    fn new() -> Self {
        Self {
            buckets: Vec::with_capacity(8),
            term_buf: Vec::with_capacity(32),
            scratch: Vec::with_capacity(64),
        }
    }

    fn clear(&mut self) {
        for b in &mut self.buckets {
            b.clear();
        }
    }

    fn add_scaled(
        &mut self,
        poly: &[(M, RBig)],
        q_m: &M,
        scale: &RBig,
        skip_lead: bool,
        ctx: GbCtx,
    ) -> Result<(), GbInternalError> {
        if scale == &RBig::ZERO {
            return Ok(());
        }
        let end = if skip_lead {
            poly.len().saturating_sub(1)
        } else {
            poly.len()
        };
        if end == 0 {
            return Ok(());
        }
        self.term_buf.clear();
        self.term_buf.reserve(end);
        let q_one = q_m.is_one(ctx);
        for (m, c) in &poly[..end] {
            let nm = if q_one {
                m.clone()
            } else {
                m.mul(q_m, ctx).ok_or(GbInternalError::Overflow)?
            };
            let nc = c * scale;
            if nc != RBig::ZERO {
                self.term_buf.push((nm, nc));
            }
        }
        if self.term_buf.is_empty() {
            return Ok(());
        }
        let mut idx = 0usize;
        while self.term_buf.len() > bucket_cap(idx) {
            idx += 1;
        }
        while self.buckets.len() <= idx {
            self.buckets.push(Vec::new());
        }
        if self.buckets[idx].is_empty() {
            std::mem::swap(&mut self.buckets[idx], &mut self.term_buf);
            return Ok(());
        }
        Self::merge_into(&mut self.buckets[idx], &mut self.term_buf, &mut self.scratch, ctx);
        while self.buckets[idx].len() > bucket_cap(idx) {
            let mut carry = std::mem::take(&mut self.buckets[idx]);
            idx += 1;
            while self.buckets.len() <= idx {
                self.buckets.push(Vec::new());
            }
            if self.buckets[idx].is_empty() {
                self.buckets[idx] = carry;
                break;
            }
            Self::merge_into(&mut self.buckets[idx], &mut carry, &mut self.scratch, ctx);
        }
        Ok(())
    }

    fn merge_into(
        dst: &mut Vec<(M, RBig)>,
        src: &mut Vec<(M, RBig)>,
        scratch: &mut Vec<(M, RBig)>,
        ctx: GbCtx,
    ) {
        scratch.clear();
        scratch.reserve(dst.len() + src.len());
        let mut di = dst.drain(..).peekable();
        let mut si = src.drain(..).peekable();
        loop {
            match (di.peek(), si.peek()) {
                (None, None) => break,
                (Some(_), None) => {
                    scratch.extend(&mut di);
                    break;
                }
                (None, Some(_)) => {
                    scratch.extend(&mut si);
                    break;
                }
                (Some(a), Some(b)) => match a.0.cmp_order(&b.0, ctx) {
                    Ordering::Less => scratch.push(di.next().unwrap()),
                    Ordering::Greater => scratch.push(si.next().unwrap()),
                    Ordering::Equal => {
                        let (m, mut c) = di.next().unwrap();
                        let (_, bc) = si.next().unwrap();
                        c += bc;
                        if c != RBig::ZERO {
                            scratch.push((m, c));
                        }
                    }
                },
            }
        }
        drop(di);
        drop(si);
        std::mem::swap(dst, scratch);
    }

    fn pop_leading_term(&mut self, ctx: GbCtx) -> Option<(M, RBig)> {
        loop {
            let mut best_b: Option<usize> = None;
            for (bi, b) in self.buckets.iter().enumerate() {
                if let Some((m, _)) = b.last() {
                    best_b = match best_b {
                        None => Some(bi),
                        Some(prev) => {
                            let pm = &self.buckets[prev].last().unwrap().0;
                            if m.cmp_order(pm, ctx) == Ordering::Greater {
                                Some(bi)
                            } else {
                                Some(prev)
                            }
                        }
                    };
                }
            }
            let bi = best_b?;
            let (lead_m, mut acc) = self.buckets[bi].pop().unwrap();
            for b in self.buckets.iter_mut() {
                if let Some((m, _)) = b.last()
                    && m == &lead_m
                {
                    let (_, c) = b.pop().unwrap();
                    acc += c;
                }
            }
            if acc != RBig::ZERO {
                return Some((lead_m, acc));
            }
        }
    }
}

fn poly_qq_to_asc<M: GbMonom>(p: &PolyQQ, ctx: GbCtx) -> Result<Vec<(M, RBig)>, GbInternalError> {
    let mut exps = vec![0u32; ctx.nvars];
    let mut out = Vec::with_capacity(p.len());
    for i in (0..p.len()).rev() {
        p.num.monoms.unpack_into(i, ctx.nvars, ctx.order, &mut exps);
        let m = M::pack_from_exps(&exps, ctx).ok_or(GbInternalError::Overflow)?;
        let c = RBig::from_parts(p.num.coeffs.get_ibig(i), p.den.clone());
        if c != RBig::ZERO {
            out.push((m, c));
        }
    }
    Ok(out)
}

fn asc_to_poly_qq<M: GbMonom>(terms: Vec<(M, RBig)>, ctx: GbCtx) -> PolyQQ {
    if terms.is_empty() {
        return PolyQQ::zero(ctx.nvars, ctx.order);
    }
    let mut lcm = UBig::ONE;
    for (_, r) in &terms {
        let d = r.denominator();
        let g = gcd_ubig(lcm.clone(), d.clone());
        lcm = (lcm / g) * d;
    }
    let mut exps = vec![0u32; ctx.nvars];
    let mut zz_terms = Vec::with_capacity(terms.len());
    for (m, r) in terms {
        m.unpack_into(ctx, &mut exps);
        let (n, d) = r.into_parts();
        zz_terms.push((exps.clone(), n * IBig::from(&lcm / d)));
    }
    PolyQQ::from_parts(PolyZZ::from_terms(ctx.nvars, ctx.order, zz_terms), lcm)
        .expect("lcm >= 1")
}

fn reduced_impl<M: GbMonom>(
    f: &PolyQQ,
    divisors: &[PolyQQ],
    ctx: GbCtx,
) -> Result<(Vec<PolyQQ>, PolyQQ), GbInternalError> {
    let f_asc = poly_qq_to_asc::<M>(f, ctx)?;
    let mut g_asc: Vec<Vec<(M, RBig)>> = Vec::with_capacity(divisors.len());
    for d in divisors {
        g_asc.push(poly_qq_to_asc::<M>(d, ctx)?);
    }
    let mut gb = GeobucketQQ::<M>::new();
    let one = M::one(ctx);
    gb.add_scaled(&f_asc, &one, &RBig::ONE, false, ctx)?;

    let mut quots: Vec<Vec<(M, RBig)>> = vec![Vec::new(); divisors.len()];
    let mut rem: Vec<(M, RBig)> = Vec::new();

    while let Some((m, c)) = gb.pop_leading_term(ctx) {
        let mut divided = false;
        for (i, g) in g_asc.iter().enumerate() {
            let (lm, lc) = g.last().unwrap();
            if lm.divides(&m, ctx) {
                let q_m = m.div_exact(lm, ctx).unwrap();
                let q_c = &c / lc;
                let neg_qc = -q_c.clone();
                quots[i].push((q_m.clone(), q_c));
                gb.add_scaled(g, &q_m, &neg_qc, true, ctx)?;
                divided = true;
                break;
            }
        }
        if !divided {
            rem.push((m, c));
        }
    }

    let q_out = quots.into_iter().map(|q| asc_to_poly_qq(q, ctx)).collect();
    let r_out = asc_to_poly_qq(rem, ctx);
    Ok((q_out, r_out))
}

// ---------------------------------------------------------------------------
// Public PolyQQ and Expr APIs
// ---------------------------------------------------------------------------

fn initial_max_deg(polys: &[&PolyQQ]) -> u64 {
    polys
        .iter()
        .map(|p| p.num.monoms.max_total_deg(p.nvars(), p.order()))
        .max()
        .unwrap_or(0)
}

/// Computes the unique reduced monic Gröbner basis of `polys` over $\mathbb{Q}$.
///
/// Matches SymPy 1.14 conventions:
/// - Zero ideal (`[]` or `[0, ...]`) returns `Vec::new()`.
/// - Unit ideal returns `vec![PolyQQ::one(...)]`.
/// - Basis elements are monic over `QQ` and sorted in descending `LM` order.
pub fn groebner_basis(
    polys: &[PolyQQ],
    config: GroebnerConfig,
) -> Result<Vec<PolyQQ>, PolyError> {
    if polys.is_empty() {
        return Ok(Vec::new());
    }
    let nvars = polys[0].nvars();
    let order = polys[0].order();
    for p in &polys[1..] {
        if p.nvars() != nvars || p.order() != order {
            return Err(PolyError::DomainError(
                "all polynomials in groebner() must share the same generators and monomial order"
                    .into(),
            ));
        }
    }
    let ctx = GbCtx { nvars, order };
    let refs: Vec<&PolyQQ> = polys.iter().collect();
    let kind = choose_packing(nvars, order, initial_max_deg(&refs));

    // Try tightest packing first, auto-widening on overflow: M64 -> M128 -> MFlat.
    if kind == crate::monomial::PackingKind::U64_8 {
        match groebner_impl::<M64>(polys, ctx, config) {
            Ok(res) => return Ok(res),
            Err(GbInternalError::Fatal(e)) => return Err(e),
            Err(GbInternalError::Overflow) => {}
        }
    }
    if matches!(
        kind,
        crate::monomial::PackingKind::U64_8
            | crate::monomial::PackingKind::U64_16
            | crate::monomial::PackingKind::U128_8
    ) {
        match groebner_impl::<M128>(polys, ctx, config) {
            Ok(res) => return Ok(res),
            Err(GbInternalError::Fatal(e)) => return Err(e),
            Err(GbInternalError::Overflow) => {}
        }
    }
    match groebner_impl::<MFlat>(polys, ctx, config) {
        Ok(res) => Ok(res),
        Err(GbInternalError::Fatal(e)) => Err(e),
        Err(GbInternalError::Overflow) => Err(PolyError::BudgetExceeded {
            limit: config.max_steps,
        }),
    }
}

/// Computes multivariate division `(quotients, remainder)` of `f` by `divisors` over $\mathbb{Q}$.
pub fn poly_reduced(
    f: &PolyQQ,
    divisors: &[PolyQQ],
) -> Result<(Vec<PolyQQ>, PolyQQ), PolyError> {
    let nvars = f.nvars();
    let order = f.order();
    for d in divisors {
        if d.nvars() != nvars || d.order() != order {
            return Err(PolyError::DomainError(
                "all polynomials in reduced() must share the same generators and monomial order"
                    .into(),
            ));
        }
        if d.is_zero() {
            return Err(PolyError::DivisionByZero);
        }
    }
    if divisors.is_empty() || f.is_zero() {
        return Ok((vec![PolyQQ::zero(nvars, order); divisors.len()], f.clone()));
    }
    let ctx = GbCtx { nvars, order };
    let mut refs: Vec<&PolyQQ> = vec![f];
    refs.extend(divisors.iter());
    let kind = choose_packing(nvars, order, initial_max_deg(&refs));

    if kind == crate::monomial::PackingKind::U64_8 {
        match reduced_impl::<M64>(f, divisors, ctx) {
            Ok(res) => return Ok(res),
            Err(GbInternalError::Fatal(e)) => return Err(e),
            Err(GbInternalError::Overflow) => {}
        }
    }
    if matches!(
        kind,
        crate::monomial::PackingKind::U64_8
            | crate::monomial::PackingKind::U64_16
            | crate::monomial::PackingKind::U128_8
    ) {
        match reduced_impl::<M128>(f, divisors, ctx) {
            Ok(res) => return Ok(res),
            Err(GbInternalError::Fatal(e)) => return Err(e),
            Err(GbInternalError::Overflow) => {}
        }
    }
    match reduced_impl::<MFlat>(f, divisors, ctx) {
        Ok(res) => Ok(res),
        Err(GbInternalError::Fatal(e)) => Err(e),
        Err(GbInternalError::Overflow) => Err(PolyError::DomainError(
            "exponent overflow during reduced()".into(),
        )),
    }
}

/// Computes the reduced Gröbner basis of `ExprId` polynomials over $\mathbb{Q}$.
pub fn expr_groebner(
    arena: &mut Arena,
    polys: &[ExprId],
    gens: &[ExprId],
    order: MonomialOrder,
    config: GroebnerConfig,
) -> Result<Vec<ExprId>, PolyError> {
    let owned_gens: Vec<ExprId>;
    let gen_slice = if gens.is_empty() {
        owned_gens = collect_poly_gens(arena, polys)?;
        &owned_gens
    } else {
        gens
    };
    if gen_slice.is_empty() {
        for &p in polys {
            let pq = expr_to_poly_qq(arena, p, &[], order)?;
            if !pq.is_zero() {
                return Ok(vec![arena.intern_int(1)?]);
            }
        }
        return Ok(Vec::new());
    }
    let mut poly_vec = Vec::with_capacity(polys.len());
    for &p in polys {
        poly_vec.push(expr_to_poly_qq(arena, p, gen_slice, order)?);
    }
    let basis = groebner_basis(&poly_vec, config)?;
    let mut out = Vec::with_capacity(basis.len());
    for b in &basis {
        out.push(poly_qq_to_expr(arena, b, gen_slice)?);
    }
    Ok(out)
}

/// Computes `reduced(f, divisors)` on `ExprId` polynomials over $\mathbb{Q}$.
pub fn expr_reduced(
    arena: &mut Arena,
    f: ExprId,
    divisors: &[ExprId],
    gens: &[ExprId],
    order: MonomialOrder,
) -> Result<(Vec<ExprId>, ExprId), PolyError> {
    let owned_gens: Vec<ExprId>;
    let gen_slice = if gens.is_empty() {
        let mut all = Vec::with_capacity(divisors.len() + 1);
        all.push(f);
        all.extend_from_slice(divisors);
        owned_gens = collect_poly_gens(arena, &all)?;
        &owned_gens
    } else {
        gens
    };
    let pf = expr_to_poly_qq(arena, f, gen_slice, order)?;
    let mut pd = Vec::with_capacity(divisors.len());
    for &d in divisors {
        pd.push(expr_to_poly_qq(arena, d, gen_slice, order)?);
    }
    let (qs, r) = poly_reduced(&pf, &pd)?;
    let mut q_ids = Vec::with_capacity(qs.len());
    for q in &qs {
        q_ids.push(poly_qq_to_expr(arena, q, gen_slice)?);
    }
    let r_id = poly_qq_to_expr(arena, &r, gen_slice)?;
    Ok((q_ids, r_id))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groebner_zero_unit_and_budget() {
        let ord = MonomialOrder::Grevlex;
        let x = PolyQQ::from_zz(PolyZZ::from_var(2, ord, 0));
        let y = PolyQQ::from_zz(PolyZZ::from_var(2, ord, 1));
        let one = PolyQQ::one(2, ord);
        let two = PolyQQ::from_zz(PolyZZ::from_i64(2, ord, 2));

        // Zero ideal -> empty
        assert!(groebner_basis(&[PolyQQ::zero(2, ord)], GroebnerConfig::default()).unwrap().is_empty());

        // Unit ideal [x - 1, x - 2] -> [1]
        let gb_unit = groebner_basis(&[x.sub(&one), x.sub(&two)], GroebnerConfig::default()).unwrap();
        assert_eq!(gb_unit, vec![one.clone()]);

        // Reduced check: f = (x + y)*g0 + g1 + 3
        let g0 = x.pow(2).add(&y).sub(&one);
        let g1 = y.pow(2).sub(&one);
        let f = x.add(&y).mul(&g0).add(&g1).add(&PolyQQ::from_zz(PolyZZ::from_i64(2, ord, 3)));
        let (qs, r) = poly_reduced(&f, &[g0.clone(), g1.clone()]).unwrap();
        let rebuilt = qs[0].mul(&g0).add(&qs[1].mul(&g1)).add(&r);
        assert_eq!(rebuilt, f);

        // Cyclic-4 with tiny max_steps triggers BudgetExceeded
        let vars: Vec<PolyQQ> = (0..4).map(|i| PolyQQ::from_zz(PolyZZ::from_var(4, ord, i))).collect();
        let c4 = vec![
            vars[0].add(&vars[1]).add(&vars[2]).add(&vars[3]),
            vars[0].mul(&vars[1]).add(&vars[1].mul(&vars[2])).add(&vars[2].mul(&vars[3])).add(&vars[3].mul(&vars[0])),
            vars[0].mul(&vars[1]).mul(&vars[2])
                .add(&vars[1].mul(&vars[2]).mul(&vars[3]))
                .add(&vars[2].mul(&vars[3]).mul(&vars[0]))
                .add(&vars[3].mul(&vars[0]).mul(&vars[1])),
            vars[0].mul(&vars[1]).mul(&vars[2]).mul(&vars[3]).sub(&PolyQQ::one(4, ord)),
        ];
        let err = groebner_basis(
            &c4,
            GroebnerConfig {
                max_steps: 2,
                max_basis: 100,
                max_coeff_bits: DEFAULT_GROEBNER_MAX_COEFF_BITS,
            },
        )
        .unwrap_err();
        assert!(matches!(err, PolyError::BudgetExceeded { limit: 2 }));
    }

    #[test]
    fn groebner_coeff_bits_budget() {
        // Katsura-4 produces coefficients well over 8 bits during reduction/interreduction.
        let ord = MonomialOrder::Grevlex;
        let v: Vec<PolyQQ> = (0..4)
            .map(|i| PolyQQ::from_zz(PolyZZ::from_var(4, ord, i)))
            .collect();
        let one = PolyQQ::one(4, ord);
        let two = PolyQQ::from_zz(PolyZZ::from_i64(4, ord, 2));
        let k4 = vec![
            v[0].add(&two.mul(&v[1])).add(&two.mul(&v[2])).add(&two.mul(&v[3])).sub(&one),
            v[0].pow(2).add(&two.mul(&v[1].pow(2))).add(&two.mul(&v[2].pow(2))).add(&two.mul(&v[3].pow(2))).sub(&v[0]),
            two.mul(&v[0]).mul(&v[1]).add(&two.mul(&v[1]).mul(&v[2])).add(&two.mul(&v[2]).mul(&v[3])).sub(&v[1]),
            v[1].pow(2).add(&two.mul(&v[0]).mul(&v[2])).add(&two.mul(&v[1]).mul(&v[3])).sub(&v[2]),
        ];
        let err = groebner_basis(
            &k4,
            GroebnerConfig {
                max_steps: 10_000,
                max_basis: 1_000,
                max_coeff_bits: 8,
            },
        )
        .unwrap_err();
        assert!(matches!(err, PolyError::BudgetExceeded { limit: 8 }));
    }

    #[test]
    fn groebner_m128_and_flat_packing() {
        // 10 variables (> 8 lanes -> M128 for grevlex!)
        let ord = MonomialOrder::Grevlex;
        let n = 10;
        let mut polys = Vec::with_capacity(n);
        for i in 0..n {
            let vi = PolyQQ::from_zz(PolyZZ::from_var(n, ord, i));
            let c = PolyQQ::from_zz(PolyZZ::from_i64(n, ord, (i as i64) + 1));
            polys.push(vi.sub(&c));
        }
        let gb = groebner_basis(&polys, GroebnerConfig::default()).unwrap();
        assert_eq!(gb.len(), n);
        assert_eq!(gb, polys);

        // Degree 150 (> 127 -> MFlat!)
        let x = PolyQQ::from_zz(PolyZZ::from_terms(2, ord, vec![(vec![150, 0], IBig::ONE)]));
        let y = PolyQQ::from_zz(PolyZZ::from_var(2, ord, 1));
        let gb_flat = groebner_basis(&[x.sub(&y), y.sub(&PolyQQ::one(2, ord))], GroebnerConfig::default()).unwrap();
        assert_eq!(gb_flat.len(), 2);
    }
}
